from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
from typing import List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from variable_metadata import OntologyBundle, ontology_neighbors


@dataclass
class HypergraphResult:
    candidates: List[Tuple[int, ...]]
    sampled_candidates: List[Tuple[int, ...]]
    sampled_scores: np.ndarray
    surrogate_scores: np.ndarray
    selected_hyperedges: List[Tuple[int, ...]]
    tau: float


class ProxyScoreMLP(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


class SimpleProxyForecaster(nn.Module):
    """Fast vectorized proxy forecaster used only for proxy interventions.

    It is intentionally lightweight: a per-variable linear lookback->horizon
    projection initialized to repeat-last.  This keeps proxy-intervention scoring
    active without expensive Transformer/MLP pretraining before epoch 1.
    """

    def __init__(self, num_vars: int, lookback: int, horizon: int, hidden_dim: int = 128):
        super().__init__()
        self.num_vars = num_vars
        self.lookback = lookback
        self.horizon = horizon
        self.weight = nn.Parameter(torch.zeros(num_vars, horizon, lookback))
        self.bias = nn.Parameter(torch.zeros(num_vars, horizon))
        self.reset_parameters()

    def reset_parameters(self):
        with torch.no_grad():
            self.weight.zero_()
            self.weight[:, :, -1] = 1.0
            self.bias.zero_()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, L, N] -> [B, H, N]
        xp = x.permute(0, 2, 1)
        return torch.einsum("bnl,nhl->bhn", xp, self.weight) + self.bias.transpose(0, 1).unsqueeze(0)

def _top_neighbors_from_pairwise(pairwise_adj: Optional[np.ndarray], i: int, top_k: int) -> List[int]:
    if pairwise_adj is None or pairwise_adj.size == 0:
        return []
    row = np.asarray(pairwise_adj[i], dtype=np.float32).copy()
    row[i] = 0.0
    if np.all(row <= 0):
        return []
    k = min(top_k, len(row) - 1)
    ids = np.argpartition(-row, kth=k - 1)[:k]
    ids = ids[np.argsort(-row[ids])]
    return [int(j) for j in ids if row[j] > 0]


def _candidate_set(
    bundle: OntologyBundle,
    max_size: int,
    pairwise_adj: Optional[np.ndarray] = None,
    neighbor_limit: int = 8,
    max_candidates: int = 6000,
) -> List[Tuple[int, ...]]:
    idx = {v: i for i, v in enumerate(bundle.variable_names)}
    num_vars = len(bundle.variable_names)
    candidates = set()

    if num_vars <= 32:
        ids = list(range(num_vars))
        for k in range(2, min(max_size, len(ids)) + 1):
            for combo in combinations(ids, k):
                candidates.add(tuple(combo))
        return sorted(candidates)

    # Scalable candidate generation: for each variable, combine ontology
    # neighbors with the learned pairwise causal neighbors. This preserves the
    # candidate-hyperedge step without enumerating O(N^K) subsets.
    for i, var in enumerate(bundle.variable_names):
        ont = [idx[n] for n in ontology_neighbors(bundle, var) if n in idx and idx[n] != i]
        pw = _top_neighbors_from_pairwise(pairwise_adj, i, top_k=neighbor_limit)
        local = []
        for j in pw + ont:
            if j != i and j not in local:
                local.append(j)
            if len(local) >= neighbor_limit:
                break
        if not local:
            # Deterministic fallback to nearby indices; this avoids isolated nodes.
            local = [j for j in range(max(0, i - 2), min(num_vars, i + 3)) if j != i]

        # Pair hyperedges.
        for j in local[:neighbor_limit]:
            candidates.add(tuple(sorted((i, j))))

        # Small number of triples, centered at i. This keeps high-order
        # mechanism groups but prevents combinatorial explosion.
        if max_size >= 3 and len(local) >= 2:
            for a, b in combinations(local[:min(4, len(local))], 2):
                candidates.add(tuple(sorted((i, a, b))))

        if len(candidates) >= max_candidates:
            break

    return sorted(candidates)[:max_candidates]


def _candidate_feature(prior: torch.Tensor, cand: Tuple[int, ...]) -> torch.Tensor:
    emb = prior[list(cand)]
    pooled = emb.mean(dim=0)
    max_pooled = emb.max(dim=0).values
    min_pooled = emb.min(dim=0).values
    size_feat = torch.tensor([float(len(cand))], device=prior.device)
    return torch.cat([pooled, max_pooled, min_pooled, size_feat], dim=0)


def _make_candidate_matrix(prior: torch.Tensor, candidates: List[Tuple[int, ...]], chunk_size: int = 4096) -> torch.Tensor:
    # Stack candidate features. Chunking avoids a big Python-side temporary for
    # large candidate sets.
    outs = []
    for i in range(0, len(candidates), chunk_size):
        outs.append(torch.stack([_candidate_feature(prior, c) for c in candidates[i:i + chunk_size]], dim=0))
    return torch.cat(outs, dim=0)


def train_proxy_forecaster(train_loader, num_vars: int, lookback: int, horizon: int, device: str, epochs: int = 4, max_batches_per_epoch: int = 64, hidden_dim: int = 128):
    model = SimpleProxyForecaster(num_vars, lookback, horizon, hidden_dim=hidden_dim).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    model.train()
    for ep in range(epochs):
        for bi, (x, y) in enumerate(train_loader, start=1):
            x = x.to(device)
            y = y.to(device)
            opt.zero_grad(set_to_none=True)
            pred = model(x)
            loss = 0.7 * F.mse_loss(pred, y) + 0.3 * F.smooth_l1_loss(pred, y, beta=0.5)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            if bi >= max_batches_per_epoch:
                break
    return model.eval()


@torch.no_grad()
def estimate_masking_scores(
    proxy_model: nn.Module,
    train_loader,
    sampled_candidates: List[Tuple[int, ...]],
    masking_fraction: float,
    max_batches: int,
    device: str,
) -> np.ndarray:
    scores = []
    for ci, cand in enumerate(sampled_candidates, start=1):
        masked_feature_ids = list(cand)
        accum = []
        for seen_batches, (x, _) in enumerate(train_loader, start=1):
            x = x.to(device)
            full = proxy_model(x)
            x_mask = x.clone()
            steps = x_mask.shape[1]
            num_mask = max(1, int(steps * masking_fraction))
            mask_idx = torch.randperm(steps, device=device)[:num_mask]
            baseline = x.mean(dim=1, keepdim=True)
            x_mask[:, mask_idx[:, None], masked_feature_ids] = baseline[:, :, masked_feature_ids]
            masked = proxy_model(x_mask)
            accum.append(((full - masked) ** 2).mean().item())
            if seen_batches >= max_batches:
                break
        scores.append(float(np.mean(accum) if accum else 0.0))
        if len(sampled_candidates) >= 512 and ci % 128 == 0:
            print(f"[Hypergraph] scored {ci}/{len(sampled_candidates)} sampled candidate interventions...", flush=True)
    return np.asarray(scores, dtype=np.float32)


def _minmax01(a: np.ndarray) -> np.ndarray:
    a = np.asarray(a, dtype=np.float32)
    if a.size == 0:
        return a
    lo, hi = float(np.min(a)), float(np.max(a))
    if hi - lo < 1e-8:
        return np.zeros_like(a, dtype=np.float32)
    return (a - lo) / (hi - lo)


def train_proxy_scorer(scorer: nn.Module, optimizer: torch.optim.Optimizer, candidate_features: torch.Tensor, proxy_targets: torch.Tensor, epochs: int = 50, batch_size: int = 256):
    scorer.train()
    n = candidate_features.size(0)
    for _ in range(epochs):
        perm = torch.randperm(n, device=candidate_features.device)
        for i in range(0, n, batch_size):
            idx = perm[i:i + batch_size]
            x = candidate_features[idx]
            y = proxy_targets[idx]
            optimizer.zero_grad(set_to_none=True)
            pred = scorer(x).squeeze(-1)
            loss = F.smooth_l1_loss(pred, y, beta=0.05)
            loss.backward()
            optimizer.step()


def build_hypergraph(
    bundle: OntologyBundle,
    fused_prior: torch.Tensor,
    train_loader,
    lookback: int,
    horizon: int,
    num_vars: int,
    max_hyperedge_size: int,
    scorer_train_fraction: float,
    scorer_hidden_dim: int,
    tau_candidates: Sequence[float],
    masking_fraction: float,
    base_proxy_batches: int,
    device: str,
    scorer_epochs: int = 100,
    scorer_batch_size: int = 128,
    pairwise_adj: Optional[np.ndarray] = None,
    candidate_neighbor_limit: int = 8,
    max_candidates: int = 6000,
) -> HypergraphResult:
    """Build a causal hypergraph for both small and large datasets.

    Small datasets use broad enumeration. Large datasets use pairwise/ontology
    constrained candidates, sampled proxy masking and a surrogate scorer. This
    preserves all CHRONOS stages but makes Weather/Electricity/Traffic start
    training in a reasonable time.
    """
    candidates = _candidate_set(
        bundle,
        max_hyperedge_size,
        pairwise_adj=pairwise_adj,
        neighbor_limit=candidate_neighbor_limit,
        max_candidates=max_candidates,
    )
    if len(candidates) == 0:
        # Identity-only fallback should almost never happen, but keep safe.
        return HypergraphResult([], [], np.array([], dtype=np.float32), np.array([], dtype=np.float32), [], 0.0)

    print(f"[Hypergraph] candidates={len(candidates)} num_vars={num_vars}", flush=True)
    fused_prior = fused_prior.detach()
    rng = np.random.default_rng(42)

    if num_vars <= 64:
        sample_n = max(1, int(len(candidates) * scorer_train_fraction))
        proxy_epochs = 3
        proxy_batches_per_epoch = 32
        hidden_dim = 128
        scorer_epochs_eff = scorer_epochs
        base_batches_eff = base_proxy_batches
    else:
        # Scalable but still real proxy-intervention scoring.
        sample_n = min(max(128, int(len(candidates) * min(0.08, scorer_train_fraction))), 512, len(candidates))
        proxy_epochs = 1
        proxy_batches_per_epoch = 8
        hidden_dim = 64
        scorer_epochs_eff = min(scorer_epochs, 25)
        base_batches_eff = min(base_proxy_batches, 2)

    sample_ids = sorted(rng.choice(len(candidates), size=sample_n, replace=False).tolist())
    sampled_candidates = [candidates[i] for i in sample_ids]

    print(
        f"[Hypergraph] training proxy forecaster epochs={proxy_epochs}, sampled_interventions={len(sampled_candidates)}",
        flush=True,
    )
    proxy_model = train_proxy_forecaster(
        train_loader,
        num_vars,
        lookback,
        horizon,
        device=device,
        epochs=proxy_epochs,
        max_batches_per_epoch=proxy_batches_per_epoch,
        hidden_dim=hidden_dim,
    )
    sampled_scores_raw = estimate_masking_scores(proxy_model, train_loader, sampled_candidates, masking_fraction, base_batches_eff, device)
    sampled_scores = _minmax01(sampled_scores_raw)

    feat_dim = fused_prior.shape[1] * 3 + 1
    scorer = ProxyScoreMLP(feat_dim, min(scorer_hidden_dim, 128)).to(device)
    x_train = _make_candidate_matrix(fused_prior, sampled_candidates).detach()
    y_train = torch.tensor(sampled_scores, dtype=torch.float32, device=device)
    opt = torch.optim.AdamW(scorer.parameters(), lr=1e-3, weight_decay=1e-4)
    train_proxy_scorer(scorer, opt, x_train, y_train, epochs=scorer_epochs_eff, batch_size=scorer_batch_size)

    scorer.eval()
    with torch.no_grad():
        feats = _make_candidate_matrix(fused_prior, candidates).detach()
        raw = []
        for i in range(0, feats.size(0), 4096):
            raw.append(scorer(feats[i:i + 4096]).detach().cpu())
        surrogate_raw = torch.cat(raw, dim=0).numpy()
    surrogate_scores = _minmax01(surrogate_raw)

    best_tau = float(tau_candidates[0]) if len(tau_candidates) else 0.0
    selected = []
    max_edges = 32 if num_vars <= 64 else min(max(128, num_vars * 2), 2048)
    min_edges = 2 if num_vars <= 64 else min(num_vars, 128)
    for tau in tau_candidates:
        curr = [cand for cand, s in zip(candidates, surrogate_scores) if s >= tau]
        if min_edges <= len(curr) <= max_edges:
            selected = curr
            best_tau = float(tau)
            break

    if len(selected) == 0:
        order = np.argsort(-surrogate_scores)
        top_k = min(max_edges, max(min_edges, len(candidates) // 5 if num_vars <= 64 else num_vars))
        selected = [candidates[i] for i in order[:top_k]]
        best_tau = float(surrogate_scores[order[top_k - 1]]) if top_k > 0 else 0.0

    print(f"[Hypergraph] selected_edges={len(selected)} tau={best_tau:.4f}", flush=True)
    return HypergraphResult(candidates, sampled_candidates, sampled_scores, surrogate_scores, selected, best_tau)


def hyperedge_neighbors(num_vars: int, hyperedges: List[Tuple[int, ...]], max_neighbors: int = 16) -> np.ndarray:
    adj = np.eye(num_vars, dtype=np.float32)
    score = np.zeros((num_vars, num_vars), dtype=np.float32)
    for edge in hyperedges:
        for i in edge:
            for j in edge:
                adj[i, j] = 1.0
                score[i, j] += 1.0

    if max_neighbors > 0 and len(hyperedges) > 0:
        capped = np.zeros_like(adj)
        for i in range(num_vars):
            cand = np.where(adj[i] > 0)[0].tolist()
            cand = sorted(cand, key=lambda j: (-score[i, j], j))[:max_neighbors]
            capped[i, cand] = 1.0
        adj = np.maximum(capped, capped.T)
        np.fill_diagonal(adj, 1.0)
    return adj


def causal_regularization(selected_edges: List[Tuple[int, ...]], surrogate_scores: np.ndarray, candidates: List[Tuple[int, ...]], device: str):
    if len(selected_edges) == 0 or len(candidates) == 0:
        return torch.tensor(0.0, device=device)
    score_map = {cand: float(score) for cand, score in zip(candidates, surrogate_scores)}
    vals = [score_map[e] for e in selected_edges if e in score_map]
    if len(vals) == 0:
        return torch.tensor(0.0, device=device)
    vals_t = torch.tensor(vals, dtype=torch.float32, device=device)
    return torch.mean(F.relu(0.60 - vals_t))
