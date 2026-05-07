from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class PairwiseGraphResult:
    adjacency: np.ndarray
    loss: float


class DifferentiableVARDiscovery(nn.Module):
    def __init__(self, num_vars: int):
        super().__init__()
        self.num_vars = num_vars
        self.A = nn.Parameter(torch.zeros(num_vars, num_vars))

    def forward(self, x_prev: torch.Tensor) -> torch.Tensor:
        A = self.A * (1.0 - torch.eye(self.num_vars, device=self.A.device))
        return x_prev @ A

    def acyclicity(self) -> torch.Tensor:
        d = self.num_vars
        A = self.A * (1.0 - torch.eye(d, device=self.A.device))
        expm = torch.matrix_exp(A * A)
        return torch.trace(expm) - d


def _topk_lagged_correlation_graph(
    train_array: np.ndarray,
    top_k: int = 8,
    max_samples: int = 4096,
    device: str = "cpu",
) -> PairwiseGraphResult:
    """Scalable pairwise constraint learning for high-dimensional datasets.

    This keeps the pairwise causal-constraint step instead of skipping it.  The
    expensive NOTEARS/DYNOTEARS-style matrix exponential is replaced by a lagged
    linear-dependence estimate x_t -> x_{t+1}.  The resulting sparse directed
    graph is then used by scalable candidate hyperedge generation and by the
    hypergraph attention mask.
    """
    x_np = np.asarray(train_array, dtype=np.float32)
    if x_np.shape[0] < 3:
        return PairwiseGraphResult(np.zeros((x_np.shape[1], x_np.shape[1]), dtype=np.float32), 0.0)

    x_prev = x_np[:-1]
    x_next = x_np[1:]
    n_time, n_vars = x_prev.shape

    # Subsample time for speed while preserving temporal order coverage.
    if n_time > max_samples:
        idx = np.linspace(0, n_time - 1, max_samples).astype(np.int64)
        x_prev = x_prev[idx]
        x_next = x_next[idx]

    dev = torch.device(device)
    xp = torch.tensor(x_prev, dtype=torch.float32, device=dev)
    xn = torch.tensor(x_next, dtype=torch.float32, device=dev)
    xp = (xp - xp.mean(0, keepdim=True)) / xp.std(0, keepdim=True, unbiased=False).clamp_min(1e-5)
    xn = (xn - xn.mean(0, keepdim=True)) / xn.std(0, keepdim=True, unbiased=False).clamp_min(1e-5)

    with torch.no_grad():
        corr = (xp.transpose(0, 1) @ xn) / float(xp.shape[0])
        corr.fill_diagonal_(0.0)
        k = min(max(1, top_k), max(1, n_vars - 1))
        vals, ids = torch.topk(corr.abs(), k=k, dim=1)
        adj = torch.zeros_like(corr)
        adj.scatter_(1, ids, vals)
        # Normalize to [0, 1] for use as a structural score.
        maxv = adj.max().clamp_min(1e-8)
        adj = adj / maxv
        loss = float((1.0 - vals.mean()).detach().cpu().item())
    return PairwiseGraphResult(adjacency=adj.detach().cpu().numpy().astype(np.float32), loss=loss)


def train_pairwise_causal_graph(
    train_array: np.ndarray,
    lr: float,
    l1: float,
    acyclic: float,
    epochs: int,
    device: str,
    scalable_threshold: int = 64,
    top_k: int = 8,
    max_samples: int = 4096,
) -> PairwiseGraphResult:
    """Learn a pairwise causal constraint graph.

    For small variable counts, this uses the differentiable VAR discovery module
    with sparsity and acyclicity.  For Weather/Electricity/Traffic scale, it uses
    a sparse lagged-correlation proxy so the pairwise step is still present but no
    longer blocks training before epoch 1.
    """
    num_vars = int(train_array.shape[1])
    if num_vars > scalable_threshold:
        print(
            f"[Pairwise] Scalable lagged-correlation graph: num_vars={num_vars}, top_k={top_k}, max_samples={max_samples}",
            flush=True,
        )
        return _topk_lagged_correlation_graph(train_array, top_k=top_k, max_samples=max_samples, device=device)

    print(f"[Pairwise] Differentiable VAR graph: num_vars={num_vars}, epochs={epochs}", flush=True)
    x = torch.tensor(train_array, dtype=torch.float32, device=device)
    x_prev = x[:-1]
    x_next = x[1:]
    model = DifferentiableVARDiscovery(num_vars=x.shape[1]).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)

    best_loss = float("inf")
    best_A = None
    for _ in range(epochs):
        opt.zero_grad(set_to_none=True)
        pred = model(x_prev)
        mse = F.mse_loss(pred, x_next)
        sparsity = torch.sum(torch.abs(model.A))
        h = model.acyclicity()
        loss = mse + l1 * sparsity + acyclic * h * h
        loss.backward()
        opt.step()
        with torch.no_grad():
            d = x.shape[1]
            model.A.data *= (1.0 - torch.eye(d, device=device))
            curr = float(loss.item())
            if curr < best_loss:
                best_loss = curr
                best_A = model.A.detach().cpu().numpy().copy()
    assert best_A is not None
    return PairwiseGraphResult(adjacency=best_A.astype(np.float32), loss=best_loss)
