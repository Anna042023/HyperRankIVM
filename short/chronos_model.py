from __future__ import annotations

from typing import Dict, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class SinusoidalPositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 4096):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-np.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0), persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.pe[:, : x.size(1)]


class HypergraphAwareAttention(nn.Module):
    """Hypergraph-aware variable attention.

    For small N it uses the original dense masked attention.  For large N it
    automatically switches to sparse neighbor attention, O(B*T*N*K) instead of
    O(B*T*N^2).  This keeps the hypergraph step active for Weather, Electricity
    and Traffic without freezing before epoch 1.
    """

    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.1, sparse_threshold: int = 128):
        super().__init__()
        assert d_model % n_heads == 0
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.sparse_threshold = sparse_threshold
        self.q = nn.Linear(d_model, d_model)
        self.k = nn.Linear(d_model, d_model)
        self.v = nn.Linear(d_model, d_model)
        self.out = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)
        self._cached_mask_ptr = None
        self._cached_neighbor_index = None

    def _neighbor_index(self, neighbor_mask: torch.Tensor) -> torch.Tensor:
        n = neighbor_mask.shape[0]
        # K is the maximum non-zero count in the capped mask. The mask is already
        # capped by hyperedge_neighbors(max_neighbors=...), so K stays small.
        counts = (neighbor_mask > 0).sum(dim=1)
        k = int(counts.max().item())
        k = max(1, k)
        ptr = (neighbor_mask.data_ptr(), n, k, neighbor_mask.device.type, neighbor_mask.device.index)
        if self._cached_mask_ptr == ptr and self._cached_neighbor_index is not None:
            return self._cached_neighbor_index

        ids = torch.empty(n, k, dtype=torch.long, device=neighbor_mask.device)
        for i in range(n):
            cand = torch.where(neighbor_mask[i] > 0)[0]
            if cand.numel() == 0:
                cand = torch.tensor([i], dtype=torch.long, device=neighbor_mask.device)
            if not (cand == i).any():
                cand = torch.cat([torch.tensor([i], dtype=torch.long, device=neighbor_mask.device), cand], dim=0)
            if cand.numel() < k:
                pad = cand[-1:].expand(k - cand.numel())
                cand = torch.cat([cand, pad], dim=0)
            ids[i] = cand[:k]
        self._cached_mask_ptr = ptr
        self._cached_neighbor_index = ids
        return ids

    def _dense_forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, neighbor_mask: torch.Tensor) -> torch.Tensor:
        attn = torch.matmul(q, k.transpose(-2, -1)) / np.sqrt(self.head_dim)
        nm = neighbor_mask.unsqueeze(0).unsqueeze(0).unsqueeze(0)
        attn = attn.masked_fill(nm == 0, torch.finfo(attn.dtype).min)
        attn = torch.softmax(attn, dim=-1)
        attn = torch.nan_to_num(attn, nan=0.0)
        return torch.matmul(self.dropout(attn), v)

    def _sparse_mean_forward(self, x: torch.Tensor, neighbor_mask: torch.Tensor) -> torch.Tensor:
        """Memory-safe sparse hypergraph propagation for high-dimensional data.

        The previous sparse attention gathered K/V tensors with shape
        [B, T, H, N, K, Dh].  For Traffic/Electricity this can require tens of
        GB of memory even though K is small.  This version still propagates
        information through the learned hypergraph neighbors, but uses a
        chunked neighbor-mean mixer instead of dense per-neighbor attention.
        Complexity is O(B*T*N*K*D) with bounded memory O(B*T*chunk*K*D).
        """
        b, t, n, d = x.shape
        neigh = self._neighbor_index(neighbor_mask)  # [N, K]
        nk = neigh.shape[1]

        v_all = self.v(x)  # [B, T, N, D]
        out = torch.empty_like(v_all)

        # Keep chunk small enough for 24GB GPUs.  For Traffic with B=4/8 and
        # D=48/64 this avoids the 20GB+ temporary allocation from K/V gather.
        chunk = 64 if n >= 512 else 96
        for start in range(0, n, chunk):
            end = min(start + chunk, n)
            idx = neigh[start:end].reshape(-1)
            m = end - start
            v_neigh = v_all.index_select(2, idx).reshape(b, t, m, nk, d)

            # Mask padded/repeated neighbors by averaging all entries.  Self is
            # always included in _neighbor_index(), so every node has a valid
            # local hypergraph context.
            out[:, :, start:end, :] = v_neigh.mean(dim=3)

        return self.out(self.dropout(out))

    def forward(self, x: torch.Tensor, neighbor_mask: torch.Tensor) -> torch.Tensor:
        b, t, n, d = x.shape
        if n > self.sparse_threshold:
            # High-N path: keep hypergraph propagation, but avoid allocating
            # q/k/v neighbor tensors of size [B,T,H,N,K,Dh].
            return self._sparse_mean_forward(x, neighbor_mask)

        q = self.q(x).view(b, t, n, self.n_heads, self.head_dim).transpose(2, 3)
        k = self.k(x).view(b, t, n, self.n_heads, self.head_dim).transpose(2, 3)
        v = self.v(x).view(b, t, n, self.n_heads, self.head_dim).transpose(2, 3)
        out = self._dense_forward(q, k, v, neighbor_mask)
        out = out.transpose(2, 3).contiguous().view(b, t, n, d)
        return self.out(out)

class TemporalBlock(nn.Module):
    def __init__(self, d_model: int, ff_dim: int, n_heads: int, dropout: float = 0.1):
        super().__init__()
        self.temporal_attn = nn.MultiheadAttention(d_model, num_heads=n_heads, dropout=dropout, batch_first=True)
        self.norm1 = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(nn.Linear(d_model, ff_dim), nn.GELU(), nn.Dropout(dropout), nn.Linear(ff_dim, d_model))
        self.norm2 = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        attn_out, _ = self.temporal_attn(x, x, x)
        x = self.norm1(x + attn_out)
        return self.norm2(x + self.ff(x))


class ChronosLayer(nn.Module):
    def __init__(self, d_model: int, n_heads: int, ff_dim: int, dropout: float = 0.1):
        super().__init__()
        self.hyper_attn = HypergraphAwareAttention(d_model, n_heads, dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.temporal = TemporalBlock(d_model, ff_dim, n_heads, dropout)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, neighbor_mask: torch.Tensor) -> torch.Tensor:
        x = self.norm1(x + self.dropout(self.hyper_attn(x, neighbor_mask)))
        b, t, n, d = x.shape
        temp_in = x.permute(0, 2, 1, 3).reshape(b * n, t, d)
        temp_out = self.temporal(temp_in)
        return temp_out.reshape(b, n, t, d).permute(0, 2, 1, 3)


class IndividualLinear(nn.Module):
    """Vectorized per-variable NLinear head.

    The previous ModuleList implementation loops over variables in Python. That
    is fine for ETT (7 variables) but very slow for Electricity/Traffic. This
    implementation keeps one tensor of shape [N, H, L] and uses einsum, so the
    same code scales to hundreds of variables.
    """

    def __init__(self, lookback: int, horizon: int, num_vars: int, individual: bool = True):
        super().__init__()
        self.lookback = lookback
        self.horizon = horizon
        self.num_vars = num_vars
        self.individual = individual
        if individual:
            self.weight = nn.Parameter(torch.zeros(num_vars, horizon, lookback))
            self.bias = nn.Parameter(torch.zeros(num_vars, horizon))
        else:
            self.shared = nn.Linear(lookback, horizon)
        self.reset_to_repeat_last()

    def reset_to_repeat_last(self) -> None:
        with torch.no_grad():
            if self.individual:
                self.weight.zero_()
                self.weight[:, :, -1] = 1.0
                self.bias.zero_()
            else:
                self.shared.weight.zero_()
                self.shared.weight[:, -1] = 1.0
                self.shared.bias.zero_()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, L, N] -> [B, H, N]
        if self.individual:
            x_perm = x.permute(0, 2, 1)  # [B, N, L]
            out = torch.einsum("bnl,nhl->bhn", x_perm, self.weight) + self.bias.transpose(0, 1).unsqueeze(0)
            return out
        return self.shared(x.permute(0, 2, 1).contiguous()).permute(0, 2, 1).contiguous()


class ChronosForecastModel(nn.Module):
    """Scalable CHRONOS-inspired forecaster.

    Main prediction: NLinear/DLinear-style anchor.
    Small/medium-N datasets: optional bounded hypergraph causal residual.
    Large-N datasets: train_eval.py keeps a small causal residual and uses
    sparse hypergraph attention, so the key hypergraph step is retained without
    O(N^2) attention.
    """

    def __init__(
        self,
        num_vars: int,
        target_index: int,
        lookback: int,
        horizon: int,
        prior_dim: int,
        d_model: int,
        n_heads: int,
        ff_dim: int,
        num_layers: int,
        dropout: float,
        use_history_residual: bool = True,
        use_instance_norm: bool = False,
        causal_residual_scale: float = 0.025,
        forecast_clip_value: float = 0.0,
        forecast_delta_clip_value: float = 0.0,
    ):
        super().__init__()
        self.num_vars = num_vars
        self.target_index = target_index
        self.lookback = lookback
        self.horizon = horizon
        self.use_history_residual = use_history_residual
        self.use_instance_norm = use_instance_norm
        self.causal_residual_scale = float(causal_residual_scale)
        self.forecast_clip_value = float(forecast_clip_value or 0.0)
        self.forecast_delta_clip_value = float(forecast_delta_clip_value or 0.0)

        # Use per-variable linear heads for all datasets. The previous high-dimensional
        # branch used a shared linear head when num_vars > 128, which is fast but too
        # weak for Electricity/Traffic because each sensor/user has different temporal
        # dynamics. The vectorized IndividualLinear below is memory-safe and much more
        # accurate than a shared head.
        use_individual = True
        self.use_decomposition = num_vars <= 128
        self.nlinear = IndividualLinear(lookback, horizon, num_vars, individual=use_individual)

        if self.use_decomposition:
            self.trend_pool = nn.AvgPool1d(kernel_size=25, stride=1, padding=12, count_include_pad=False)
            self.trend_head = IndividualLinear(lookback, horizon, num_vars, individual=use_individual)
            self.season_head = IndividualLinear(lookback, horizon, num_vars, individual=use_individual)
            self.mix_logit = nn.Parameter(torch.tensor(-1.0))

        self.layers = nn.ModuleList()
        self.has_causal_branch = (num_layers > 0 and self.causal_residual_scale > 0)
        if self.has_causal_branch:
            self.value_proj = nn.Linear(1, d_model)
            self.prior_proj = nn.Linear(prior_dim, d_model)
            self.pos_enc = SinusoidalPositionalEncoding(d_model, max_len=max(lookback, horizon) + 8)
            self.layers = nn.ModuleList([ChronosLayer(d_model, n_heads, ff_dim, dropout) for _ in range(num_layers)])
            self.readout_norm = nn.LayerNorm(d_model * 2)
            self.causal_decoder = nn.Sequential(
                nn.Linear(d_model * 2, ff_dim),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(ff_dim, horizon),
            )
            self.res_gate = nn.Sequential(nn.Linear(d_model * 2, 1), nn.Sigmoid())

    def _soft_bound(self, out: torch.Tensor, last_value: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Apply two soft bounds in normalized space.

        1) Absolute bound: prevents impossible standardized values.
        2) Delta bound around the last observation: prevents a few horizon points
           from exploding away from the recent history, which is the common
           reason for MSE being much larger than MAE.
        """
        if last_value is not None and self.forecast_delta_clip_value > 0:
            d = self.forecast_delta_clip_value
            out = last_value + d * torch.tanh((out - last_value) / d)
        if self.forecast_clip_value > 0:
            c = self.forecast_clip_value
            out = c * torch.tanh(out / c)
        return out

    def _decompose(self, x: torch.Tensor):
        b, l, n = x.shape
        xin = x.permute(0, 2, 1).reshape(b * n, 1, l)
        trend = self.trend_pool(xin).reshape(b, n, l).permute(0, 2, 1)
        seasonal = x - trend
        return seasonal, trend

    def _base_forecast(self, x: torch.Tensor) -> torch.Tensor:
        last_value = x[:, -1:, :]
        x_center = x - last_value
        base_nlinear = self.nlinear(x_center) + last_value
        if not self.use_decomposition:
            return base_nlinear
        seasonal, trend = self._decompose(x_center)
        base_dlinear = self.season_head(seasonal) + self.trend_head(trend) + last_value
        mix = torch.sigmoid(self.mix_logit)
        return mix * base_nlinear + (1.0 - mix) * base_dlinear

    def forward(
        self,
        x: torch.Tensor,
        fused_prior: torch.Tensor,
        neighbor_mask: torch.Tensor,
        intervention: Optional[Dict[str, torch.Tensor]] = None,
    ) -> torch.Tensor:
        b, t, n = x.shape
        effective_mask = neighbor_mask
        reachable = None

        if intervention is not None:
            node_idx = int(intervention["node_idx"])
            value = intervention["value"]
            if value.dim() == 1:
                value = value[:, None]
            if value.size(1) == 1:
                value = value.expand(-1, t)
            x = x.clone()
            x[:, :, node_idx] = value.to(dtype=x.dtype, device=x.device)

            if neighbor_mask is not None and neighbor_mask.numel() > 0:
                reachable = neighbor_mask[node_idx].bool().clone()
                reachable[node_idx] = True
                eye = torch.eye(n, dtype=neighbor_mask.dtype, device=neighbor_mask.device)
                local = neighbor_mask * (reachable.float().view(n, 1) * reachable.float().view(1, n))
                effective_mask = torch.maximum(local, eye)

        base = self._base_forecast(x)

        # Large-N fast path: no O(N^2) attention, no prior projection, no causal decoder.
        if not self.has_causal_branch:
            return self._soft_bound(base, x[:, -1:, :])

        last_value = x[:, -1:, :]
        x_center = x - last_value
        if self.use_instance_norm:
            x_mean = x.mean(dim=1, keepdim=True)
            x_std = x.std(dim=1, keepdim=True, unbiased=False).clamp_min(1e-5)
            x_work = (x - x_mean) / x_std
        else:
            x_work = x_center

        value_emb = self.value_proj(x_work.unsqueeze(-1))
        prior_emb = self.prior_proj(fused_prior).unsqueeze(0).unsqueeze(0)
        h = value_emb + prior_emb
        h = h.reshape(b * n, t, -1)
        h = self.pos_enc(h)
        h = h.reshape(b, n, t, -1).permute(0, 2, 1, 3)

        for layer in self.layers:
            h = layer(h, effective_mask)

        if intervention is not None:
            h[:, :, node_idx, :] = h[:, -1:, node_idx, :]

        last = h[:, -1]
        if intervention is not None and reachable is not None:
            reach_f = reachable.float().view(1, n, 1)
            denom = reach_f.sum(dim=1, keepdim=True).clamp_min(1.0)
            reach_context = (last * reach_f).sum(dim=1, keepdim=True) / denom
            global_context = torch.where(
                reachable.view(1, n, 1),
                reach_context.expand(-1, n, -1),
                last,
            )
        else:
            global_context = last.mean(dim=1, keepdim=True).expand(-1, n, -1)

        readout = self.readout_norm(torch.cat([last, global_context], dim=-1))
        causal_residual = self.causal_decoder(readout).permute(0, 2, 1)
        gate = self.res_gate(readout).permute(0, 2, 1)
        causal_residual = torch.tanh(causal_residual) * gate
        out = base + self.causal_residual_scale * causal_residual
        return self._soft_bound(out, x[:, -1:, :])


def counterfactual_loss(
    model: ChronosForecastModel,
    x: torch.Tensor,
    fused_prior: torch.Tensor,
    neighbor_mask: torch.Tensor,
    factual_pred: Optional[torch.Tensor] = None,
    cfg: Optional[object] = None,
) -> torch.Tensor:
    if factual_pred is None:
        factual_pred = model(x, fused_prior, neighbor_mask)
    factual_detached = factual_pred.detach()

    if x.ndim != 3:
        return torch.tensor(0.0, device=x.device, dtype=x.dtype)

    b, lookback, num_vars = x.shape
    if num_vars <= 1 or getattr(model, "has_causal_branch", False) is False:
        return torch.tensor(0.0, device=x.device, dtype=x.dtype)

    device = x.device
    dtype = x.dtype
    train_cfg = getattr(cfg, "train", cfg) if cfg is not None else None

    scale = float(getattr(train_cfg, "cf_intervention_scale", 0.04)) if train_cfg is not None else 0.04
    inv_w = float(getattr(train_cfg, "cf_invariance_weight", 1.0)) if train_cfg is not None else 1.0
    reach_w = float(getattr(train_cfg, "cf_reachable_weight", 0.05)) if train_cfg is not None else 0.05
    effect_w = float(getattr(train_cfg, "cf_effect_weight", 0.01)) if train_cfg is not None else 0.01
    max_effect = float(getattr(train_cfg, "cf_max_effect", 0.80)) if train_cfg is not None else 0.80

    with torch.no_grad():
        var_score = x.var(dim=(0, 1), unbiased=False).clamp_min(1e-8)
        prob = var_score / var_score.sum().clamp_min(1e-8)
        node_idx = int(torch.multinomial(prob, num_samples=1, replacement=True).item())

    x_i = x[:, :, node_idx]
    local_mean = x_i.mean(dim=1, keepdim=True).expand_as(x_i)
    cf_value = (1.0 - scale) * x_i + scale * local_mean

    cf_pred = model(
        x,
        fused_prior,
        neighbor_mask,
        intervention={"node_idx": node_idx, "value": cf_value},
    )

    reachable = neighbor_mask[node_idx].bool().clone()
    reachable[node_idx] = True
    non_reachable = ~reachable

    total = torch.tensor(0.0, device=device, dtype=dtype)
    if non_reachable.any():
        inv_loss = F.smooth_l1_loss(
            cf_pred[:, :, non_reachable],
            factual_detached[:, :, non_reachable],
            beta=0.5,
        )
        total = total + inv_w * inv_loss

    if reachable.any():
        delta = cf_pred[:, :, reachable] - factual_detached[:, :, reachable]
        effect_loss = torch.relu(delta.abs() - max_effect).mean()
        if delta.size(1) > 1:
            d_delta = delta[:, 1:, :] - delta[:, :-1, :]
            smooth_loss = F.smooth_l1_loss(d_delta, torch.zeros_like(d_delta), beta=0.5)
        else:
            smooth_loss = torch.tensor(0.0, device=device, dtype=dtype)
        total = total + effect_w * effect_loss + reach_w * smooth_loss

    return total
