"""Causal multi-channel pairwise memory and optional static social tie prior.

Implements Appendix A Equations (1)-(3) of the DAS-DyGFormer proposal:
  * 3-channel directed interaction memory for RT (0), RE (1), MT (2)
  * Strictly causal lookup (t_k < t) over the FULL prior event stream (reaching
    beyond DyGFormer's bounded 32-event sequence window)
  * Continuous-time exponential decay:
        m_{ij}^{(r)}(t^-) = sum_{t_k < t, r_k = r} exp(-lambda_r * (t - t_k) / sigma_t)
        M_{ij}(t^-)       = sum_r w_r * m_{ij}^{(r)}(t^-)
        M_tilde_{ij}(t^-) = ln(1 + M_{ij}(t^-))
    with sigma_t = 3600.0 s (1 hour), lambda_r = Softplus(psi_r) > 0,
    w_r = Softplus(theta_r) > 0.
  * Controlled ablations:
      - full:         distinct learnable lambda_r and w_r per interaction type
      - untyped:      shared scalar lambda and shared scalar w across RT/RE/MT (A2)
      - no_decay:     lambda_r = 0 (pure causal count without forgetting) (A3)
      - static_prior: full + static follower tie indicator s_{uv} in {0, 1} (A4)
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

INTERACTION_TYPES = ("RT", "RE", "MT")
PAIR_SHIFT = 24  # supports up to 2^24 - 1 = 16,777,215 unique node IDs
DEFAULT_TIME_SCALE = 3600.0  # sigma_t = 3600 s (1 hour)


def _pack_pairs(u: np.ndarray, v: np.ndarray) -> np.ndarray:
    return (u.astype(np.int64, copy=False) << PAIR_SHIFT) | v.astype(np.int64, copy=False)


def decode_interaction_types(edge_ids: np.ndarray, edge_raw_features: np.ndarray) -> np.ndarray:
    """Decode RT=0, RE=1, MT=2 from the first 3 one-hot columns of edge_raw_features."""
    one_hot = edge_raw_features[edge_ids, :3]
    types = np.argmax(one_hot, axis=1).astype(np.int8)
    valid = (one_hot.sum(axis=1) > 0.5)
    if not np.all(valid):
        raise ValueError("Found edge(s) without valid one-hot RT/RE/MT features in columns [:3].")
    return types


class CausalDirectedPairIndex:
    """Read-only CSR index of directed events (u -> v, t, r) for strict t_k < t queries.

    Built from train_data during training and from full_data during validation/test.
    Every lookup enforces strict inequality t_k < query_time via searchsorted(side='left'),
    so neither future events nor same-timestamp events can ever leak into M_{ij}(t^-).
    """

    def __init__(
        self,
        src_node_ids: np.ndarray,
        dst_node_ids: np.ndarray,
        timestamps: np.ndarray,
        interaction_types: np.ndarray,
        time_scale: float = DEFAULT_TIME_SCALE,
    ) -> None:
        self.time_scale = float(time_scale)
        n = len(src_node_ids)
        if n == 0:
            self.unique_keys = np.empty(0, dtype=np.int64)
            self.offsets = np.zeros(1, dtype=np.int64)
            self.event_times = np.empty(0, dtype=np.float64)
            self.event_types = np.empty(0, dtype=np.int8)
            return

        src = np.asarray(src_node_ids, dtype=np.int64)
        dst = np.asarray(dst_node_ids, dtype=np.int64)
        ts = np.asarray(timestamps, dtype=np.float64)
        r = np.asarray(interaction_types, dtype=np.int8)

        max_id = int(max(src.max(), dst.max()))
        if max_id >= (1 << PAIR_SHIFT):
            raise ValueError(f"Node ID {max_id} exceeds PAIR_SHIFT={PAIR_SHIFT} packing capacity.")

        keys = _pack_pairs(src, dst)
        # Lexicographic sort by (pair_key, timestamp) so each pair's timestamps are sorted.
        order = np.lexsort((ts, keys))
        sorted_keys = keys[order]
        self.event_times = np.ascontiguousarray(ts[order], dtype=np.float64)
        self.event_types = np.ascontiguousarray(r[order], dtype=np.int8)

        unique_keys, start_idx, counts = np.unique(
            sorted_keys, return_index=True, return_counts=True
        )
        self.unique_keys = np.ascontiguousarray(unique_keys, dtype=np.int64)
        offsets = np.empty(len(unique_keys) + 1, dtype=np.int64)
        offsets[:-1] = start_idx
        offsets[-1] = n
        self.offsets = offsets

    @classmethod
    def from_data(
        cls,
        data: Any,
        edge_raw_features: np.ndarray,
        time_scale: float = DEFAULT_TIME_SCALE,
    ) -> "CausalDirectedPairIndex":
        types = decode_interaction_types(data.edge_ids, edge_raw_features)
        return cls(
            src_node_ids=data.src_node_ids,
            dst_node_ids=data.dst_node_ids,
            timestamps=data.node_interact_times,
            interaction_types=types,
            time_scale=time_scale,
        )

    def query_pairs(
        self,
        u: np.ndarray,
        v: np.ndarray,
        query_times: np.ndarray,
        max_events_per_pair: int = 16,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return strictly historical (t_k < query_time) deltas, types, and mask.

        Args:
            u: (M,) int64 source node IDs (0 = padding, ignored)
            v: (M,) int64 target node IDs (0 = padding, ignored)
            query_times: (M,) float64 query timestamps
            max_events_per_pair: maximum number of most-recent events per pair to retain

        Returns:
            delta_t:    (M, K) float32 non-negative time deltas scaled by 1/time_scale
            type_ids:   (M, K) int64 interaction types in {0, 1, 2}
            valid_mask: (M, K) bool mask indicating valid strictly-earlier events
        """
        u_arr = np.asarray(u, dtype=np.int64).ravel()
        v_arr = np.asarray(v, dtype=np.int64).ravel()
        t_arr = np.asarray(query_times, dtype=np.float64).ravel()
        m = len(u_arr)
        k = int(max_events_per_pair)

        delta_t = np.zeros((m, k), dtype=np.float32)
        type_ids = np.zeros((m, k), dtype=np.int64)
        valid_mask = np.zeros((m, k), dtype=np.bool_)

        if m == 0 or len(self.unique_keys) == 0:
            return delta_t, type_ids, valid_mask

        nonpad = (u_arr > 0) & (v_arr > 0)
        if not np.any(nonpad):
            return delta_t, type_ids, valid_mask

        active_idx = np.flatnonzero(nonpad)
        q_keys = _pack_pairs(u_arr[active_idx], v_arr[active_idx])
        pos = np.searchsorted(self.unique_keys, q_keys)
        in_bounds = pos < len(self.unique_keys)
        matched = np.zeros(len(active_idx), dtype=np.bool_)
        if np.any(in_bounds):
            matched[in_bounds] = self.unique_keys[pos[in_bounds]] == q_keys[in_bounds]

        hit_local = np.flatnonzero(matched)
        if len(hit_local) == 0:
            return delta_t, type_ids, valid_mask

        ev_times = self.event_times
        ev_types = self.event_types
        offsets = self.offsets
        inv_scale = 1.0 / self.time_scale

        for loc in hit_local:
            q_idx = active_idx[loc]
            p = pos[loc]
            start = int(offsets[p])
            end = int(offsets[p + 1])
            qt = float(t_arr[q_idx])
            # side='left' guarantees every index < cutoff satisfies ev_times[idx] < qt strictly.
            cutoff = start + int(np.searchsorted(ev_times[start:end], qt, side="left"))
            if cutoff <= start:
                continue
            lo = max(start, cutoff - k)
            cnt = cutoff - lo
            delta_t[q_idx, :cnt] = ((qt - ev_times[lo:cutoff]) * inv_scale).astype(np.float32)
            type_ids[q_idx, :cnt] = ev_types[lo:cutoff]
            valid_mask[q_idx, :cnt] = True

        return delta_t, type_ids, valid_mask


class StaticSocialPrior:
    """CPU-only memory-safe lookup for static follower ties s_{uv} in {0, 1} (Ablation A4)."""

    def __init__(self, sorted_keys: np.ndarray) -> None:
        self.sorted_keys = np.ascontiguousarray(sorted_keys, dtype=np.int64)

    @classmethod
    def from_npy(cls, path: str | Path) -> "StaticSocialPrior":
        keys = np.load(path, allow_pickle=False)
        return cls(keys)

    @classmethod
    def from_edges(cls, src: np.ndarray, dst: np.ndarray) -> "StaticSocialPrior":
        keys = np.unique(_pack_pairs(src, dst))
        return cls(keys)

    def lookup(self, u: np.ndarray, v: np.ndarray) -> np.ndarray:
        """Return float32 array of shape (len(u),) with 1.0 if directed edge (u->v) exists."""
        u_arr = np.asarray(u, dtype=np.int64).ravel()
        v_arr = np.asarray(v, dtype=np.int64).ravel()
        out = np.zeros(len(u_arr), dtype=np.float32)
        if len(u_arr) == 0 or len(self.sorted_keys) == 0:
            return out
        nonpad = (u_arr > 0) & (v_arr > 0)
        if not np.any(nonpad):
            return out
        idx = np.flatnonzero(nonpad)
        q_keys = _pack_pairs(u_arr[idx], v_arr[idx])
        pos = np.searchsorted(self.sorted_keys, q_keys)
        in_bounds = pos < len(self.sorted_keys)
        if np.any(in_bounds):
            hits = np.zeros(len(idx), dtype=np.bool_)
            hits[in_bounds] = self.sorted_keys[pos[in_bounds]] == q_keys[in_bounds]
            out[idx[hits]] = 1.0
        return out


class MultiChannelCausalMemory(nn.Module):
    """Differentiable multi-channel exponential-decay memory module (Appendix A Eq. 1-3).

    Computes:
        M_{ij}(t^-)       = sum_{t_k < t} w_{r_k} * exp(-lambda_{r_k} * delta_t_k)
        M_tilde_{ij}(t^-) = ln(1 + M_{ij}(t^-))

    Modes:
        * 'full' / 'static_prior': distinct learnable lambda_r and w_r for RT, RE, MT.
        * 'untyped' (Ablation A2): shared scalar lambda and shared scalar w across types.
        * 'no_decay' (Ablation A3): lambda_r = 0 (pure count), learnable type weights w_r.
    """

    VALID_MODES = ("full", "untyped", "no_decay", "static_prior")

    def __init__(
        self,
        num_types: int = 3,
        das_mode: str = "full",
        init_decay_rate: float = 0.25,
        init_type_weight: float = 1.0,
    ) -> None:
        super().__init__()
        if das_mode not in self.VALID_MODES:
            raise ValueError(f"Unknown das_mode={das_mode!r}; expected one of {self.VALID_MODES}")
        self.num_types = int(num_types)
        self.das_mode = das_mode

        # Inverse softplus initialization so Softplus(param) starts at target value.
        def _inv_softplus(y: float) -> float:
            return math.log(math.expm1(max(y, 1e-6)))

        if das_mode == "untyped":
            self.psi = nn.Parameter(torch.tensor([_inv_softplus(init_decay_rate)], dtype=torch.float32))
            self.theta = nn.Parameter(torch.tensor([_inv_softplus(init_type_weight)], dtype=torch.float32))
        elif das_mode == "no_decay":
            self.register_parameter("psi", None)
            self.theta = nn.Parameter(
                torch.full((self.num_types,), _inv_softplus(init_type_weight), dtype=torch.float32)
            )
        else:
            self.psi = nn.Parameter(
                torch.full((self.num_types,), _inv_softplus(init_decay_rate), dtype=torch.float32)
            )
            self.theta = nn.Parameter(
                torch.full((self.num_types,), _inv_softplus(init_type_weight), dtype=torch.float32)
            )

    def decay_rates(self) -> torch.Tensor:
        """Return (num_types,) non-negative decay rates lambda_r (per hour)."""
        device = self.theta.device
        if self.das_mode == "no_decay":
            return torch.zeros(self.num_types, dtype=torch.float32, device=device)
        lam = F.softplus(self.psi)
        if self.das_mode == "untyped":
            return lam.expand(self.num_types)
        return lam

    def type_weights(self) -> torch.Tensor:
        """Return (num_types,) positive interaction-type weights w_r."""
        w = F.softplus(self.theta)
        if self.das_mode == "untyped":
            return w.expand(self.num_types)
        return w

    def forward(
        self,
        delta_t: torch.Tensor,
        type_ids: torch.Tensor,
        valid_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Compute log-bounded causal memory M_tilde_{ij}(t^-) = ln(1 + M_{ij}(t^-)).

        Args:
            delta_t:    (..., K) float32 >= 0 (hours since past interaction)
            type_ids:   (..., K) int64 in {0, 1, 2}
            valid_mask: (..., K) bool

        Returns:
            M_tilde: (...) float32 >= 0
        """
        lam = self.decay_rates()   # (3,)
        w = self.type_weights()    # (3,)

        lam_k = lam[type_ids]
        w_k = w[type_ids]
        # Clamp delta_t >= 0 defensively; decay is bounded in (0, 1].
        dt = torch.clamp(delta_t, min=0.0)
        decay = torch.exp(-lam_k * dt)
        contrib = w_k * decay * valid_mask.to(dt.dtype)
        memory_raw = contrib.sum(dim=-1)
        return torch.log1p(torch.clamp(memory_raw, min=0.0))

    @torch.no_grad()
    def export_params(self) -> dict[str, Any]:
        lam = self.decay_rates().detach().cpu().tolist()
        w = self.type_weights().detach().cpu().tolist()
        half_lives = [
            (math.log(2.0) / r if r > 1e-8 else float("inf"))
            for r in lam
        ]
        return {
            "das_mode": self.das_mode,
            "lambda_per_hour": {name: float(val) for name, val in zip(INTERACTION_TYPES, lam)},
            "half_life_hours": {
                name: (None if math.isinf(val) else float(val))
                for name, val in zip(INTERACTION_TYPES, half_lives)
            },
            "type_weights": {name: float(val) for name, val in zip(INTERACTION_TYPES, w)},
        }
