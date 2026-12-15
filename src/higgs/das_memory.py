"""Causal multi-channel pairwise memory, causal node roles, and static social prior.

Implements DAS-DyGFormer v2 memory components:
  * Multi-channel directed interaction memory (e.g. RT=0, RE=1, MT=2 on Higgs, or
    configurable num_types for other datasets such as sx-mathoverflow / UCI / Enron).
  * Strictly causal lookup (t_k < t) over the FULL prior event stream for:
      1. Directed pair histories (u -> v)
      2. Per-node directional activity & role profiles (out/in counts, asymmetry, recency)
  * Continuous-time exponential decay with Hierarchical Shrinkage:
        psi_r   = psi_shared + delta_psi_r,       lambda_r = Softplus(psi_r) > 0
        theta_r = theta_shared + delta_theta_r,   w_r      = Softplus(theta_r) > 0
        m_{ij}^{(r)}(t^-) = sum_{t_k < t, r_k = r} exp(-lambda_r * (t - t_k) / sigma_t)
        M_{ij}(t^-)       = sum_r w_r * m_{ij}^{(r)}(t^-)
        M_tilde_{ij}(t^-) = ln(1 + M_{ij}(t^-))
  * StaticSocialPrior robustness & zero-leakage utilities:
      - subsample(keep_ratio, seed): random edge dropout (e.g., 50% / 80% removal)
      - from_prewindow(data, fraction=0.2): 100% leakage-free static backbone built
        strictly from the earliest chronological slice of interactions.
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


def _inv_softplus(y: float) -> float:
    return math.log(math.expm1(max(float(y), 1e-6)))


def decode_interaction_types(
    edge_ids: np.ndarray,
    edge_raw_features: np.ndarray,
    num_types: int = 3,
) -> np.ndarray:
    """Decode interaction type IDs in {0, ..., num_types - 1}.

    For single-relation datasets (num_types <= 1), returns an all-zero int8 array.
    For multi-channel datasets (num_types > 1, e.g. RT/RE/MT on Higgs), decodes the
    first `num_types` one-hot columns of `edge_raw_features`.
    """
    eids = np.asarray(edge_ids, dtype=np.int64)
    if num_types <= 1:
        return np.zeros(len(eids), dtype=np.int8)
    if edge_raw_features.shape[1] < num_types:
        raise ValueError(
            f"edge_raw_features has {edge_raw_features.shape[1]} columns, "
            f"cannot decode {num_types} one-hot interaction types."
        )
    one_hot = edge_raw_features[eids, :num_types]
    types = np.argmax(one_hot, axis=1).astype(np.int8)
    valid = one_hot.sum(axis=1) > 0.5
    if not np.all(valid):
        raise ValueError(
            f"Found edge(s) without valid one-hot interaction features in columns [:{num_types}]."
        )
    return types


class CausalDirectedPairIndex:
    """Read-only CSR index of directed events (u -> v, t, r) + causal node role index.

    Built from train_data during training and from full_data during validation/test.
    Every lookup enforces strict inequality t_k < query_time via searchsorted(side='left'),
    so neither future events nor same-timestamp events can ever leak into M_{ij}(t^-) or
    into directional node role profiles.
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
            self.num_nodes_indexed = 1
            self.out_offsets = np.zeros(2, dtype=np.int64)
            self.out_times = np.empty(0, dtype=np.float64)
            self.in_offsets = np.zeros(2, dtype=np.int64)
            self.in_times = np.empty(0, dtype=np.float64)
            return

        src = np.asarray(src_node_ids, dtype=np.int64)
        dst = np.asarray(dst_node_ids, dtype=np.int64)
        ts = np.asarray(timestamps, dtype=np.float64)
        r = np.asarray(interaction_types, dtype=np.int8)

        max_id = int(max(src.max(), dst.max()))
        if max_id >= (1 << PAIR_SHIFT):
            raise ValueError(f"Node ID {max_id} exceeds PAIR_SHIFT={PAIR_SHIFT} packing capacity.")

        # 1. Directed pair CSR index sorted by (pair_key, timestamp).
        keys = _pack_pairs(src, dst)
        order = np.lexsort((ts, keys))
        sorted_keys = keys[order]
        self.event_times = np.ascontiguousarray(ts[order], dtype=np.float64)
        self.event_types = np.ascontiguousarray(r[order], dtype=np.int8)

        unique_keys, start_idx = np.unique(sorted_keys, return_index=True)
        self.unique_keys = np.ascontiguousarray(unique_keys, dtype=np.int64)
        offsets = np.empty(len(unique_keys) + 1, dtype=np.int64)
        offsets[:-1] = start_idx
        offsets[-1] = n
        self.offsets = offsets

        # 2. Per-node outgoing & incoming timestamp CSR indices for strictly causal node roles.
        self.num_nodes_indexed = max_id + 1

        out_order = np.lexsort((ts, src))
        self.out_times = np.ascontiguousarray(ts[out_order], dtype=np.float64)
        out_counts = np.bincount(src, minlength=self.num_nodes_indexed)
        self.out_offsets = np.empty(self.num_nodes_indexed + 1, dtype=np.int64)
        self.out_offsets[0] = 0
        np.cumsum(out_counts, out=self.out_offsets[1:])

        in_order = np.lexsort((ts, dst))
        self.in_times = np.ascontiguousarray(ts[in_order], dtype=np.float64)
        in_counts = np.bincount(dst, minlength=self.num_nodes_indexed)
        self.in_offsets = np.empty(self.num_nodes_indexed + 1, dtype=np.int64)
        self.in_offsets[0] = 0
        np.cumsum(in_counts, out=self.in_offsets[1:])

    @classmethod
    def from_data(
        cls,
        data: Any,
        edge_raw_features: np.ndarray,
        time_scale: float = DEFAULT_TIME_SCALE,
        num_types: int = 3,
    ) -> "CausalDirectedPairIndex":
        types = decode_interaction_types(
            data.edge_ids, edge_raw_features, num_types=num_types
        )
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
            type_ids:   (M, K) int64 interaction types in {0, ..., num_types - 1}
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

        if k <= 0:
            return delta_t, type_ids, valid_mask

        ev_times = self.event_times
        ev_types = self.event_types
        offsets = self.offsets
        inv_scale = 1.0 / self.time_scale

        hit_q_idx = active_idx[hit_local]
        hit_p = pos[hit_local]
        starts = offsets[hit_p]
        ends = offsets[hit_p + 1]
        counts = ends - starts

        # Vectorized fast path for single-event pairs (>85% of pairs in sparse social graphs).
        single_mask = counts == 1
        if np.any(single_mask):
            s_q = hit_q_idx[single_mask]
            s_start = starts[single_mask]
            s_t0 = ev_times[s_start]
            s_qt = t_arr[s_q]
            strict = s_t0 < s_qt
            if np.any(strict):
                v_q = s_q[strict]
                v_start = s_start[strict]
                delta_t[v_q, 0] = ((s_qt[strict] - s_t0[strict]) * inv_scale).astype(np.float32)
                type_ids[v_q, 0] = ev_types[v_start]
                valid_mask[v_q, 0] = True

        # Multi-event pairs (counts > 1): binary search strictly before qt.
        multi_idx = np.flatnonzero(~single_mask)
        for mi in multi_idx:
            q_idx = int(hit_q_idx[mi])
            start = int(starts[mi])
            end = int(ends[mi])
            qt = float(t_arr[q_idx])
            cutoff = start + int(np.searchsorted(ev_times[start:end], qt, side="left"))
            if cutoff <= start:
                continue
            lo = max(start, cutoff - k)
            cnt = cutoff - lo
            delta_t[q_idx, :cnt] = ((qt - ev_times[lo:cutoff]) * inv_scale).astype(np.float32)
            type_ids[q_idx, :cnt] = ev_types[lo:cutoff]
            valid_mask[q_idx, :cnt] = True

        return delta_t, type_ids, valid_mask

    def query_node_roles(
        self,
        node_ids: np.ndarray,
        query_times: np.ndarray,
        recency_scale: float = 24.0,
    ) -> np.ndarray:
        """Return strictly causal 4-D directional role features per (node, query_time).

        Features (all computed strictly from events with t_k < query_time):
            [0] log1p(out_count)                         : outgoing activity intensity
            [1] log1p(in_count)                          : incoming activity intensity
            [2] (out_count - in_count) / (out + in + 1)  : directional role asymmetry in (-1, 1)
            [3] exp(-dt_last / recency_scale)            : causal recency in [0, 1] (0 if unseen)

        Unseen inductive nodes (ID >= num_nodes_indexed) and padding (ID <= 0)
        safely receive [0, 0, 0, 0].
        """
        n_arr = np.asarray(node_ids, dtype=np.int64).ravel()
        t_arr = np.asarray(query_times, dtype=np.float64).ravel()
        m = len(n_arr)
        feats = np.zeros((m, 4), dtype=np.float32)
        if m == 0 or self.num_nodes_indexed <= 1:
            return feats

        out_off = self.out_offsets
        out_ts = self.out_times
        in_off = self.in_offsets
        in_ts = self.in_times
        max_valid = self.num_nodes_indexed
        inv_scale = 1.0 / self.time_scale
        inv_recency = 1.0 / max(float(recency_scale), 1e-6)

        for i in range(m):
            nid = int(n_arr[i])
            if nid <= 0 or nid >= max_valid:
                continue
            qt = float(t_arr[i])

            o_start = int(out_off[nid])
            o_end = int(out_off[nid + 1])
            out_cnt = 0
            last_t = -math.inf
            if o_end > o_start:
                if o_end - o_start == 1:
                    if out_ts[o_start] < qt:
                        out_cnt = 1
                        last_t = float(out_ts[o_start])
                else:
                    o_cut = o_start + int(np.searchsorted(out_ts[o_start:o_end], qt, side="left"))
                    out_cnt = o_cut - o_start
                    if out_cnt > 0:
                        last_t = float(out_ts[o_cut - 1])

            i_start = int(in_off[nid])
            i_end = int(in_off[nid + 1])
            in_cnt = 0
            if i_end > i_start:
                if i_end - i_start == 1:
                    if in_ts[i_start] < qt:
                        in_cnt = 1
                        t_val = float(in_ts[i_start])
                        if t_val > last_t:
                            last_t = t_val
                else:
                    i_cut = i_start + int(np.searchsorted(in_ts[i_start:i_end], qt, side="left"))
                    in_cnt = i_cut - i_start
                    if in_cnt > 0:
                        t_val = float(in_ts[i_cut - 1])
                        if t_val > last_t:
                            last_t = t_val

            total = out_cnt + in_cnt
            if total == 0:
                continue

            feats[i, 0] = math.log1p(out_cnt)
            feats[i, 1] = math.log1p(in_cnt)
            feats[i, 2] = (out_cnt - in_cnt) / (total + 1.0)
            dt_hours = max(0.0, (qt - last_t) * inv_scale)
            feats[i, 3] = math.exp(-dt_hours * inv_recency)

        return feats


class StaticSocialPrior:
    """CPU-only memory-safe lookup for static follower ties s_{uv} in {0, 1} (Ablation A4).

    Supports:
      * Loading full snapshot keys from disk (`from_npy`)
      * Random edge dropout (`subsample(keep_ratio, seed)`) for snapshot robustness studies
      * Leakage-free construction from an early temporal pre-window (`from_prewindow`)
    """

    def __init__(self, sorted_keys: np.ndarray, source_desc: str = "custom") -> None:
        self.sorted_keys = np.ascontiguousarray(sorted_keys, dtype=np.int64)
        self.source_desc = str(source_desc)

    @property
    def num_edges(self) -> int:
        return int(len(self.sorted_keys))

    @classmethod
    def from_npy(cls, path: str | Path) -> "StaticSocialPrior":
        p = Path(path)
        keys = np.load(p, allow_pickle=False)
        return cls(keys, source_desc=f"npy:{p.name}")

    @classmethod
    def from_edges(
        cls,
        src: np.ndarray,
        dst: np.ndarray,
        source_desc: str = "edges",
    ) -> "StaticSocialPrior":
        if len(src) == 0:
            return cls(np.empty(0, dtype=np.int64), source_desc=source_desc)
        keys = np.unique(_pack_pairs(src, dst))
        return cls(keys, source_desc=source_desc)

    @classmethod
    def from_prewindow(
        cls,
        data: Any,
        fraction: float = 0.2,
        cutoff_time: float | None = None,
    ) -> "StaticSocialPrior":
        """Build a 100% leakage-free static backbone from events strictly before cutoff_time."""
        ts = np.asarray(data.node_interact_times, dtype=np.float64)
        src = np.asarray(data.src_node_ids, dtype=np.int64)
        dst = np.asarray(data.dst_node_ids, dtype=np.int64)
        if len(ts) == 0:
            return cls(np.empty(0, dtype=np.int64), source_desc="prewindow:empty")
        if cutoff_time is None:
            if not (0.0 < float(fraction) < 1.0):
                raise ValueError(f"fraction must be in (0, 1), got {fraction}")
            cutoff_time = float(np.quantile(ts, fraction))
        mask = ts < float(cutoff_time)
        return cls.from_edges(
            src[mask],
            dst[mask],
            source_desc=f"prewindow:cutoff={cutoff_time:.1f}",
        )

    def subsample(self, keep_ratio: float, seed: int = 0) -> "StaticSocialPrior":
        """Deterministically retain approximately `keep_ratio` fraction of static edges."""
        ratio = float(keep_ratio)
        if not (0.0 <= ratio <= 1.0):
            raise ValueError(f"keep_ratio must be in [0, 1], got {keep_ratio}")
        n = len(self.sorted_keys)
        if ratio >= 1.0 or n == 0:
            return StaticSocialPrior(
                self.sorted_keys.copy(),
                source_desc=f"{self.source_desc}:keep=1.00",
            )
        if ratio <= 0.0:
            return StaticSocialPrior(
                np.empty(0, dtype=np.int64),
                source_desc=f"{self.source_desc}:keep=0.00",
            )
        rng = np.random.RandomState(seed)
        mask = rng.random_sample(n) < ratio
        # Filtering a sorted array preserves ascending order without re-sorting.
        return StaticSocialPrior(
            self.sorted_keys[mask],
            source_desc=f"{self.source_desc}:keep={ratio:.2f}:seed={seed}",
        )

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
    """Differentiable multi-channel exponential-decay memory with Hierarchical Shrinkage.

    Computes:
        M_{ij}(t^-)       = sum_{t_k < t} w_{r_k} * exp(-lambda_{r_k} * delta_t_k)
        M_tilde_{ij}(t^-) = ln(1 + M_{ij}(t^-))

    With `hierarchical_shrinkage=True` (default in v2), `shrinkage_penalty()` computes
    exact Empirical-Bayes group-mean shrinkage over leaf parameters `psi` and `theta`:
        R_shrink = sum_r (psi_r - mean(psi))^2 + sum_r (theta_r - mean(theta))^2
    so sparse interaction channels (e.g., RE and MT) borrow statistical strength from
    the shared mean without adding redundant shift parameters or breaking leaf `.grad`.

    Modes:
        * 'full' / 'static_prior': per-type leaf lambda_r and w_r (hierarchically shrunk)
        * 'untyped' (Ablation A2): shared scalar lambda and shared scalar w across types
        * 'no_decay' (Ablation A3): lambda_r = 0 (pure count), learnable type weights w_r
    """

    VALID_MODES = ("full", "untyped", "no_decay", "static_prior")

    def __init__(
        self,
        num_types: int = 3,
        das_mode: str = "full",
        init_decay_rate: float = 0.25,
        init_type_weight: float = 1.0,
        hierarchical_shrinkage: bool = True,
        type_names: tuple[str, ...] | None = None,
    ) -> None:
        super().__init__()
        if das_mode not in self.VALID_MODES:
            raise ValueError(f"Unknown das_mode={das_mode!r}; expected one of {self.VALID_MODES}")
        self.num_types = int(num_types)
        self.das_mode = das_mode
        self.hierarchical_shrinkage = bool(hierarchical_shrinkage)
        if type_names is not None:
            if len(type_names) != self.num_types:
                raise ValueError(f"len(type_names)={len(type_names)} != num_types={self.num_types}")
            self.type_names = tuple(type_names)
        elif self.num_types == len(INTERACTION_TYPES):
            self.type_names = INTERACTION_TYPES
        else:
            self.type_names = tuple(f"type_{i}" for i in range(self.num_types))

        init_psi = _inv_softplus(init_decay_rate)
        init_theta = _inv_softplus(init_type_weight)

        if das_mode == "no_decay":
            self.register_parameter("psi", None)
        elif das_mode == "untyped" or self.num_types <= 1:
            self.psi = nn.Parameter(torch.tensor([init_psi], dtype=torch.float32))
        else:
            self.psi = nn.Parameter(
                torch.full((self.num_types,), init_psi, dtype=torch.float32)
            )

        if das_mode == "untyped" or self.num_types <= 1:
            self.theta = nn.Parameter(torch.tensor([init_theta], dtype=torch.float32))
        else:
            self.theta = nn.Parameter(
                torch.full((self.num_types,), init_theta, dtype=torch.float32)
            )

    @property
    def device(self) -> torch.device:
        return self.theta.device

    def decay_rates(self) -> torch.Tensor:
        """Return (num_types,) non-negative decay rates lambda_r (per hour)."""
        dev = self.theta.device
        if self.das_mode == "no_decay" or self.psi is None:
            return torch.zeros(self.num_types, dtype=torch.float32, device=dev)
        lam = F.softplus(self.psi)
        if lam.numel() == 1 and self.num_types > 1:
            return lam.expand(self.num_types)
        return lam

    def type_weights(self) -> torch.Tensor:
        """Return (num_types,) positive interaction-type weights w_r."""
        w = F.softplus(self.theta)
        if w.numel() == 1 and self.num_types > 1:
            return w.expand(self.num_types)
        return w

    def shrinkage_penalty(self) -> torch.Tensor:
        """Group-mean hierarchical shrinkage penalty sum_r (p_r - mean(p))^2."""
        zero = torch.zeros((), dtype=torch.float32, device=self.theta.device)
        if not self.hierarchical_shrinkage or self.num_types <= 1 or self.das_mode == "untyped":
            return zero
        pen = zero
        if self.psi is not None and self.psi.numel() > 1:
            pen = pen + ((self.psi - self.psi.mean()) ** 2).sum()
        if self.theta.numel() > 1:
            pen = pen + ((self.theta - self.theta.mean()) ** 2).sum()
        return pen

    def forward(
        self,
        delta_t: torch.Tensor,
        type_ids: torch.Tensor,
        valid_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Compute log-bounded causal memory M_tilde_{ij}(t^-) = ln(1 + M_{ij}(t^-)).

        Args:
            delta_t:    (..., K) float32 >= 0 (hours since past interaction)
            type_ids:   (..., K) int64 in {0, ..., num_types - 1}
            valid_mask: (..., K) bool

        Returns:
            M_tilde: (...) float32 >= 0
        """
        lam = self.decay_rates()   # (R,)
        w = self.type_weights()    # (R,)

        lam_k = lam[type_ids]
        w_k = w[type_ids]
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
        psi_mean = None if self.psi is None else self.psi.detach().mean()
        theta_mean = self.theta.detach().mean()

        out: dict[str, Any] = {
            "das_mode": self.das_mode,
            "hierarchical_shrinkage": self.hierarchical_shrinkage,
            "num_types": self.num_types,
            "lambda_per_hour": {name: float(val) for name, val in zip(self.type_names, lam)},
            "half_life_hours": {
                name: (None if math.isinf(val) else float(val))
                for name, val in zip(self.type_names, half_lives)
            },
            "type_weights": {name: float(val) for name, val in zip(self.type_names, w)},
            "type_weight_shared": float(F.softplus(theta_mean).cpu().item()),
            "lambda_shared_per_hour": (
                0.0 if psi_mean is None else float(F.softplus(psi_mean).cpu().item())
            ),
            "shrinkage_l2": float(self.shrinkage_penalty().detach().cpu().item()),
        }
        if self.psi is not None and self.psi.numel() == self.num_types:
            deltas = (self.psi.detach() - psi_mean).cpu().tolist()
            out["delta_psi"] = {name: float(v) for name, v in zip(self.type_names, deltas)}
        if self.theta.numel() == self.num_types:
            deltas = (self.theta.detach() - theta_mean).cpu().tolist()
            out["delta_theta"] = {name: float(v) for name, v in zip(self.type_names, deltas)}
        return out
