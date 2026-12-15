"""DAS-DyGFormer v2: Dynamic Attention Steering in Continuous-Time Graph Transformers.

Extends DyGLib's DyGFormer without modifying upstream source files.
Injects strictly causal, smoothly bounded, zero-initialized steering biases into
each Transformer layer/head's self-attention logits before Softmax:
  1. Bidirectional patch-level neighbor memory bias:
       - Outgoing anchor->neighbor memory b_self     with per-head gamma_self (init = 0)
       - Incoming neighbor->anchor memory b_self_rev with per-head gamma_self_rev (init = 0)
  2. Asymmetric directed cross-endpoint pair memory bias:
       - Direct repetition (u -> v) on src->dst block with per-head gamma_cross (init = 0)
       - Reciprocity      (v -> u) on dst->src block with per-head gamma_cross_rev (init = 0)
  3. Strictly causal cold-pair / inductive signals (active even when (u, v) never interacted):
       - Directed 2-hop decayed neighbor co-occurrence chains (u->j->v, v->j->u)
         and shared-neighbor co-activity (u->j<-v, u<-j->v) at token-pair resolution
       - Causal directional node-role compatibility (out/in degree asymmetry & recency)
  4. (Ablation A4: das_mode='static_prior') Asymmetric static follower ties s_{u->v} / s_{v->u}
     on cross-attention blocks with per-head beta_static / beta_static_rev (init = 0).
  5. Smooth soft-clipping `max_attn_bias * tanh(attn_bias / max_attn_bias)` prevents Softmax
     saturation while keeping unit gradient (derivative = 1) at zero initialization.

Because all steering scalars initialize to exact 0.0, epoch-0 forward dynamics
match vanilla unsteered DyGFormer attention identically.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from models.DyGFormer import DyGFormer
from higgs.das_memory import (
    CausalDirectedPairIndex,
    MultiChannelCausalMemory,
    StaticSocialPrior,
)


class SteeredMultiheadAttention(nn.Module):
    """Multi-head self-attention supporting additive per-head logit steering bias."""

    def __init__(self, embed_dim: int, num_heads: int, dropout: float = 0.1) -> None:
        super().__init__()
        if embed_dim % num_heads != 0:
            raise ValueError(f"embed_dim ({embed_dim}) must be divisible by num_heads ({num_heads})")
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.scale = 1.0 / math.sqrt(self.head_dim)

        self.q_proj = nn.Linear(embed_dim, embed_dim)
        self.k_proj = nn.Linear(embed_dim, embed_dim)
        self.v_proj = nn.Linear(embed_dim, embed_dim)
        self.out_proj = nn.Linear(embed_dim, embed_dim)
        self.attn_dropout = nn.Dropout(dropout)

    def forward(
        self,
        x: torch.Tensor,
        attn_bias: torch.Tensor | None = None,
        return_attn: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            x: (B, L, D)
            attn_bias: optional (B, H, L, L) or broadcastable additive bias on QK^T / sqrt(d_k)
            return_attn: if True, also return pre-dropout softmax attention weights (B, H, L, L)
        Returns:
            output (B, L, D), or (output, attn_probs) when return_attn=True
        """
        bsz, seq_len, dim = x.shape
        q = self.q_proj(x).view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)

        logits = torch.matmul(q, k.transpose(-2, -1)) * self.scale  # (B, H, L, L)
        if attn_bias is not None:
            logits = logits + attn_bias

        attn_probs = F.softmax(logits, dim=-1)
        attn_weights = self.attn_dropout(attn_probs)
        context = torch.matmul(attn_weights, v)  # (B, H, L, head_dim)
        context = context.transpose(1, 2).contiguous().view(bsz, seq_len, dim)
        out = self.out_proj(context)
        if return_attn:
            return out, attn_probs
        return out


class SteeredTransformerEncoder(nn.Module):
    """Pre-Norm Transformer block with zero-initialized, smoothly bounded DAS steering."""

    def __init__(
        self,
        attention_dim: int,
        num_heads: int,
        dropout: float = 0.1,
        use_static_prior: bool = False,
        use_bidirectional_neighbor_bias: bool = True,
        use_cold_pair_signals: bool = True,
        max_attn_bias: float | None = 5.0,
    ) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.use_static_prior = bool(use_static_prior)
        self.use_bidirectional_neighbor_bias = bool(use_bidirectional_neighbor_bias)
        self.use_cold_pair_signals = bool(use_cold_pair_signals)
        self.max_attn_bias = None if (max_attn_bias is None or max_attn_bias <= 0) else float(max_attn_bias)

        self.norm1 = nn.LayerNorm(attention_dim)
        self.multi_head_attention = SteeredMultiheadAttention(
            embed_dim=attention_dim, num_heads=num_heads, dropout=dropout
        )
        self.dropout1 = nn.Dropout(dropout)

        self.norm2 = nn.LayerNorm(attention_dim)
        self.ffn = nn.Sequential(
            nn.Linear(attention_dim, attention_dim * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(attention_dim * 4, attention_dim),
            nn.Dropout(dropout),
        )

        # Learnable per-head steering scalars initialized to exact 0.0.
        self.gamma_self = nn.Parameter(torch.zeros(num_heads, dtype=torch.float32))
        self.gamma_cross = nn.Parameter(torch.zeros(num_heads, dtype=torch.float32))
        self.gamma_cross_rev = nn.Parameter(torch.zeros(num_heads, dtype=torch.float32))

        if self.use_bidirectional_neighbor_bias:
            self.gamma_self_rev = nn.Parameter(torch.zeros(num_heads, dtype=torch.float32))
        else:
            self.register_parameter("gamma_self_rev", None)

        if self.use_cold_pair_signals:
            self.gamma_role = nn.Parameter(torch.zeros(num_heads, dtype=torch.float32))
            self.gamma_dir_cooc_chain = nn.Parameter(torch.zeros(num_heads, dtype=torch.float32))
            self.gamma_dir_cooc_shared = nn.Parameter(torch.zeros(num_heads, dtype=torch.float32))
        else:
            self.register_parameter("gamma_role", None)
            self.register_parameter("gamma_dir_cooc_chain", None)
            self.register_parameter("gamma_dir_cooc_shared", None)

        if self.use_static_prior:
            self.beta_static = nn.Parameter(torch.zeros(num_heads, dtype=torch.float32))
            self.beta_static_rev = nn.Parameter(torch.zeros(num_heads, dtype=torch.float32))
        else:
            self.register_parameter("beta_static", None)
            self.register_parameter("beta_static_rev", None)

    def _combine_bias(
        self,
        b_self: torch.Tensor | None = None,
        b_cross: torch.Tensor | None = None,
        b_static: torch.Tensor | None = None,
        b_self_rev: torch.Tensor | None = None,
        b_cross_rev: torch.Tensor | None = None,
        b_static_rev: torch.Tensor | None = None,
        b_role: torch.Tensor | None = None,
        b_dir_cooc_chain: torch.Tensor | None = None,
        b_dir_cooc_shared: torch.Tensor | None = None,
    ) -> torch.Tensor | None:
        attn_bias: torch.Tensor | None = None

        def _add(param: nn.Parameter | None, tensor: torch.Tensor | None) -> None:
            nonlocal attn_bias
            if param is None or tensor is None:
                return
            term = param.view(1, self.num_heads, 1, 1) * tensor
            attn_bias = term if attn_bias is None else (attn_bias + term)

        _add(self.gamma_self, b_self)
        _add(self.gamma_self_rev, b_self_rev)
        _add(self.gamma_cross, b_cross)
        _add(self.gamma_cross_rev, b_cross_rev)
        _add(self.gamma_role, b_role)
        _add(self.gamma_dir_cooc_chain, b_dir_cooc_chain)
        _add(self.gamma_dir_cooc_shared, b_dir_cooc_shared)
        if self.use_static_prior:
            _add(self.beta_static, b_static)
            _add(self.beta_static_rev, b_static_rev)

        if attn_bias is not None and self.max_attn_bias is not None:
            # Smooth soft-clipping: identity slope at 0, strictly bounded in (-M, +M).
            attn_bias = self.max_attn_bias * torch.tanh(attn_bias / self.max_attn_bias)

        return attn_bias

    def forward(
        self,
        inputs: torch.Tensor,
        b_self: torch.Tensor | None = None,
        b_cross: torch.Tensor | None = None,
        b_static: torch.Tensor | None = None,
        b_self_rev: torch.Tensor | None = None,
        b_cross_rev: torch.Tensor | None = None,
        b_static_rev: torch.Tensor | None = None,
        b_role: torch.Tensor | None = None,
        b_dir_cooc_chain: torch.Tensor | None = None,
        b_dir_cooc_shared: torch.Tensor | None = None,
        return_attn: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        attn_bias = self._combine_bias(
            b_self=b_self,
            b_cross=b_cross,
            b_static=b_static,
            b_self_rev=b_self_rev,
            b_cross_rev=b_cross_rev,
            b_static_rev=b_static_rev,
            b_role=b_role,
            b_dir_cooc_chain=b_dir_cooc_chain,
            b_dir_cooc_shared=b_dir_cooc_shared,
        )

        h = self.norm1(inputs)
        if return_attn:
            h, attn_probs = self.multi_head_attention(h, attn_bias=attn_bias, return_attn=True)
        else:
            h = self.multi_head_attention(h, attn_bias=attn_bias, return_attn=False)
            attn_probs = None
        x = inputs + self.dropout1(h)
        x = x + self.ffn(self.norm2(x))
        if return_attn:
            return x, attn_probs
        return x


class DASDyGFormer(DyGFormer):
    """DyGFormer equipped with strictly causal Dynamic Attention Steering (DAS v2)."""

    def __init__(
        self,
        node_raw_features: np.ndarray,
        edge_raw_features: np.ndarray,
        neighbor_sampler: Any,
        pair_index: CausalDirectedPairIndex,
        time_feat_dim: int = 100,
        channel_embedding_dim: int = 50,
        patch_size: int = 1,
        num_layers: int = 2,
        num_heads: int = 2,
        dropout: float = 0.1,
        max_input_sequence_length: int = 32,
        device: str = "cpu",
        das_mode: str = "full",
        max_events_per_pair: int = 16,
        static_prior: StaticSocialPrior | None = None,
        hierarchical_shrinkage: bool = True,
        shrinkage_weight: float = 1e-2,
        max_attn_bias: float | None = 5.0,
        use_bidirectional_neighbor_bias: bool = True,
        use_cold_pair_signals: bool = True,
        num_interaction_types: int = 3,
        interaction_type_names: tuple[str, ...] | None = None,
    ) -> None:
        super().__init__(
            node_raw_features=node_raw_features,
            edge_raw_features=edge_raw_features,
            neighbor_sampler=neighbor_sampler,
            time_feat_dim=time_feat_dim,
            channel_embedding_dim=channel_embedding_dim,
            patch_size=patch_size,
            num_layers=num_layers,
            num_heads=num_heads,
            dropout=dropout,
            max_input_sequence_length=max_input_sequence_length,
            device=device,
        )
        self.das_mode = das_mode
        self.max_events_per_pair = int(max_events_per_pair)
        self.pair_index = pair_index
        self.static_prior = static_prior
        self.use_static_prior = (das_mode == "static_prior")
        self.shrinkage_weight = float(shrinkage_weight)
        self.max_attn_bias = max_attn_bias
        self.use_bidirectional_neighbor_bias = bool(use_bidirectional_neighbor_bias)
        self.use_cold_pair_signals = bool(use_cold_pair_signals)

        if self.use_static_prior and self.static_prior is None:
            raise ValueError("das_mode='static_prior' requires a non-None static_prior instance.")

        self.causal_memory = MultiChannelCausalMemory(
            num_types=num_interaction_types,
            das_mode=das_mode,
            hierarchical_shrinkage=hierarchical_shrinkage,
            type_names=interaction_type_names,
        )

        # Compact directional role compatibility scorer for cold-pair steering (u->v, v->u).
        if self.use_cold_pair_signals:
            self.role_scorer = nn.Sequential(
                nn.Linear(16, 16),
                nn.GELU(),
                nn.Linear(16, 2),
            )
        else:
            self.role_scorer = None

        # Replace vanilla DyGFormer transformers with steered blocks of the exact same width.
        attn_dim = 4 * channel_embedding_dim
        self.transformers = nn.ModuleList([
            SteeredTransformerEncoder(
                attention_dim=attn_dim,
                num_heads=num_heads,
                dropout=dropout,
                use_static_prior=self.use_static_prior,
                use_bidirectional_neighbor_bias=self.use_bidirectional_neighbor_bias,
                use_cold_pair_signals=self.use_cold_pair_signals,
                max_attn_bias=self.max_attn_bias,
            )
            for _ in range(num_layers)
        ])

    def set_pair_index(self, pair_index: CausalDirectedPairIndex) -> None:
        """Swap causal pair history index (train-only for training, full stream for val/test)."""
        self.pair_index = pair_index

    def set_static_prior(self, static_prior: StaticSocialPrior | None) -> None:
        """Swap static social prior (e.g., for robustness subsampling or pre-window tests)."""
        self.static_prior = static_prior

    def regularization_loss(self) -> torch.Tensor:
        """Return weighted hierarchical shrinkage penalty to add to training loss."""
        if self.shrinkage_weight <= 0.0:
            return torch.zeros((), dtype=torch.float32, device=self.causal_memory.device)
        return self.shrinkage_weight * self.causal_memory.shrinkage_penalty()

    def _pool_1d_to_patches(
        self,
        values: torch.Tensor,
        valid_slot: torch.Tensor,
    ) -> torch.Tensor:
        """Average valid slot values per patch (identity when patch_size == 1)."""
        if self.patch_size == 1:
            return values
        bsz, seq_len = values.shape
        num_patches = seq_len // self.patch_size
        v_patches = values.view(bsz, num_patches, self.patch_size)
        cnt_patches = valid_slot.view(bsz, num_patches, self.patch_size).sum(dim=-1)
        return v_patches.sum(dim=-1) / torch.clamp(cnt_patches, min=1.0)

    def _pool_2d_to_patches(
        self,
        mat: torch.Tensor,
        valid_s: torch.Tensor,
        valid_d: torch.Tensor,
    ) -> torch.Tensor:
        """Pool token-pair matrix (B, L_s, L_d) into patch-pair matrix (B, P_s, P_d)."""
        if self.patch_size == 1:
            return mat
        bsz, l_s, l_d = mat.shape
        p_s = l_s // self.patch_size
        p_d = l_d // self.patch_size
        summed = mat.view(bsz, p_s, self.patch_size, p_d, self.patch_size).sum(dim=(2, 4))
        cnt_s = valid_s.view(bsz, p_s, self.patch_size).sum(dim=-1)
        cnt_d = valid_d.view(bsz, p_d, self.patch_size).sum(dim=-1)
        denom = torch.clamp(cnt_s[:, :, None] * cnt_d[:, None, :], min=1.0)
        return summed / denom

    def _compute_neighbor_memory_directional(
        self,
        anchor_node_ids: np.ndarray,
        padded_neighbor_ids: np.ndarray,
        query_times: np.ndarray,
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor, torch.Tensor | None, torch.Tensor, np.ndarray]:
        """Compute outgoing (anchor->nbr) and optional incoming (nbr->anchor) neighbor memory.

        Returns:
            bp_out:        (B, num_patches) outgoing patch bias
            bp_in:         (B, num_patches) incoming patch bias (or None if unidirectional)
            m_out_raw:     (B, L_raw) slot-level outgoing memory
            m_in_raw:      (B, L_raw) slot-level incoming memory (or None)
            slot_valid_t:  (B, L_raw) float32 mask of non-self, non-padding slots
            hist_neighbors:(B, L_raw) int64 neighbor IDs with col 0 zeroed out
        """
        bsz, seq_len = padded_neighbor_ids.shape
        dev = self.causal_memory.device

        # Mask out col 0 (anchor self-token) and padding (0).
        hist_neighbors = padded_neighbor_ids.copy()
        hist_neighbors[:, 0] = 0
        valid_slot = hist_neighbors > 0  # (B, L_raw)
        slot_valid_t = torch.from_numpy(valid_slot).to(dev, dtype=torch.float32)

        anchors_flat = np.broadcast_to(anchor_node_ids[:, None], (bsz, seq_len)).ravel()
        nbrs_flat = hist_neighbors.ravel()
        times_flat = np.broadcast_to(query_times[:, None], (bsz, seq_len)).ravel()

        # Outgoing: anchor -> neighbor
        dt_out, ty_out, mk_out = self.pair_index.query_pairs(
            anchors_flat, nbrs_flat, times_flat, max_events_per_pair=self.max_events_per_pair
        )
        m_out_raw = self.causal_memory(
            torch.from_numpy(dt_out).to(dev),
            torch.from_numpy(ty_out).to(dev),
            torch.from_numpy(mk_out).to(dev),
        ).view(bsz, seq_len) * slot_valid_t
        bp_out = self._pool_1d_to_patches(m_out_raw, slot_valid_t)

        # Incoming: neighbor -> anchor
        m_in_raw: torch.Tensor | None = None
        bp_in: torch.Tensor | None = None
        if self.use_bidirectional_neighbor_bias:
            dt_in, ty_in, mk_in = self.pair_index.query_pairs(
                nbrs_flat, anchors_flat, times_flat, max_events_per_pair=self.max_events_per_pair
            )
            m_in_raw = self.causal_memory(
                torch.from_numpy(dt_in).to(dev),
                torch.from_numpy(ty_in).to(dev),
                torch.from_numpy(mk_in).to(dev),
            ).view(bsz, seq_len) * slot_valid_t
            bp_in = self._pool_1d_to_patches(m_in_raw, slot_valid_t)

        return bp_out, bp_in, m_out_raw, m_in_raw, slot_valid_t, hist_neighbors

    def _build_steering_biases(
        self,
        src_node_ids: np.ndarray,
        dst_node_ids: np.ndarray,
        node_interact_times: np.ndarray,
        src_padded_neighbor_ids: np.ndarray,
        dst_padded_neighbor_ids: np.ndarray,
        src_num_patches: int,
        dst_num_patches: int,
    ) -> dict[str, torch.Tensor | None]:
        """Build all strictly causal steering bias tensors from events with t_k < query_time."""
        bsz = len(src_node_ids)
        total_len = src_num_patches + dst_num_patches
        dev = self.causal_memory.device

        # 1. Bidirectional patch-level neighbor memory bias (outgoing & incoming).
        src_bp_out, src_bp_in, src_m_out, src_m_in, src_valid_t, src_hist_nbr = (
            self._compute_neighbor_memory_directional(
                src_node_ids, src_padded_neighbor_ids, node_interact_times
            )
        )
        dst_bp_out, dst_bp_in, dst_m_out, dst_m_in, dst_valid_t, dst_hist_nbr = (
            self._compute_neighbor_memory_directional(
                dst_node_ids, dst_padded_neighbor_ids, node_interact_times
            )
        )

        b_self = torch.cat([src_bp_out, dst_bp_out], dim=1).view(bsz, 1, 1, total_len)
        b_self_rev: torch.Tensor | None = None
        if self.use_bidirectional_neighbor_bias and src_bp_in is not None and dst_bp_in is not None:
            b_self_rev = torch.cat([src_bp_in, dst_bp_in], dim=1).view(bsz, 1, 1, total_len)

        # 2. Asymmetric directed cross-endpoint pair memory: M_{u->v}(t^-) and M_{v->u}(t^-).
        dt_uv, ty_uv, mk_uv = self.pair_index.query_pairs(
            src_node_ids, dst_node_ids, node_interact_times, max_events_per_pair=self.max_events_per_pair
        )
        dt_vu, ty_vu, mk_vu = self.pair_index.query_pairs(
            dst_node_ids, src_node_ids, node_interact_times, max_events_per_pair=self.max_events_per_pair
        )
        m_uv = self.causal_memory(
            torch.from_numpy(dt_uv).to(dev),
            torch.from_numpy(ty_uv).to(dev),
            torch.from_numpy(mk_uv).to(dev),
        )  # (B,)
        m_vu = self.causal_memory(
            torch.from_numpy(dt_vu).to(dev),
            torch.from_numpy(ty_vu).to(dev),
            torch.from_numpy(mk_vu).to(dev),
        )  # (B,)

        b_cross = torch.zeros((bsz, 1, total_len, total_len), dtype=torch.float32, device=dev)
        b_cross[:, 0, :src_num_patches, src_num_patches:] = m_uv.view(bsz, 1, 1)

        b_cross_rev = torch.zeros((bsz, 1, total_len, total_len), dtype=torch.float32, device=dev)
        b_cross_rev[:, 0, src_num_patches:, :src_num_patches] = m_vu.view(bsz, 1, 1)

        # 3. Strictly causal cold-pair signals: directed 1-hop neighbor co-occurrence + node roles.
        b_dir_cooc_chain: torch.Tensor | None = None
        b_dir_cooc_shared: torch.Tensor | None = None
        b_role: torch.Tensor | None = None
        if self.use_cold_pair_signals:
            src_ids_t = torch.from_numpy(src_hist_nbr).to(dev)
            dst_ids_t = torch.from_numpy(dst_hist_nbr).to(dev)
            shared_mask = (src_ids_t[:, :, None] == dst_ids_t[:, None, :]) & (src_ids_t[:, :, None] > 0)
            shared_f = shared_mask.to(dtype=torch.float32)

            src_in_eff = src_m_in if src_m_in is not None else torch.zeros_like(src_m_out)
            dst_in_eff = dst_m_in if dst_m_in is not None else torch.zeros_like(dst_m_out)

            # Directed 2-hop chains: u -> j -> v (src->dst) and v -> j -> u (dst->src).
            chain_uv_raw = shared_f * torch.log1p(src_m_out[:, :, None] * dst_in_eff[:, None, :])
            chain_vu_raw = shared_f.transpose(1, 2) * torch.log1p(
                dst_m_out[:, :, None] * src_in_eff[:, None, :]
            )
            chain_uv = self._pool_2d_to_patches(chain_uv_raw, src_valid_t, dst_valid_t)
            chain_vu = self._pool_2d_to_patches(chain_vu_raw, dst_valid_t, src_valid_t)

            b_dir_cooc_chain = torch.zeros((bsz, 1, total_len, total_len), dtype=torch.float32, device=dev)
            b_dir_cooc_chain[:, 0, :src_num_patches, src_num_patches:] = chain_uv
            b_dir_cooc_chain[:, 0, src_num_patches:, :src_num_patches] = chain_vu

            # Shared-neighbor co-activity: u -> j <- v or u <- j -> v.
            coact_uv_raw = shared_f * torch.log1p(
                src_m_out[:, :, None] * dst_m_out[:, None, :]
                + src_in_eff[:, :, None] * dst_in_eff[:, None, :]
            )
            coact_uv = self._pool_2d_to_patches(coact_uv_raw, src_valid_t, dst_valid_t)

            b_dir_cooc_shared = torch.zeros((bsz, 1, total_len, total_len), dtype=torch.float32, device=dev)
            b_dir_cooc_shared[:, 0, :src_num_patches, src_num_patches:] = coact_uv
            b_dir_cooc_shared[:, 0, src_num_patches:, :src_num_patches] = coact_uv.transpose(1, 2)

            # Causal directional node-role compatibility between src and dst.
            if self.role_scorer is not None:
                role_u = torch.from_numpy(
                    self.pair_index.query_node_roles(src_node_ids, node_interact_times)
                ).to(dev)
                role_v = torch.from_numpy(
                    self.pair_index.query_node_roles(dst_node_ids, node_interact_times)
                ).to(dev)
                role_feat = torch.cat(
                    [role_u, role_v, role_u - role_v, role_u * role_v], dim=-1
                )  # (B, 16)
                role_scores = torch.tanh(self.role_scorer(role_feat))  # (B, 2) in (-1, 1)
                b_role = torch.zeros((bsz, 1, total_len, total_len), dtype=torch.float32, device=dev)
                b_role[:, 0, :src_num_patches, src_num_patches:] = role_scores[:, 0].view(bsz, 1, 1)
                b_role[:, 0, src_num_patches:, :src_num_patches] = role_scores[:, 1].view(bsz, 1, 1)

        # 4. Optional asymmetric static social follower tie prior s_{u->v} / s_{v->u} (Ablation A4).
        b_static: torch.Tensor | None = None
        b_static_rev: torch.Tensor | None = None
        if self.use_static_prior and self.static_prior is not None:
            s_uv = torch.from_numpy(self.static_prior.lookup(src_node_ids, dst_node_ids)).to(dev)
            s_vu = torch.from_numpy(self.static_prior.lookup(dst_node_ids, src_node_ids)).to(dev)
            b_static = torch.zeros((bsz, 1, total_len, total_len), dtype=torch.float32, device=dev)
            b_static[:, 0, :src_num_patches, src_num_patches:] = s_uv.view(bsz, 1, 1)
            b_static_rev = torch.zeros((bsz, 1, total_len, total_len), dtype=torch.float32, device=dev)
            b_static_rev[:, 0, src_num_patches:, :src_num_patches] = s_vu.view(bsz, 1, 1)

        return {
            "b_self": b_self,
            "b_self_rev": b_self_rev,
            "b_cross": b_cross,
            "b_cross_rev": b_cross_rev,
            "b_role": b_role,
            "b_dir_cooc_chain": b_dir_cooc_chain,
            "b_dir_cooc_shared": b_dir_cooc_shared,
            "b_static": b_static,
            "b_static_rev": b_static_rev,
        }

    def _prepare_patches_and_biases(
        self,
        src_node_ids: np.ndarray,
        dst_node_ids: np.ndarray,
        node_interact_times: np.ndarray,
    ) -> tuple[torch.Tensor, int, int, dict[str, torch.Tensor | None]]:
        """Shared feature extraction, patching, and steering-bias construction."""
        src_nodes_neighbor_ids_list, src_nodes_edge_ids_list, src_nodes_neighbor_times_list = (
            self.neighbor_sampler.get_all_first_hop_neighbors(
                node_ids=src_node_ids, node_interact_times=node_interact_times
            )
        )
        dst_nodes_neighbor_ids_list, dst_nodes_edge_ids_list, dst_nodes_neighbor_times_list = (
            self.neighbor_sampler.get_all_first_hop_neighbors(
                node_ids=dst_node_ids, node_interact_times=node_interact_times
            )
        )

        src_padded_ids, src_padded_edges, src_padded_times = self.pad_sequences(
            node_ids=src_node_ids,
            node_interact_times=node_interact_times,
            nodes_neighbor_ids_list=src_nodes_neighbor_ids_list,
            nodes_edge_ids_list=src_nodes_edge_ids_list,
            nodes_neighbor_times_list=src_nodes_neighbor_times_list,
            patch_size=self.patch_size,
            max_input_sequence_length=self.max_input_sequence_length,
        )
        dst_padded_ids, dst_padded_edges, dst_padded_times = self.pad_sequences(
            node_ids=dst_node_ids,
            node_interact_times=node_interact_times,
            nodes_neighbor_ids_list=dst_nodes_neighbor_ids_list,
            nodes_edge_ids_list=dst_nodes_edge_ids_list,
            nodes_neighbor_times_list=dst_nodes_neighbor_times_list,
            patch_size=self.patch_size,
            max_input_sequence_length=self.max_input_sequence_length,
        )

        src_cooc, dst_cooc = self.neighbor_co_occurrence_encoder(
            src_padded_nodes_neighbor_ids=src_padded_ids,
            dst_padded_nodes_neighbor_ids=dst_padded_ids,
        )

        src_nf, src_ef, src_tf = self.get_features(
            node_interact_times=node_interact_times,
            padded_nodes_neighbor_ids=src_padded_ids,
            padded_nodes_edge_ids=src_padded_edges,
            padded_nodes_neighbor_times=src_padded_times,
            time_encoder=self.time_encoder,
        )
        dst_nf, dst_ef, dst_tf = self.get_features(
            node_interact_times=node_interact_times,
            padded_nodes_neighbor_ids=dst_padded_ids,
            padded_nodes_edge_ids=dst_padded_edges,
            padded_nodes_neighbor_times=dst_padded_times,
            time_encoder=self.time_encoder,
        )

        src_p_nf, src_p_ef, src_p_tf, src_p_cooc = self.get_patches(
            padded_nodes_neighbor_node_raw_features=src_nf,
            padded_nodes_edge_raw_features=src_ef,
            padded_nodes_neighbor_time_features=src_tf,
            padded_nodes_neighbor_co_occurrence_features=src_cooc,
            patch_size=self.patch_size,
        )
        dst_p_nf, dst_p_ef, dst_p_tf, dst_p_cooc = self.get_patches(
            padded_nodes_neighbor_node_raw_features=dst_nf,
            padded_nodes_edge_raw_features=dst_ef,
            padded_nodes_neighbor_time_features=dst_tf,
            padded_nodes_neighbor_co_occurrence_features=dst_cooc,
            patch_size=self.patch_size,
        )

        src_p_nf = self.projection_layer["node"](src_p_nf)
        src_p_ef = self.projection_layer["edge"](src_p_ef)
        src_p_tf = self.projection_layer["time"](src_p_tf)
        src_p_cooc = self.projection_layer["neighbor_co_occurrence"](src_p_cooc)

        dst_p_nf = self.projection_layer["node"](dst_p_nf)
        dst_p_ef = self.projection_layer["edge"](dst_p_ef)
        dst_p_tf = self.projection_layer["time"](dst_p_tf)
        dst_p_cooc = self.projection_layer["neighbor_co_occurrence"](dst_p_cooc)

        src_num_patches = src_p_nf.shape[1]
        dst_num_patches = dst_p_nf.shape[1]

        patches_nf = torch.cat([src_p_nf, dst_p_nf], dim=1)
        patches_ef = torch.cat([src_p_ef, dst_p_ef], dim=1)
        patches_tf = torch.cat([src_p_tf, dst_p_tf], dim=1)
        patches_cooc = torch.cat([src_p_cooc, dst_p_cooc], dim=1)

        patches_data = torch.cat([patches_nf, patches_ef, patches_tf, patches_cooc], dim=2)

        biases = self._build_steering_biases(
            src_node_ids=src_node_ids,
            dst_node_ids=dst_node_ids,
            node_interact_times=node_interact_times,
            src_padded_neighbor_ids=src_padded_ids,
            dst_padded_neighbor_ids=dst_padded_ids,
            src_num_patches=src_num_patches,
            dst_num_patches=dst_num_patches,
        )
        return patches_data, src_num_patches, dst_num_patches, biases

    def compute_src_dst_node_temporal_embeddings(
        self,
        src_node_ids: np.ndarray,
        dst_node_ids: np.ndarray,
        node_interact_times: np.ndarray,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute steered temporal embeddings for (src, dst) at node_interact_times."""
        patches_data, src_num_patches, _, biases = self._prepare_patches_and_biases(
            src_node_ids=src_node_ids,
            dst_node_ids=dst_node_ids,
            node_interact_times=node_interact_times,
        )

        for transformer in self.transformers:
            patches_data = transformer(
                patches_data,
                b_self=biases["b_self"],
                b_cross=biases["b_cross"],
                b_static=biases["b_static"],
                b_self_rev=biases["b_self_rev"],
                b_cross_rev=biases["b_cross_rev"],
                b_static_rev=biases["b_static_rev"],
                b_role=biases["b_role"],
                b_dir_cooc_chain=biases["b_dir_cooc_chain"],
                b_dir_cooc_shared=biases["b_dir_cooc_shared"],
                return_attn=False,
            )

        src_patches_data = patches_data[:, :src_num_patches, :]
        dst_patches_data = patches_data[:, src_num_patches:, :]

        src_emb = self.output_layer(torch.mean(src_patches_data, dim=1))
        dst_emb = self.output_layer(torch.mean(dst_patches_data, dim=1))
        return src_emb, dst_emb

    @torch.no_grad()
    def extract_attention_diagnostics(
        self,
        src_node_ids: np.ndarray,
        dst_node_ids: np.ndarray,
        node_interact_times: np.ndarray,
    ) -> dict[str, Any]:
        """Extract attention entropy, cross-attention mass, and steering bias coverage."""
        was_training = self.training
        self.eval()
        try:
            patches_data, src_num_patches, dst_num_patches, biases = self._prepare_patches_and_biases(
                src_node_ids=src_node_ids,
                dst_node_ids=dst_node_ids,
                node_interact_times=node_interact_times,
            )

            layer_stats = []
            for idx, transformer in enumerate(self.transformers):
                patches_data, attn_probs = transformer(
                    patches_data,
                    b_self=biases["b_self"],
                    b_cross=biases["b_cross"],
                    b_static=biases["b_static"],
                    b_self_rev=biases["b_self_rev"],
                    b_cross_rev=biases["b_cross_rev"],
                    b_static_rev=biases["b_static_rev"],
                    b_role=biases["b_role"],
                    b_dir_cooc_chain=biases["b_dir_cooc_chain"],
                    b_dir_cooc_shared=biases["b_dir_cooc_shared"],
                    return_attn=True,
                )
                # attn_probs: (B, H, L, L)
                p = torch.clamp(attn_probs, min=1e-12)
                entropy = -(p * torch.log(p)).sum(dim=-1)  # (B, H, L)
                s2d_mass = attn_probs[:, :, :src_num_patches, src_num_patches:].sum(dim=-1)  # (B, H, S)
                d2s_mass = attn_probs[:, :, src_num_patches:, :src_num_patches].sum(dim=-1)  # (B, H, D)
                layer_stats.append({
                    "layer": idx,
                    "mean_entropy_per_head": [float(v) for v in entropy.mean(dim=(0, 2)).cpu().tolist()],
                    "src_to_dst_mass_per_head": [float(v) for v in s2d_mass.mean(dim=(0, 2)).cpu().tolist()],
                    "dst_to_src_mass_per_head": [float(v) for v in d2s_mass.mean(dim=(0, 2)).cpu().tolist()],
                })

            bias_stats: dict[str, dict[str, float]] = {}
            for name, tensor in biases.items():
                if tensor is None:
                    continue
                abs_t = tensor.abs()
                bias_stats[name] = {
                    "mean_abs": float(abs_t.mean().cpu().item()),
                    "max_abs": float(abs_t.max().cpu().item()),
                    "frac_nonzero": float((abs_t > 1e-8).float().mean().cpu().item()),
                }

            return {
                "num_queries": int(len(src_node_ids)),
                "src_num_patches": int(src_num_patches),
                "dst_num_patches": int(dst_num_patches),
                "layers": layer_stats,
                "bias_stats": bias_stats,
            }
        finally:
            if was_training:
                self.train()

    @torch.no_grad()
    def export_interpretable_params(self) -> dict[str, Any]:
        """Export learned decay rates, half-lives, type weights, and directional steering scalars."""
        out = self.causal_memory.export_params()
        out["max_attn_bias"] = self.max_attn_bias
        out["shrinkage_weight"] = self.shrinkage_weight
        out["use_bidirectional_neighbor_bias"] = self.use_bidirectional_neighbor_bias
        out["use_cold_pair_signals"] = self.use_cold_pair_signals
        if self.static_prior is not None:
            out["static_prior_source"] = self.static_prior.source_desc
            out["static_prior_num_edges"] = self.static_prior.num_edges

        layers = []
        for idx, block in enumerate(self.transformers):
            item: dict[str, Any] = {
                "layer": idx,
                "gamma_self": [float(v) for v in block.gamma_self.detach().cpu().tolist()],
                "gamma_cross": [float(v) for v in block.gamma_cross.detach().cpu().tolist()],
                "gamma_cross_rev": [float(v) for v in block.gamma_cross_rev.detach().cpu().tolist()],
            }
            if block.gamma_self_rev is not None:
                item["gamma_self_rev"] = [float(v) for v in block.gamma_self_rev.detach().cpu().tolist()]
            if block.gamma_role is not None:
                item["gamma_role"] = [float(v) for v in block.gamma_role.detach().cpu().tolist()]
            if block.gamma_dir_cooc_chain is not None:
                item["gamma_dir_cooc_chain"] = [
                    float(v) for v in block.gamma_dir_cooc_chain.detach().cpu().tolist()
                ]
            if block.gamma_dir_cooc_shared is not None:
                item["gamma_dir_cooc_shared"] = [
                    float(v) for v in block.gamma_dir_cooc_shared.detach().cpu().tolist()
                ]
            if block.beta_static is not None:
                item["beta_static"] = [float(v) for v in block.beta_static.detach().cpu().tolist()]
            if block.beta_static_rev is not None:
                item["beta_static_rev"] = [float(v) for v in block.beta_static_rev.detach().cpu().tolist()]
            layers.append(item)
        out["steering_layers"] = layers
        return out
