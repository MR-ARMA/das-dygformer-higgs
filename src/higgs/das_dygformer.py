"""DAS-DyGFormer: Dynamic Attention Steering in Continuous-Time Graph Transformers.

Extends DyGLib's DyGFormer without modifying upstream source files.
Injects two strictly causal, log-bounded, zero-initialized steering biases into
each Transformer layer/head's self-attention logits before Softmax:
  1. Patch-level neighbor memory bias B_self_{q, p}(t^-) = b_p(t^-)  [Appendix A Eq. 4]
     with learnable per-layer, per-head scalar gamma_self^{(l,h)} (init = 0).
  2. Query-aware cross-endpoint pair memory bias B_cross(t^-) using directed
     M_tilde_{u->v}(t^-) on src->dst cross-attention blocks and M_tilde_{v->u}(t^-)
     on dst->src cross-attention blocks, with learnable gamma_cross^{(l,h)} (init = 0).
  3. (Ablation A4: das_mode='static_prior') Static follower tie indicator s_{u->v} / s_{v->u}
     on cross-attention blocks with learnable beta^{(l,h)} (init = 0).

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
    ) -> torch.Tensor:
        """
        Args:
            x: (B, L, D)
            attn_bias: optional (B, H, L, L) or broadcastable additive bias on QK^T / sqrt(d_k)
        Returns:
            (B, L, D)
        """
        bsz, seq_len, dim = x.shape
        q = self.q_proj(x).view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)

        logits = torch.matmul(q, k.transpose(-2, -1)) * self.scale  # (B, H, L, L)
        if attn_bias is not None:
            logits = logits + attn_bias

        attn_weights = F.softmax(logits, dim=-1)
        attn_weights = self.attn_dropout(attn_weights)
        context = torch.matmul(attn_weights, v)  # (B, H, L, head_dim)
        context = context.transpose(1, 2).contiguous().view(bsz, seq_len, dim)
        return self.out_proj(context)


class SteeredTransformerEncoder(nn.Module):
    """Pre-Norm Transformer block with zero-initialized DAS attention steering."""

    def __init__(
        self,
        attention_dim: int,
        num_heads: int,
        dropout: float = 0.1,
        use_static_prior: bool = False,
    ) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.use_static_prior = bool(use_static_prior)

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

        # Learnable per-head steering scalars initialized to exact 0.0 (Eq. 4).
        self.gamma_self = nn.Parameter(torch.zeros(num_heads, dtype=torch.float32))
        self.gamma_cross = nn.Parameter(torch.zeros(num_heads, dtype=torch.float32))
        if self.use_static_prior:
            self.beta_static = nn.Parameter(torch.zeros(num_heads, dtype=torch.float32))
        else:
            self.register_parameter("beta_static", None)

    def forward(
        self,
        inputs: torch.Tensor,
        b_self: torch.Tensor | None = None,
        b_cross: torch.Tensor | None = None,
        b_static: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        Args:
            inputs:   (B, L, D)
            b_self:   (B, 1, 1, L) patch-level neighbor memory bias
            b_cross:  (B, 1, L, L) directed cross-endpoint pair memory bias
            b_static: (B, 1, L, L) optional static social tie cross-block bias
        """
        attn_bias: torch.Tensor | None = None
        if b_self is not None:
            g_self = self.gamma_self.view(1, self.num_heads, 1, 1)
            attn_bias = g_self * b_self
        if b_cross is not None:
            g_cross = self.gamma_cross.view(1, self.num_heads, 1, 1)
            term = g_cross * b_cross
            attn_bias = term if attn_bias is None else (attn_bias + term)
        if self.use_static_prior and b_static is not None and self.beta_static is not None:
            b_coef = self.beta_static.view(1, self.num_heads, 1, 1)
            term = b_coef * b_static
            attn_bias = term if attn_bias is None else (attn_bias + term)

        h = self.norm1(inputs)
        h = self.multi_head_attention(h, attn_bias=attn_bias)
        x = inputs + self.dropout1(h)
        x = x + self.ffn(self.norm2(x))
        return x


class DASDyGFormer(DyGFormer):
    """DyGFormer equipped with strictly causal Dynamic Attention Steering (DAS)."""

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

        if self.use_static_prior and self.static_prior is None:
            raise ValueError("das_mode='static_prior' requires a non-None static_prior instance.")

        self.causal_memory = MultiChannelCausalMemory(
            num_types=3,
            das_mode=das_mode,
        )

        # Replace vanilla DyGFormer transformers with steered blocks of the exact same width.
        attn_dim = 4 * channel_embedding_dim
        self.transformers = nn.ModuleList([
            SteeredTransformerEncoder(
                attention_dim=attn_dim,
                num_heads=num_heads,
                dropout=dropout,
                use_static_prior=self.use_static_prior,
            )
            for _ in range(num_layers)
        ])

    def set_pair_index(self, pair_index: CausalDirectedPairIndex) -> None:
        """Swap causal pair history index (train-only for training, full stream for val/test)."""
        self.pair_index = pair_index

    def _compute_patch_neighbor_bias(
        self,
        anchor_node_ids: np.ndarray,
        padded_neighbor_ids: np.ndarray,
        query_times: np.ndarray,
    ) -> torch.Tensor:
        """Compute b_p(t^-) = (1 / |N_p|) sum_{j in N_p} M_tilde_{u, j}(t^-) per patch.

        Args:
            anchor_node_ids:     (B,) int64
            padded_neighbor_ids: (B, L_raw) int64; col 0 is anchor self-token, 0 is padding
            query_times:         (B,) float64
        Returns:
            patch_bias: (B, num_patches) float32 on self.device
        """
        bsz, seq_len = padded_neighbor_ids.shape
        num_patches = seq_len // self.patch_size
        dev = self.causal_memory.theta.device

        # Mask out col 0 (anchor self-token) and padding (0).
        hist_neighbors = padded_neighbor_ids.copy()
        hist_neighbors[:, 0] = 0
        valid_slot = hist_neighbors > 0  # (B, L_raw)

        anchors_2d = np.broadcast_to(anchor_node_ids[:, None], (bsz, seq_len))
        times_2d = np.broadcast_to(query_times[:, None], (bsz, seq_len))

        dt_np, types_np, mask_np = self.pair_index.query_pairs(
            anchors_2d.ravel(),
            hist_neighbors.ravel(),
            times_2d.ravel(),
            max_events_per_pair=self.max_events_per_pair,
        )
        dt_t = torch.from_numpy(dt_np).to(dev)
        types_t = torch.from_numpy(types_np).to(dev)
        mask_t = torch.from_numpy(mask_np).to(dev)

        m_tilde = self.causal_memory(dt_t, types_t, mask_t).view(bsz, seq_len)
        slot_valid_t = torch.from_numpy(valid_slot).to(dev, dtype=m_tilde.dtype)
        m_tilde = m_tilde * slot_valid_t

        if self.patch_size == 1:
            return m_tilde

        m_patches = m_tilde.view(bsz, num_patches, self.patch_size)
        cnt_patches = slot_valid_t.view(bsz, num_patches, self.patch_size).sum(dim=-1)
        return m_patches.sum(dim=-1) / torch.clamp(cnt_patches, min=1.0)

    def _build_steering_biases(
        self,
        src_node_ids: np.ndarray,
        dst_node_ids: np.ndarray,
        node_interact_times: np.ndarray,
        src_padded_neighbor_ids: np.ndarray,
        dst_padded_neighbor_ids: np.ndarray,
        src_num_patches: int,
        dst_num_patches: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """Build (b_self, b_cross, b_static) strictly from events with t_k < query_time."""
        bsz = len(src_node_ids)
        total_len = src_num_patches + dst_num_patches
        dev = self.causal_memory.theta.device

        # 1. Patch-level neighbor memory bias b_p(t^-) (Eq. 4)
        src_bp = self._compute_patch_neighbor_bias(
            src_node_ids, src_padded_neighbor_ids, node_interact_times
        )
        dst_bp = self._compute_patch_neighbor_bias(
            dst_node_ids, dst_padded_neighbor_ids, node_interact_times
        )
        b_p = torch.cat([src_bp, dst_bp], dim=1)  # (B, L)
        b_self = b_p.view(bsz, 1, 1, total_len)

        # 2. Directed cross-endpoint pair memory M_tilde_{u->v}(t^-) and M_tilde_{v->u}(t^-)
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
        # src queries attending to dst keys receive M_tilde_{u->v}(t^-)
        b_cross[:, 0, :src_num_patches, src_num_patches:] = m_uv.view(bsz, 1, 1)
        # dst queries attending to src keys receive M_tilde_{v->u}(t^-)
        b_cross[:, 0, src_num_patches:, :src_num_patches] = m_vu.view(bsz, 1, 1)

        # 3. Optional static social follower tie prior s_{u->v} / s_{v->u} (Ablation A4)
        b_static: torch.Tensor | None = None
        if self.use_static_prior and self.static_prior is not None:
            s_uv = torch.from_numpy(self.static_prior.lookup(src_node_ids, dst_node_ids)).to(dev)
            s_vu = torch.from_numpy(self.static_prior.lookup(dst_node_ids, src_node_ids)).to(dev)
            b_static = torch.zeros((bsz, 1, total_len, total_len), dtype=torch.float32, device=dev)
            b_static[:, 0, :src_num_patches, src_num_patches:] = s_uv.view(bsz, 1, 1)
            b_static[:, 0, src_num_patches:, :src_num_patches] = s_vu.view(bsz, 1, 1)

        return b_self, b_cross, b_static

    def compute_src_dst_node_temporal_embeddings(
        self,
        src_node_ids: np.ndarray,
        dst_node_ids: np.ndarray,
        node_interact_times: np.ndarray,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute steered temporal embeddings for (src, dst) at node_interact_times."""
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

        b_self, b_cross, b_static = self._build_steering_biases(
            src_node_ids=src_node_ids,
            dst_node_ids=dst_node_ids,
            node_interact_times=node_interact_times,
            src_padded_neighbor_ids=src_padded_ids,
            dst_padded_neighbor_ids=dst_padded_ids,
            src_num_patches=src_num_patches,
            dst_num_patches=dst_num_patches,
        )

        for transformer in self.transformers:
            patches_data = transformer(
                patches_data,
                b_self=b_self,
                b_cross=b_cross,
                b_static=b_static,
            )

        src_patches_data = patches_data[:, :src_num_patches, :]
        dst_patches_data = patches_data[:, src_num_patches:, :]

        src_emb = self.output_layer(torch.mean(src_patches_data, dim=1))
        dst_emb = self.output_layer(torch.mean(dst_patches_data, dim=1))
        return src_emb, dst_emb

    @torch.no_grad()
    def export_interpretable_params(self) -> dict[str, Any]:
        """Export learned decay rates, half-lives, type weights, and per-head steering gammas."""
        out = self.causal_memory.export_params()
        layers = []
        for idx, block in enumerate(self.transformers):
            item: dict[str, Any] = {
                "layer": idx,
                "gamma_self": [float(v) for v in block.gamma_self.detach().cpu().tolist()],
                "gamma_cross": [float(v) for v in block.gamma_cross.detach().cpu().tolist()],
            }
            if block.beta_static is not None:
                item["beta_static"] = [float(v) for v in block.beta_static.detach().cpu().tolist()]
            layers.append(item)
        out["steering_layers"] = layers
        return out
