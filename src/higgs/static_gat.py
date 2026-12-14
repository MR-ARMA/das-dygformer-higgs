"""Pure-PyTorch Static Graph Attention Network (GAT) non-temporal lower bound.

Objective 2 requires static GAT on identical Higgs splits as a non-temporal
baseline. Built strictly from train_data (collapsed static adjacency, ignoring
timestamps — zero val/test leakage) with no PyTorch Geometric dependency.

For scalability on 304k nodes with 4 GB VRAM, each forward pass uses sampled
static neighborhood aggregation (2-layer multi-head GAT over up to K static
neighbors per node) initialized from train-only structural node features
(log in/out degree + normalized RT/RE/MT incident counts). Unseen inductive
nodes naturally receive zero structural features and empty static neighborhoods,
reflecting the true limitation of static GAT on inductive temporal streams.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def build_static_train_graph(
    train_data: Any,
    edge_raw_features: np.ndarray,
    num_nodes_with_pad: int,
    max_neighbors: int = 20,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Collapse train_data into a static neighbor table + train-only structural features.

    Returns:
        node_static_features: (N+1, 8) float32 [log1p out_deg, log1p in_deg,
                               out RT/RE/MT fractions, in RT/RE/MT fractions]
        static_nbrs:          (N+1, max_neighbors) int32 padded with 0
        static_mask:          (N+1, max_neighbors) bool
    """
    src = np.asarray(train_data.src_node_ids, dtype=np.int64)
    dst = np.asarray(train_data.dst_node_ids, dtype=np.int64)
    eids = np.asarray(train_data.edge_ids, dtype=np.int64)
    etypes = np.argmax(edge_raw_features[eids, :3], axis=1)

    feats = np.zeros((num_nodes_with_pad, 8), dtype=np.float32)
    out_deg = np.bincount(src, minlength=num_nodes_with_pad).astype(np.float32)
    in_deg = np.bincount(dst, minlength=num_nodes_with_pad).astype(np.float32)
    feats[:, 0] = np.log1p(out_deg)
    feats[:, 1] = np.log1p(in_deg)

    for r in range(3):
        mask_r = (etypes == r)
        if np.any(mask_r):
            out_r = np.bincount(src[mask_r], minlength=num_nodes_with_pad).astype(np.float32)
            in_r = np.bincount(dst[mask_r], minlength=num_nodes_with_pad).astype(np.float32)
            feats[:, 2 + r] = out_r / np.maximum(out_deg, 1.0)
            feats[:, 5 + r] = in_r / np.maximum(in_deg, 1.0)
    feats[0] = 0.0

    # Build undirected unique static adjacency from train edges only.
    adj: list[list[int]] = [[] for _ in range(num_nodes_with_pad)]
    for u, v in zip(src.tolist(), dst.tolist()):
        adj[u].append(v)
        if u != v:
            adj[v].append(u)

    rng = np.random.RandomState(seed)
    static_nbrs = np.zeros((num_nodes_with_pad, max_neighbors), dtype=np.int32)
    static_mask = np.zeros((num_nodes_with_pad, max_neighbors), dtype=np.bool_)

    for node_id in range(1, num_nodes_with_pad):
        nbrs = adj[node_id]
        if not nbrs:
            continue
        uniq = np.unique(np.asarray(nbrs, dtype=np.int32))
        if len(uniq) > max_neighbors:
            chosen = rng.choice(uniq, size=max_neighbors, replace=False)
        else:
            chosen = uniq
        k = len(chosen)
        static_nbrs[node_id, :k] = chosen
        static_mask[node_id, :k] = True

    return feats, static_nbrs, static_mask


class StaticGATLayer(nn.Module):
    """Single multi-head GAT neighborhood aggregation layer (Veličković et al., 2018)."""

    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        num_heads: int = 4,
        dropout: float = 0.1,
        negative_slope: float = 0.2,
    ) -> None:
        super().__init__()
        if out_dim % num_heads != 0:
            raise ValueError(f"out_dim ({out_dim}) must be divisible by num_heads ({num_heads})")
        self.num_heads = num_heads
        self.head_dim = out_dim // num_heads
        self.W = nn.Linear(in_dim, out_dim, bias=False)
        self.a_src = nn.Parameter(torch.empty(num_heads, self.head_dim))
        self.a_dst = nn.Parameter(torch.empty(num_heads, self.head_dim))
        self.bias = nn.Parameter(torch.zeros(out_dim))
        self.leaky_relu = nn.LeakyReLU(negative_slope)
        self.dropout = nn.Dropout(dropout)
        nn.init.xavier_uniform_(self.a_src)
        nn.init.xavier_uniform_(self.a_dst)

    def forward(
        self,
        self_x: torch.Tensor,
        nbr_x: torch.Tensor,
        nbr_mask: torch.Tensor,
    ) -> torch.Tensor:
        """
        Args:
            self_x:   (B, in_dim)
            nbr_x:    (B, K, in_dim)
            nbr_mask: (B, K) bool
        Returns:
            (B, out_dim)
        """
        bsz, k, _ = nbr_x.shape
        h_self = self.W(self_x).view(bsz, 1, self.num_heads, self.head_dim)     # (B, 1, H, d)
        h_nbr = self.W(nbr_x).view(bsz, k, self.num_heads, self.head_dim)       # (B, K, H, d)

        # Include self-loop as position 0 so isolated/inductive nodes still produce finite output.
        h_all = torch.cat([h_self, h_nbr], dim=1)                               # (B, K+1, H, d)
        mask_all = torch.cat(
            [torch.ones((bsz, 1), dtype=torch.bool, device=nbr_mask.device), nbr_mask],
            dim=1,
        )  # (B, K+1)

        e_src = (h_self * self.a_src.view(1, 1, self.num_heads, self.head_dim)).sum(dim=-1)  # (B, 1, H)
        e_dst = (h_all * self.a_dst.view(1, 1, self.num_heads, self.head_dim)).sum(dim=-1)   # (B, K+1, H)
        e = self.leaky_relu(e_src + e_dst)                                                   # (B, K+1, H)
        e = e.masked_fill(~mask_all.unsqueeze(-1), -1e9)

        alpha = F.softmax(e, dim=1)
        alpha = self.dropout(alpha)
        out = (alpha.unsqueeze(-1) * h_all).sum(dim=1)  # (B, H, d)
        return out.reshape(bsz, -1) + self.bias


class StaticGATBackbone(nn.Module):
    """2-layer multi-head Static GAT with the same embedding interface as DyGLib models."""

    def __init__(
        self,
        node_static_features: np.ndarray,
        static_nbrs: np.ndarray,
        static_mask: np.ndarray,
        out_dim: int = 172,
        hidden_dim: int = 128,
        num_heads: int = 4,
        dropout: float = 0.1,
        device: str = "cpu",
    ) -> None:
        super().__init__()
        self.device_str = device
        self.register_buffer("node_feats", torch.from_numpy(node_static_features.astype(np.float32)))
        self.register_buffer("static_nbrs", torch.from_numpy(static_nbrs.astype(np.int64)))
        self.register_buffer("static_mask", torch.from_numpy(static_mask.astype(np.bool_)))

        in_dim = node_static_features.shape[1]
        self.input_proj = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ELU(),
        )
        self.gat1 = StaticGATLayer(hidden_dim, hidden_dim, num_heads=num_heads, dropout=dropout)
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.gat2 = StaticGATLayer(hidden_dim, out_dim, num_heads=num_heads, dropout=dropout)
        self.norm2 = nn.LayerNorm(out_dim)
        self.dropout = nn.Dropout(dropout)

    def set_neighbor_sampler(self, neighbor_sampler: Any) -> None:
        # Static GAT intentionally ignores temporal neighbor samplers (non-temporal baseline).
        return None

    def _encode_nodes(self, node_ids: np.ndarray) -> torch.Tensor:
        dev = self.node_feats.device
        ids = torch.from_numpy(np.asarray(node_ids, dtype=np.int64)).to(dev)  # (B,)

        # 1-hop neighbors of batch nodes: (B, K)
        nbr1 = self.static_nbrs[ids]
        mask1 = self.static_mask[ids]

        # Layer 1 on batch nodes
        x0_self = self.input_proj(self.node_feats[ids])
        x0_nbr1 = self.input_proj(self.node_feats[nbr1])
        h1_self = F.elu(self.norm1(self.gat1(x0_self, x0_nbr1, mask1) + x0_self))

        # Layer 1 on 1-hop neighbors using their 2-hop neighbors: (B, K, K)
        bsz, k = nbr1.shape
        nbr1_flat = nbr1.reshape(-1)
        nbr2 = self.static_nbrs[nbr1_flat]   # (B*K, K)
        mask2 = self.static_mask[nbr1_flat]  # (B*K, K)
        x0_n1_flat = x0_nbr1.reshape(bsz * k, -1)
        x0_n2_flat = self.input_proj(self.node_feats[nbr2])
        h1_nbr1 = F.elu(self.norm1(self.gat1(x0_n1_flat, x0_n2_flat, mask2) + x0_n1_flat))
        h1_nbr1 = h1_nbr1.view(bsz, k, -1)

        # Layer 2 aggregation on batch nodes
        h2 = self.norm2(self.gat2(self.dropout(h1_self), self.dropout(h1_nbr1), mask1))
        return h2

    def compute_src_dst_node_temporal_embeddings(
        self,
        src_node_ids: np.ndarray,
        dst_node_ids: np.ndarray,
        node_interact_times: np.ndarray | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return self._encode_nodes(src_node_ids), self._encode_nodes(dst_node_ids)
