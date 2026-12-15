"""Fair static-prior Late-Fusion wrappers for temporal GNN baselines (DyGFormer, GraphMixer, etc.).

Gives baseline models access to the exact same directed static follower indicators
(s_{u->v}, s_{v->u}) used by DAS-DyGFormer (Ablation A4), without modifying any
upstream files under `models/`.

Preserves the exact DyGLib two-stage `nn.Sequential(backbone, predictor)` interface:
  * `StaticPriorBackboneWrapper` appends [s_{u->v}] to src_emb and [s_{v->u}] to dst_emb.
  * `StaticPriorMergeLayer` strips the trailing static flags, runs a standard `MergeLayer`
    on the base embeddings, and adds zero-initialized static-prior fusion terms:
      - `logit_bias`: linear + mutual interaction bias (only +3 params, apples-to-apples
        parameter count with DAS A4's attention-level static scalars)
      - `mlp`:        gated residual MLP active *only* when a static tie exists
                      (zero extra capacity on non-follower pairs)
      - `both`:       linear bias + gated residual MLP (strongest fair baseline)

Because all static fusion weights initialize to exact 0.0, epoch-0 forward logits
match the vanilla baseline identically.
"""
from __future__ import annotations

from typing import Any

import numpy as np
import torch
import torch.nn as nn

from models.modules import MergeLayer
from higgs.das_memory import StaticSocialPrior


class StaticPriorBackboneWrapper(nn.Module):
    """Wraps any DyGLib temporal backbone and appends directed static tie flags (s_uv, s_vu)."""

    def __init__(
        self,
        backbone: nn.Module,
        static_prior: StaticSocialPrior,
    ) -> None:
        super().__init__()
        if static_prior is None:
            raise ValueError("StaticPriorBackboneWrapper requires a non-None static_prior.")
        self.backbone = backbone
        self.static_prior = static_prior

    def set_neighbor_sampler(self, neighbor_sampler: Any) -> None:
        if hasattr(self.backbone, "set_neighbor_sampler"):
            self.backbone.set_neighbor_sampler(neighbor_sampler)

    def set_static_prior(self, static_prior: StaticSocialPrior) -> None:
        if static_prior is None:
            raise ValueError("static_prior cannot be None.")
        self.static_prior = static_prior

    def compute_src_dst_node_temporal_embeddings(
        self,
        src_node_ids: np.ndarray,
        dst_node_ids: np.ndarray,
        node_interact_times: np.ndarray,
        **kwargs: Any,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        src_emb, dst_emb = self.backbone.compute_src_dst_node_temporal_embeddings(
            src_node_ids=src_node_ids,
            dst_node_ids=dst_node_ids,
            node_interact_times=node_interact_times,
            **kwargs,
        )
        s_uv = torch.from_numpy(
            self.static_prior.lookup(src_node_ids, dst_node_ids)
        ).to(device=src_emb.device, dtype=src_emb.dtype).unsqueeze(-1)
        s_vu = torch.from_numpy(
            self.static_prior.lookup(dst_node_ids, src_node_ids)
        ).to(device=dst_emb.device, dtype=dst_emb.dtype).unsqueeze(-1)

        src_aug = torch.cat([src_emb, s_uv], dim=-1)
        dst_aug = torch.cat([dst_emb, s_vu], dim=-1)
        return src_aug, dst_aug

    def __getattr__(self, name: str) -> Any:
        try:
            return super().__getattr__(name)
        except AttributeError:
            if "backbone" in self._modules:
                return getattr(self._modules["backbone"], name)
            raise


class StaticPriorMergeLayer(nn.Module):
    """Late-fusion edge predictor matching DyGLib's `MergeLayer` signature."""

    VALID_MODES = ("logit_bias", "mlp", "both")

    def __init__(
        self,
        input_dim1: int,
        input_dim2: int,
        hidden_dim: int,
        output_dim: int = 1,
        fusion_mode: str = "both",
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        if fusion_mode not in self.VALID_MODES:
            raise ValueError(f"Unknown fusion_mode={fusion_mode!r}; expected one of {self.VALID_MODES}")
        self.input_dim1 = int(input_dim1)
        self.input_dim2 = int(input_dim2)
        self.hidden_dim = int(hidden_dim)
        self.output_dim = int(output_dim)
        self.fusion_mode = fusion_mode

        self.base_merge = MergeLayer(
            input_dim1=self.input_dim1,
            input_dim2=self.input_dim2,
            hidden_dim=self.hidden_dim,
            output_dim=self.output_dim,
        )

        # Direct zero-initialized static logit biases (u->v, v->u, and mutual tie).
        if fusion_mode in ("logit_bias", "both"):
            self.beta_uv = nn.Parameter(torch.zeros(self.output_dim, dtype=torch.float32))
            self.beta_vu = nn.Parameter(torch.zeros(self.output_dim, dtype=torch.float32))
            self.beta_mutual = nn.Parameter(torch.zeros(self.output_dim, dtype=torch.float32))
        else:
            self.register_parameter("beta_uv", None)
            self.register_parameter("beta_vu", None)
            self.register_parameter("beta_mutual", None)

        # Optional gated nonlinear fusion conditioned on static tie presence.
        if fusion_mode in ("mlp", "both"):
            if self.input_dim1 == self.input_dim2:
                ctx_dim = 2 * self.input_dim1 + 3
            else:
                ctx_dim = self.input_dim1 + self.input_dim2 + 3
            mlp_hid = max(32, self.hidden_dim // 2)
            out_proj = nn.Linear(mlp_hid, self.output_dim)
            nn.init.zeros_(out_proj.weight)
            nn.init.zeros_(out_proj.bias)
            self.static_mlp = nn.Sequential(
                nn.Linear(ctx_dim, mlp_hid),
                nn.LayerNorm(mlp_hid),
                nn.GELU(),
                nn.Dropout(dropout),
                out_proj,
            )
        else:
            self.static_mlp = None

    def forward(self, input_1: torch.Tensor, input_2: torch.Tensor) -> torch.Tensor:
        if input_1.shape[-1] != self.input_dim1 + 1 or input_2.shape[-1] != self.input_dim2 + 1:
            raise ValueError(
                f"StaticPriorMergeLayer expected trailing static flags with widths "
                f"({self.input_dim1 + 1}, {self.input_dim2 + 1}), got "
                f"({input_1.shape[-1]}, {input_2.shape[-1]})."
            )
        if input_1.shape[0] != input_2.shape[0]:
            raise ValueError(
                f"Batch size mismatch in StaticPriorMergeLayer: {input_1.shape[0]} vs {input_2.shape[0]}"
            )

        h1, s_uv = input_1[:, :-1], input_1[:, -1:]
        h2, s_vu = input_2[:, :-1], input_2[:, -1:]
        s_mut = s_uv * s_vu

        out = self.base_merge(input_1=h1, input_2=h2)

        if self.beta_uv is not None and self.beta_vu is not None and self.beta_mutual is not None:
            out = (
                out
                + s_uv * self.beta_uv.view(1, -1)
                + s_vu * self.beta_vu.view(1, -1)
                + s_mut * self.beta_mutual.view(1, -1)
            )

        if self.static_mlp is not None:
            has_static = torch.clamp(s_uv + s_vu, max=1.0)
            static_feats = torch.cat([s_uv, s_vu, s_mut], dim=-1)
            if self.input_dim1 == self.input_dim2:
                ctx = torch.cat([h1 * h2, torch.abs(h1 - h2), static_feats], dim=-1)
            else:
                ctx = torch.cat([h1, h2, static_feats], dim=-1)
            # Zero out nonlinear branch whenever no static tie exists so non-follower
            # pairs receive no extra decoder capacity over vanilla MergeLayer.
            out = out + has_static * self.static_mlp(ctx)

        return out

    @torch.no_grad()
    def export_interpretable_params(self) -> dict[str, Any]:
        info: dict[str, Any] = {"fusion_mode": self.fusion_mode}
        if self.beta_uv is not None:
            info["beta_uv"] = [float(v) for v in self.beta_uv.detach().cpu().tolist()]
            info["beta_vu"] = [float(v) for v in self.beta_vu.detach().cpu().tolist()]
            info["beta_mutual"] = [float(v) for v in self.beta_mutual.detach().cpu().tolist()]
        if self.static_mlp is not None:
            last_layer = self.static_mlp[-1]
            info["static_mlp_out_weight_l2"] = float(
                last_layer.weight.detach().norm().cpu().item()
            )
        return info


def wrap_model_with_static_prior(
    backbone: nn.Module,
    embed_dim: int,
    static_prior: StaticSocialPrior,
    fusion_mode: str = "both",
    dropout: float = 0.1,
) -> nn.Sequential:
    """Build `nn.Sequential(StaticPriorBackboneWrapper, StaticPriorMergeLayer)`."""
    wrapped_backbone = StaticPriorBackboneWrapper(backbone=backbone, static_prior=static_prior)
    predictor = StaticPriorMergeLayer(
        input_dim1=embed_dim,
        input_dim2=embed_dim,
        hidden_dim=embed_dim,
        output_dim=1,
        fusion_mode=fusion_mode,
        dropout=dropout,
    )
    return nn.Sequential(wrapped_backbone, predictor)
