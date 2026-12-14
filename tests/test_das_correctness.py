"""Correctness, strict causality, zero-init equivalence, and ablation tests for DAS-DyGFormer.

Run from repo root:
    python -m pytest tests/test_das_correctness.py -q
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from higgs.das_memory import (
    CausalDirectedPairIndex,
    MultiChannelCausalMemory,
    StaticSocialPrior,
)
from higgs.das_dygformer import SteeredTransformerEncoder
from higgs.ranking_metrics import (
    compute_ranking_metrics,
    generate_historical_ranking_negatives,
    generate_random_ranking_negatives,
)
from higgs.static_gat import StaticGATBackbone, build_static_train_graph


class _DummyData:
    def __init__(self, src, dst, ts, edge_ids):
        self.src_node_ids = np.asarray(src, dtype=np.int64)
        self.dst_node_ids = np.asarray(dst, dtype=np.int64)
        self.node_interact_times = np.asarray(ts, dtype=np.float64)
        self.edge_ids = np.asarray(edge_ids, dtype=np.int64)


def test_causal_pair_index_strict_inequality():
    """Future events (t_k > t) and same-timestamp events (t_k == t) must NEVER leak."""
    # Pair (1 -> 2) interacts at t=100 (RT=0), t=200 (RE=1), t=300 (MT=2).
    idx = CausalDirectedPairIndex(
        src_node_ids=np.array([1, 1, 1, 2]),
        dst_node_ids=np.array([2, 2, 2, 1]),
        timestamps=np.array([100.0, 200.0, 300.0, 150.0]),
        interaction_types=np.array([0, 1, 2, 0], dtype=np.int8),
        time_scale=100.0,
    )

    # Query at t=100: strictly earlier events for (1->2) = NONE (same-timestamp excluded!)
    dt, ty, mk = idx.query_pairs(np.array([1]), np.array([2]), np.array([100.0]), max_events_per_pair=4)
    assert mk.sum() == 0, "Same-timestamp event leaked into t=100 query"

    # Query at t=200: only t=100 (RT=0) enters; t=200 and t=300 must be excluded!
    dt, ty, mk = idx.query_pairs(np.array([1]), np.array([2]), np.array([200.0]), max_events_per_pair=4)
    assert mk.sum() == 1
    assert ty[0, 0] == 0
    assert np.isclose(dt[0, 0], 1.0)  # (200 - 100) / 100

    # Directionality check: (2 -> 1) at t=200 sees only t=150 (RT=0), NOT (1 -> 2) events.
    dt_r, ty_r, mk_r = idx.query_pairs(np.array([2]), np.array([1]), np.array([200.0]), max_events_per_pair=4)
    assert mk_r.sum() == 1
    assert np.isclose(dt_r[0, 0], 0.5)

    # Query at t=350: sees all three (1->2) events in order.
    dt3, ty3, mk3 = idx.query_pairs(np.array([1]), np.array([2]), np.array([350.0]), max_events_per_pair=4)
    assert mk3.sum() == 3
    assert ty3[0, :3].tolist() == [0, 1, 2]
    assert np.allclose(dt3[0, :3], [2.5, 1.5, 0.5])


def test_causal_memory_math_and_ablations():
    """Verify exact Eq. (1)-(3) values, differentiability, untyped (A2), and no_decay (A3)."""
    dt = torch.tensor([[1.0, 2.0, 0.0], [4.0, 0.0, 0.0]], dtype=torch.float32)
    ty = torch.tensor([[0, 1, 0], [2, 0, 0]], dtype=torch.int64)
    mk = torch.tensor([[True, True, False], [True, False, False]], dtype=torch.bool)

    # Full mode: check exact closed form and gradient flow to psi and theta
    mem = MultiChannelCausalMemory(das_mode="full", init_decay_rate=0.5, init_type_weight=2.0)
    out = mem(dt, ty, mk)
    expected_0 = math.log1p(2.0 * math.exp(-0.5 * 1.0) + 2.0 * math.exp(-0.5 * 2.0))
    expected_1 = math.log1p(2.0 * math.exp(-0.5 * 4.0))
    assert torch.allclose(out, torch.tensor([expected_0, expected_1]), atol=1e-5)

    out.sum().backward()
    assert mem.psi.grad is not None and torch.all(torch.isfinite(mem.psi.grad))
    assert mem.theta.grad is not None and torch.all(torch.isfinite(mem.theta.grad))
    assert torch.all(mem.psi.grad < 0), "Increasing decay rate must reduce memory"
    assert torch.all(mem.theta.grad > 0), "Increasing type weight must increase memory"

    # Ablation A2 (untyped): all 3 types share identical lambda and w
    mem_u = MultiChannelCausalMemory(das_mode="untyped", init_decay_rate=0.3, init_type_weight=1.5)
    lam_u = mem_u.decay_rates()
    w_u = mem_u.type_weights()
    assert torch.allclose(lam_u, lam_u[0].expand(3))
    assert torch.allclose(w_u, w_u[0].expand(3))

    # Ablation A3 (no_decay): lambda_r == 0 -> output invariant to delta_t
    mem_nd = MultiChannelCausalMemory(das_mode="no_decay", init_type_weight=1.0)
    assert torch.all(mem_nd.decay_rates() == 0.0)
    out_a = mem_nd(dt, ty, mk)
    out_b = mem_nd(dt * 100.0, ty, mk)
    assert torch.allclose(out_a, out_b, atol=1e-6), "no_decay must be independent of delta_t"


def test_zero_init_steered_transformer_equivalence():
    """At epoch 0 (gamma_self=0, gamma_cross=0, beta_static=0), output == unsteered attention."""
    torch.manual_seed(42)
    block = SteeredTransformerEncoder(attention_dim=32, num_heads=2, dropout=0.0, use_static_prior=True)
    block.eval()

    x = torch.randn(4, 10, 32)
    b_self = torch.rand(4, 1, 1, 10) * 5.0
    b_cross = torch.rand(4, 1, 10, 10) * 5.0
    b_static = torch.randint(0, 2, (4, 1, 10, 10)).float()

    y_vanilla = block(x, b_self=None, b_cross=None, b_static=None)
    y_zero_init = block(x, b_self=b_self, b_cross=b_cross, b_static=b_static)
    assert torch.allclose(y_vanilla, y_zero_init, atol=1e-6), "Zero-init steering changed output!"

    # Now verify gradients flow into gamma_self, gamma_cross, and beta_static!
    y_grad = block(x, b_self=b_self, b_cross=b_cross, b_static=b_static)
    y_grad.pow(2).mean().backward()
    assert block.gamma_self.grad is not None and block.gamma_self.grad.abs().sum() > 0
    assert block.gamma_cross.grad is not None and block.gamma_cross.grad.abs().sum() > 0
    assert block.beta_static.grad is not None and block.beta_static.grad.abs().sum() > 0


def test_static_social_prior_lookup():
    prior = StaticSocialPrior.from_edges(np.array([1, 1, 3]), np.array([2, 5, 4]))
    res = prior.lookup(np.array([1, 2, 3, 0]), np.array([2, 1, 4, 2]))
    assert res.tolist() == [1.0, 0.0, 1.0, 0.0]


def test_static_gat_train_only_and_inductive_safe():
    """StaticGAT runs cleanly on both seen (transductive) and unseen (inductive) nodes."""
    ef = np.zeros((7, 172), dtype=np.float32)
    ef[1:, 0] = 1.0  # RT
    train = _DummyData(
        src=[1, 2, 3, 1, 4, 2],
        dst=[2, 3, 4, 3, 1, 4],
        ts=[10, 20, 30, 40, 50, 60],
        edge_ids=[1, 2, 3, 4, 5, 6],
    )
    feats, nbrs, mask = build_static_train_graph(train, ef, num_nodes_with_pad=8, max_neighbors=4, seed=0)
    # Unseen node 6 must have zero features and no static neighbors (zero leakage)
    assert np.all(feats[6] == 0.0)
    assert not mask[6].any()

    gat = StaticGATBackbone(feats, nbrs, mask, out_dim=16, hidden_dim=16, num_heads=2, dropout=0.0)
    s_emb, d_emb = gat.compute_src_dst_node_temporal_embeddings(
        np.array([1, 6]), np.array([2, 7]), np.array([70.0, 80.0])
    )
    assert s_emb.shape == (2, 16) and d_emb.shape == (2, 16)
    assert torch.isfinite(s_emb).all() and torch.isfinite(d_emb).all()
    (s_emb.sum() + d_emb.sum()).backward()
    assert gat.gat1.W.weight.grad is not None


def test_ranking_metrics_exact_and_tie_safe():
    """Verify MRR, Hits@1, Hits@3, Hits@10 and ensure constant scores cannot cheat."""
    # Query 0: pos > all 20 negs -> rank 1
    # Query 1: 4 negs > pos -> rank 5
    # Query 2: 15 negs > pos -> rank 16
    pos = np.array([0.9, 0.5, 0.1])
    neg = np.zeros((3, 20), dtype=np.float64)
    neg[0, :] = 0.2
    neg[1, :4] = 0.8
    neg[1, 4:] = 0.1
    neg[2, :15] = 0.5
    neg[2, 15:] = 0.0

    m = compute_ranking_metrics(pos, neg)
    expected_mrr = (1.0 / 1.0 + 1.0 / 5.0 + 1.0 / 16.0) / 3.0
    assert math.isclose(m["mrr"], expected_mrr, rel_tol=1e-6)
    assert math.isclose(m["hits@1"], 1.0 / 3.0)
    assert math.isclose(m["hits@3"], 1.0 / 3.0)
    assert math.isclose(m["hits@10"], 2.0 / 3.0)

    # Constant predictor tie test: all scores equal 0.5 across 50 negatives -> mid-rank = 26.0
    const_m = compute_ranking_metrics(np.full(5, 0.5), np.full((5, 50), 0.5))
    assert math.isclose(const_m["mean_rank"], 26.0)
    assert const_m["hits@10"] == 0.0

    # Candidate generators exclude true destination
    rand_negs = generate_random_ranking_negatives(
        np.array([1, 2, 3]), np.array([2, 3, 4]), np.arange(1, 30), num_negatives=10, seed=0
    )
    assert rand_negs.shape == (3, 10)
    assert not np.any(rand_negs == np.array([2, 3, 4])[:, None])

    hist_negs = generate_historical_ranking_negatives(
        np.array([1, 2]), np.array([3, 4]), np.array([100.0, 200.0]),
        np.arange(1, 50), np.arange(2, 51), np.linspace(1.0, 99.0, 49),
        num_negatives=10, seed=0,
    )
    assert hist_negs.shape == (2, 10)
    assert not np.any(hist_negs == np.array([3, 4])[:, None])
