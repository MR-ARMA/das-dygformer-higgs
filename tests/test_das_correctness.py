"""Correctness, strict causality, zero-init equivalence, and v2 tests for DAS-DyGFormer.

Run from repo root:
    python -m pytest tests/test_das_correctness.py -v
"""
from __future__ import annotations

import math
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from higgs.das_memory import (  # noqa: E402
    CausalDirectedPairIndex,
    MultiChannelCausalMemory,
    StaticSocialPrior,
)
from higgs.das_dygformer import DASDyGFormer, SteeredTransformerEncoder  # noqa: E402
from higgs.eval_protocol import _EdgeHistory  # noqa: E402
from higgs.ranking_metrics import (  # noqa: E402
    compute_ranking_metrics,
    generate_historical_ranking_negatives,
    generate_random_ranking_negatives,
)
from higgs.splits import build_self_loop_safe_sampler  # noqa: E402
from higgs.static_gat import StaticGATBackbone, build_static_train_graph  # noqa: E402
from higgs.static_prior_wrappers import wrap_model_with_static_prior  # noqa: E402


class _DummyData:
    def __init__(self, src, dst, ts, edge_ids):
        self.src_node_ids = np.asarray(src, dtype=np.int64)
        self.dst_node_ids = np.asarray(dst, dtype=np.int64)
        self.node_interact_times = np.asarray(ts, dtype=np.float64)
        self.edge_ids = np.asarray(edge_ids, dtype=np.int64)


# --------------------------------------------------------------------------- #
# Core v1 correctness tests (preserved)
# --------------------------------------------------------------------------- #
def test_causal_pair_index_strict_inequality():
    """Future events (t_k > t) and same-timestamp events (t_k == t) must NEVER leak."""
    idx = CausalDirectedPairIndex(
        src_node_ids=np.array([1, 1, 1, 2]),
        dst_node_ids=np.array([2, 2, 2, 1]),
        timestamps=np.array([100.0, 200.0, 300.0, 150.0]),
        interaction_types=np.array([0, 1, 2, 0], dtype=np.int8),
        time_scale=100.0,
    )

    dt, ty, mk = idx.query_pairs(np.array([1]), np.array([2]), np.array([100.0]), max_events_per_pair=4)
    assert mk.sum() == 0, "Same-timestamp event leaked into t=100 query"

    dt, ty, mk = idx.query_pairs(np.array([1]), np.array([2]), np.array([200.0]), max_events_per_pair=4)
    assert mk.sum() == 1
    assert ty[0, 0] == 0
    assert np.isclose(dt[0, 0], 1.0)

    dt_r, ty_r, mk_r = idx.query_pairs(np.array([2]), np.array([1]), np.array([200.0]), max_events_per_pair=4)
    assert mk_r.sum() == 1
    assert np.isclose(dt_r[0, 0], 0.5)

    dt3, ty3, mk3 = idx.query_pairs(np.array([1]), np.array([2]), np.array([350.0]), max_events_per_pair=4)
    assert mk3.sum() == 3
    assert ty3[0, :3].tolist() == [0, 1, 2]
    assert np.allclose(dt3[0, :3], [2.5, 1.5, 0.5])


def test_causal_memory_math_and_ablations():
    """Verify exact Eq. (1)-(3) values, differentiability, untyped (A2), and no_decay (A3)."""
    dt = torch.tensor([[1.0, 2.0, 0.0], [4.0, 0.0, 0.0]], dtype=torch.float32)
    ty = torch.tensor([[0, 1, 0], [2, 0, 0]], dtype=torch.int64)
    mk = torch.tensor([[True, True, False], [True, False, False]], dtype=torch.bool)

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

    mem_u = MultiChannelCausalMemory(das_mode="untyped", init_decay_rate=0.3, init_type_weight=1.5)
    lam_u = mem_u.decay_rates()
    w_u = mem_u.type_weights()
    assert torch.allclose(lam_u, lam_u[0].expand(3))
    assert torch.allclose(w_u, w_u[0].expand(3))

    mem_nd = MultiChannelCausalMemory(das_mode="no_decay", init_type_weight=1.0)
    assert torch.all(mem_nd.decay_rates() == 0.0)
    out_a = mem_nd(dt, ty, mk)
    out_b = mem_nd(dt * 100.0, ty, mk)
    assert torch.allclose(out_a, out_b, atol=1e-6), "no_decay must be independent of delta_t"


def test_zero_init_steered_transformer_equivalence():
    """At epoch 0 (all steering gammas/betas == 0), output == unsteered attention."""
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
    ef[1:, 0] = 1.0
    train = _DummyData(
        src=[1, 2, 3, 1, 4, 2],
        dst=[2, 3, 4, 3, 1, 4],
        ts=[10, 20, 30, 40, 50, 60],
        edge_ids=[1, 2, 3, 4, 5, 6],
    )
    feats, nbrs, mask = build_static_train_graph(train, ef, num_nodes_with_pad=8, max_neighbors=4, seed=0)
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

    const_m = compute_ranking_metrics(np.full(5, 0.5), np.full((5, 50), 0.5))
    assert math.isclose(const_m["mean_rank"], 26.0)
    assert const_m["hits@10"] == 0.0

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


# --------------------------------------------------------------------------- #
# v2 tests (Shots 1 - 4)
# --------------------------------------------------------------------------- #
def test_causal_node_roles_strict_inequality_and_asymmetry():
    """Node role profiles must enforce t_k < t, reflect out/in asymmetry, and zero-fill unseen nodes."""
    idx = CausalDirectedPairIndex(
        src_node_ids=np.array([1, 1, 3, 2]),
        dst_node_ids=np.array([2, 3, 2, 4]),
        timestamps=np.array([100.0, 150.0, 200.0, 300.0]),
        interaction_types=np.array([0, 0, 1, 2], dtype=np.int8),
        time_scale=100.0,
    )

    # At t=200: only t=100 (1->2) and t=150 (1->3) exist; t=200 (3->2) & t=300 (2->4) MUST NOT leak.
    roles = idx.query_node_roles(
        np.array([1, 2, 3, 4, 0, 9999]),
        np.array([200.0, 200.0, 200.0, 200.0, 200.0, 200.0]),
        recency_scale=10.0,
    )
    # Node 1: out=2, in=0 -> positive asymmetry (+2/3)
    assert math.isclose(roles[0, 0], math.log1p(2), rel_tol=1e-5)
    assert roles[0, 1] == 0.0
    assert math.isclose(roles[0, 2], 2.0 / 3.0, rel_tol=1e-5)
    # Node 2: out=0, in=1 -> negative asymmetry (-1/2)
    assert roles[1, 0] == 0.0
    assert math.isclose(roles[1, 1], math.log1p(1), rel_tol=1e-5)
    assert math.isclose(roles[1, 2], -0.5, rel_tol=1e-5)
    # Node 3: only incoming from 1 at t=150 (its outgoing 3->2 at t=200 is excluded!)
    assert roles[2, 0] == 0.0 and math.isclose(roles[2, 1], math.log1p(1), rel_tol=1e-5)
    # Node 4 (future only), padding 0, and unseen 9999 must all be exact zeros
    assert np.allclose(roles[3], 0.0)
    assert np.allclose(roles[4], 0.0)
    assert np.allclose(roles[5], 0.0)

    # Recency decays monotonically as query_time advances without new events.
    r_near = idx.query_node_roles(np.array([1]), np.array([200.0]), recency_scale=10.0)[0, 3]
    r_far = idx.query_node_roles(np.array([1]), np.array([600.0]), recency_scale=10.0)[0, 3]
    assert 0.0 < r_far < r_near < 1.0


def test_hierarchical_shrinkage_penalty_and_gradients():
    """Verify Empirical-Bayes group-mean shrinkage penalty and pull-toward-mean gradients."""
    mem = MultiChannelCausalMemory(num_types=3, das_mode="full", hierarchical_shrinkage=True)
    assert mem.shrinkage_penalty().item() == 0.0

    # Diverge channel 0 upward -> penalty equals sum_r (psi_r - mean)^2 and grad pulls ch0 down.
    with torch.no_grad():
        mem.psi.data[0] += 0.6
    pen = mem.shrinkage_penalty()
    expected = ((mem.psi.detach() - mem.psi.detach().mean()) ** 2).sum().item()
    assert math.isclose(pen.item(), expected, rel_tol=1e-5)

    pen.backward()
    assert mem.psi.grad[0].item() > 0.0, "High channel must be pushed down toward shared mean"
    assert mem.psi.grad[1].item() < 0.0 and mem.psi.grad[2].item() < 0.0

    # Untyped and disabled-shrinkage modes always produce exact 0.0 penalty.
    mem_u = MultiChannelCausalMemory(num_types=3, das_mode="untyped", hierarchical_shrinkage=True)
    assert mem_u.shrinkage_penalty().item() == 0.0
    mem_off = MultiChannelCausalMemory(num_types=3, das_mode="full", hierarchical_shrinkage=False)
    mem_off.psi.data[0] += 1.0
    assert mem_off.shrinkage_penalty().item() == 0.0


def test_steered_transformer_soft_bias_clipping_and_return_attn():
    """Additive bias must be smoothly bounded by max_attn_bias, and all v2 heads get gradients."""
    torch.manual_seed(7)
    cap = 4.0
    block = SteeredTransformerEncoder(
        attention_dim=16, num_heads=2, dropout=0.0,
        use_static_prior=True, use_bidirectional_neighbor_bias=True,
        use_cold_pair_signals=True, max_attn_bias=cap,
    )
    block.eval()

    # 1. Extreme bias values must be strictly bounded inside (-cap, +cap).
    with torch.no_grad():
        block.gamma_self.fill_(100.0)
    extreme = torch.full((2, 1, 1, 6), 50.0)
    bounded = block._combine_bias(b_self=extreme)
    assert bounded is not None
    assert float(bounded.detach().abs().max().item()) <= cap + 1e-6
    assert float(bounded.detach().abs().max().item()) > cap - 1e-2

    # 2. Fresh zero-init block: verify return_attn probabilities and gradient flow to all v2 params.
    block2 = SteeredTransformerEncoder(
        attention_dim=16, num_heads=2, dropout=0.0,
        use_static_prior=True, use_bidirectional_neighbor_bias=True,
        use_cold_pair_signals=True, max_attn_bias=5.0,
    )
    x = torch.randn(2, 6, 16)
    out, attn = block2(
        x,
        b_self=torch.rand(2, 1, 1, 6),
        b_self_rev=torch.rand(2, 1, 1, 6),
        b_cross=torch.rand(2, 1, 6, 6),
        b_cross_rev=torch.rand(2, 1, 6, 6),
        b_role=torch.randn(2, 1, 6, 6),
        b_dir_cooc_chain=torch.rand(2, 1, 6, 6),
        b_dir_cooc_shared=torch.rand(2, 1, 6, 6),
        b_static=torch.randint(0, 2, (2, 1, 6, 6)).float(),
        b_static_rev=torch.randint(0, 2, (2, 1, 6, 6)).float(),
        return_attn=True,
    )
    assert attn.shape == (2, 2, 6, 6)
    assert torch.allclose(attn.sum(dim=-1), torch.ones(2, 2, 6), atol=1e-5)

    out.pow(2).mean().backward()
    for p_name in (
        "gamma_self", "gamma_self_rev", "gamma_cross", "gamma_cross_rev",
        "gamma_role", "gamma_dir_cooc_chain", "gamma_dir_cooc_shared",
        "beta_static", "beta_static_rev",
    ):
        param = getattr(block2, p_name)
        assert param is not None and param.grad is not None and param.grad.abs().sum() > 0


def test_static_prior_subsample_and_prewindow_zero_leakage():
    """Verify deterministic edge subsampling and strictly causal pre-window prior construction."""
    src = np.arange(1, 2001, dtype=np.int64)
    dst = np.arange(2, 2002, dtype=np.int64)
    full_sp = StaticSocialPrior.from_edges(src, dst)
    assert full_sp.num_edges == 2000

    sub50_a = full_sp.subsample(0.5, seed=11)
    sub50_b = full_sp.subsample(0.5, seed=11)
    sub20 = full_sp.subsample(0.2, seed=11)
    sub0 = full_sp.subsample(0.0, seed=11)
    assert np.array_equal(sub50_a.sorted_keys, sub50_b.sorted_keys)
    assert np.all(np.diff(sub50_a.sorted_keys) > 0)
    assert 850 <= sub50_a.num_edges <= 1150
    assert 300 <= sub20.num_edges <= 500
    assert sub0.num_edges == 0

    # Pre-window prior must strictly exclude events at or after cutoff_time.
    data = _DummyData(
        src=[1, 2, 3, 4],
        dst=[2, 3, 4, 5],
        ts=[10.0, 20.0, 30.0, 40.0],
        edge_ids=[1, 2, 3, 4],
    )
    pre = StaticSocialPrior.from_prewindow(data, cutoff_time=30.0)
    assert pre.lookup(np.array([1, 2, 3, 4]), np.array([2, 3, 4, 5])).tolist() == [1.0, 1.0, 0.0, 0.0]


def test_static_prior_wrappers_equivalence_capacity_and_kwargs():
    """StaticPrior wrappers match base_merge at init, gate non-followers, and forward **kwargs."""
    class _KwargsBackbone(nn.Module):
        def __init__(self, dim: int = 16) -> None:
            super().__init__()
            self.emb = nn.Embedding(10, dim)
            self.last_kwargs: dict = {}

        def set_neighbor_sampler(self, s) -> None:
            return None

        def compute_src_dst_node_temporal_embeddings(
            self, src_node_ids, dst_node_ids, node_interact_times, **kwargs
        ):
            self.last_kwargs = dict(kwargs)
            return (
                self.emb(torch.as_tensor(src_node_ids, dtype=torch.long)),
                self.emb(torch.as_tensor(dst_node_ids, dtype=torch.long)),
            )

    sp = StaticSocialPrior.from_edges(np.array([1, 2]), np.array([2, 3]))
    src = np.array([1, 4, 2])  # (1->2) follower, (4->5) non-follower, (2->1) reverse-follower
    dst = np.array([2, 5, 1])
    ts = np.array([10.0, 20.0, 30.0])

    for mode in ("logit_bias", "mlp", "both"):
        bb = _KwargsBackbone(dim=16)
        model = wrap_model_with_static_prior(bb, embed_dim=16, static_prior=sp, fusion_mode=mode, dropout=0.0)
        model.eval()

        s_raw, d_raw = bb.compute_src_dst_node_temporal_embeddings(src, dst, ts)
        base_logits = model[1].base_merge(input_1=s_raw, input_2=d_raw)

        s_aug, d_aug = model[0].compute_src_dst_node_temporal_embeddings(
            src, dst, ts, num_neighbors=10, time_gap=2000
        )
        assert bb.last_kwargs == {"num_neighbors": 10, "time_gap": 2000}
        init_logits = model[1](input_1=s_aug, input_2=d_aug)
        assert torch.allclose(base_logits, init_logits, atol=1e-6), f"Epoch-0 mismatch for mode={mode}"

        # Activate fusion weights: non-follower pair (index 1) must stay identical to base_merge.
        with torch.no_grad():
            if model[1].beta_uv is not None:
                model[1].beta_uv.fill_(1.5)
                model[1].beta_vu.fill_(0.8)
            if model[1].static_mlp is not None:
                model[1].static_mlp[-1].weight.fill_(0.5)
        after_logits = model[1](input_1=s_aug, input_2=d_aug)
        assert torch.allclose(base_logits[1], after_logits[1], atol=1e-6), f"Leaked capacity in mode={mode}"
        assert not torch.allclose(base_logits[0], after_logits[0], atol=1e-4)
        assert not torch.allclose(base_logits[2], after_logits[2], atol=1e-4)


def test_das_dygformer_end_to_end_v2_causality_and_diagnostics():
    """End-to-end DASDyGFormer v2 forward must be 100% blind to events with t >= query_time."""
    rng = np.random.RandomState(0)
    nf = rng.randn(10, 16).astype(np.float32)
    nf[0] = 0.0
    ef = np.zeros((16, 16), dtype=np.float32)
    for eid in range(1, 16):
        ef[eid, (eid - 1) % 3] = 1.0  # valid RT/RE/MT one-hot

    early = _DummyData(
        src=[1, 2, 3, 1, 4, 2, 5, 3, 1, 6],
        dst=[2, 3, 4, 3, 2, 5, 1, 2, 5, 2],
        ts=[10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0, 90.0, 100.0],
        edge_ids=list(range(1, 11)),
    )
    # Append same-timestamp (100.0) and future (> 100.0) events on the exact same active nodes.
    full = _DummyData(
        src=list(early.src_node_ids) + [1, 2, 3, 4, 5],
        dst=list(early.dst_node_ids) + [2, 1, 5, 1, 2],
        ts=list(early.node_interact_times) + [100.0, 110.0, 120.0, 130.0, 140.0],
        edge_ids=list(range(1, 16)),
    )

    early_sampler = build_self_loop_safe_sampler(early, seed=0)
    full_sampler = build_self_loop_safe_sampler(full, seed=0)
    early_idx = CausalDirectedPairIndex.from_data(early, ef, time_scale=100.0, num_types=3)
    full_idx = CausalDirectedPairIndex.from_data(full, ef, time_scale=100.0, num_types=3)
    sp = StaticSocialPrior.from_edges(np.array([1, 2, 3]), np.array([2, 3, 1]))

    torch.manual_seed(123)
    model = DASDyGFormer(
        node_raw_features=nf,
        edge_raw_features=ef,
        neighbor_sampler=early_sampler,
        pair_index=early_idx,
        time_feat_dim=16,
        channel_embedding_dim=8,
        patch_size=1,
        num_layers=1,
        num_heads=2,
        dropout=0.0,
        max_input_sequence_length=8,
        device="cpu",
        das_mode="static_prior",
        max_events_per_pair=8,
        static_prior=sp,
        hierarchical_shrinkage=True,
        shrinkage_weight=1e-2,
        max_attn_bias=5.0,
        use_bidirectional_neighbor_bias=True,
        use_cold_pair_signals=True,
        num_interaction_types=3,
    )
    # Turn ON every steering scalar so all bias paths actively contribute.
    with torch.no_grad():
        blk = model.transformers[0]
        for pname in (
            "gamma_self", "gamma_self_rev", "gamma_cross", "gamma_cross_rev",
            "gamma_role", "gamma_dir_cooc_chain", "gamma_dir_cooc_shared",
            "beta_static", "beta_static_rev",
        ):
            getattr(blk, pname).fill_(0.4)
    model.eval()

    q_src = np.array([1, 2, 3], dtype=np.int64)
    q_dst = np.array([2, 5, 1], dtype=np.int64)
    q_ts_100 = np.array([100.0, 100.0, 100.0], dtype=np.float64)

    with torch.no_grad():
        s_early, d_early = model.compute_src_dst_node_temporal_embeddings(q_src, q_dst, q_ts_100)
        model.set_neighbor_sampler(full_sampler)
        model.set_pair_index(full_idx)
        s_full, d_full = model.compute_src_dst_node_temporal_embeddings(q_src, q_dst, q_ts_100)
        s_later, d_later = model.compute_src_dst_node_temporal_embeddings(
            q_src, q_dst, np.array([150.0, 150.0, 150.0])
        )

    assert torch.allclose(s_early, s_full, atol=1e-5), "Future/same-timestamp event leaked into src_emb!"
    assert torch.allclose(d_early, d_full, atol=1e-5), "Future/same-timestamp event leaked into dst_emb!"
    assert not torch.allclose(s_full, s_later, atol=1e-4), "Model failed to react to genuine past events"

    diag = model.extract_attention_diagnostics(q_src, q_dst, np.array([150.0, 150.0, 150.0]))
    assert len(diag["layers"]) == 1
    assert all(0.0 <= m <= 1.0 for m in diag["layers"][0]["src_to_dst_mass_per_head"])
    assert "b_dir_cooc_chain" in diag["bias_stats"] and "b_role" in diag["bias_stats"]

    exported = model.export_interpretable_params()
    assert "shrinkage_l2" in exported and "gamma_cross_rev" in exported["steering_layers"][0]
    assert model.regularization_loss().item() == 0.0


def test_training_helpers_mixed_ns_scheduler_and_selection():
    """Verify train_higgs v2 helpers: causal Mixed NS, cosine warmup LR, and harmonic AP."""
    import train_higgs as th

    rng = np.random.RandomState(42)
    n = 300
    src = rng.randint(1, 25, size=n).astype(np.int64)
    dst = rng.randint(1, 25, size=n).astype(np.int64)
    ts = np.sort(rng.randint(0, 80, size=n)).astype(np.float64)
    train = _DummyData(src, dst, ts, np.arange(1, n + 1))
    dst_pool = np.unique(dst)
    hist = _EdgeHistory(src, dst, ts)

    # 1. hist_ratio = 0.0 -> pure random destination replacement (src preserved)
    ns0, nd0 = th.sample_epoch_train_negatives(train, dst_pool, hist, 0.0, np.random.RandomState(0))
    assert np.array_equal(ns0, src)

    # 2. hist_ratio = 1.0 -> every historical draw must be first seen strictly before pos_ts[i]
    ns1, nd1 = th.sample_epoch_train_negatives(train, dst_pool, hist, 1.0, np.random.RandomState(0))
    first_seen = {}
    for a, b, t in zip(src.tolist(), dst.tolist(), ts.tolist()):
        first_seen.setdefault((a, b), t)
    strict_hist = 0
    eligible = 0
    for i in range(n):
        if hist.n_before(float(ts[i])) > 0:
            eligible += 1
            e = (int(ns1[i]), int(nd1[i]))
            if e in first_seen and first_seen[e] < float(ts[i]):
                strict_hist += 1
    assert strict_hist / max(eligible, 1) > 0.95

    # 3. Harmonic AP selection strictly penalizes Historical collapse vs arithmetic mean.
    val_res = {
        "random": {"all": {"average_precision": 0.95}},
        "historical": {"all": {"average_precision": 0.30}},
    }
    harm = th.compute_selection_score(val_res, SimpleNamespace(selection_metric="harmonic_ap"))
    mean = th.compute_selection_score(val_res, SimpleNamespace(selection_metric="mean_ap"))
    assert math.isclose(harm, 2 * 0.95 * 0.30 / (0.95 + 0.30), rel_tol=1e-6)
    assert harm < mean

    # 4. Warmup + cosine LR multiplier starts small, hits 1.0, and decays to min_lr_ratio.
    lr_fn = th.build_lr_lambda(total_steps=100, schedule="cosine", warmup_ratio=0.1, min_lr_ratio=0.05)
    assert lr_fn(0) < lr_fn(5) < lr_fn(9)
    assert math.isclose(lr_fn(9), 1.0, rel_tol=1e-6)
    assert math.isclose(lr_fn(100), 0.05, rel_tol=1e-6)
