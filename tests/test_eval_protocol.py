"""Unit tests for src/higgs/eval_protocol.py and ranking_metrics.py (no DyGLib or data needed).

    python -m pytest tests/test_eval_protocol.py -v
"""
import math
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from higgs.eval_protocol import (  # noqa: E402
    historical_negatives,
    inductive_negatives,
    load_negatives,
    pooled_metrics,
    positives_fingerprint,
    random_negatives,
    save_negatives,
    stratified_binary_metrics,
)
from higgs.ranking_metrics import (  # noqa: E402
    generate_inductive_ranking_negatives,
    stratified_ranking_metrics,
)


def _stream(n=600, nodes=50, seed=0):
    r = np.random.RandomState(seed)
    src = r.randint(1, nodes, n)
    dst = r.randint(1, nodes, n)
    ts = np.sort(r.randint(0, n // 3, n)).astype(float)  # many ties
    return src, dst, ts


def test_random_keeps_source_and_uses_pool():
    src, dst, _ = _stream()
    ns, nd = random_negatives(src, dst, seed=0)
    assert np.array_equal(ns, src)
    assert set(nd.tolist()) <= set(dst.tolist())


def test_random_is_deterministic():
    src, dst, _ = _stream()
    assert np.array_equal(random_negatives(src, dst, 5)[1], random_negatives(src, dst, 5)[1])
    assert not np.array_equal(random_negatives(src, dst, 5)[1], random_negatives(src, dst, 6)[1])


def test_historical_edges_are_strictly_earlier_and_outside_batch_window():
    src, dst, ts = _stream()
    split = slice(400, 600)
    B = 20
    ns, nd = historical_negatives(src[split], dst[split], ts[split], src, dst, ts, batch_size=B, seed=0)
    first = {}
    for a, b, t in zip(src, dst, ts):
        first.setdefault((a, b), t)
    s_ts = ts[split]
    n_hist = 0
    for k in range(len(ns)):
        bs = (k // B) * B
        t0, t1 = s_ts[bs], s_ts[min(bs + B, len(s_ts)) - 1]
        window = {(a, b) for a, b, t in zip(src, dst, ts) if t0 <= t <= t1}
        e = (ns[k], nd[k])
        assert e not in window, "negative coincides with a real edge in the batch window"
        if e in first and first[e] < t0:
            n_hist += 1
    assert n_hist / len(ns) > 0.9, "most negatives should be historical when history is plentiful"


def test_historical_falls_back_to_random_without_history():
    src, dst, ts = _stream()
    ns, nd = historical_negatives(src[:10], dst[:10], ts[:10], src, dst, ts, batch_size=10, seed=0)
    assert len(ns) == 10  # no edge exists before the first timestamp -> random fill


def test_fingerprint_guards_reuse(tmp_path):
    src, dst, ts = _stream()
    eid = np.arange(1, len(src) + 1)
    fp = positives_fingerprint(src, dst, ts, eid)
    p = tmp_path / "x.npz"
    save_negatives(p, src, dst, {"positives_fingerprint": fp})
    assert np.array_equal(load_negatives(p, fp).neg_dst, dst)
    with pytest.raises(RuntimeError):
        load_negatives(p, positives_fingerprint(src, dst, ts + 1, eid))
    with pytest.raises(FileExistsError):
        save_negatives(p, src, dst, {})


def test_pooled_metrics_against_hand_values():
    m = pooled_metrics(np.array([0.9, 0.8]), np.array([0.1, 0.85]))
    assert m["roc_auc"] == pytest.approx(0.75)
    assert m["average_precision"] == pytest.approx((1 + 2 / 3) / 2)
    exp_bce = -np.mean(np.log([0.9, 0.8, 0.9, 0.15]))
    assert m["bce"] == pytest.approx(exp_bce)


# --------------------------------------------------------------------------- #
# v2 tests (Shot 3: Inductive NS + Stratified Metrics + Logit Auditing)
# --------------------------------------------------------------------------- #
def test_inductive_negatives_are_unseen_in_train_strictly_earlier_and_outside_window():
    src, dst, ts = _stream(n=900, nodes=60, seed=7)
    train_sl = slice(0, 350)
    test_sl = slice(650, 900)
    B = 25

    ns, nd = inductive_negatives(
        src[test_sl], dst[test_sl], ts[test_sl],
        src[train_sl], dst[train_sl],
        src, dst, ts,
        batch_size=B, seed=2,
    )
    train_edges = set(zip(src[train_sl].tolist(), dst[train_sl].tolist()))
    first_unseen = {}
    for a, b, t in zip(src.tolist(), dst.tolist(), ts.tolist()):
        if (a, b) not in train_edges:
            first_unseen.setdefault((a, b), t)

    s_ts = ts[test_sl]
    n_true_ind = 0
    for k in range(len(ns)):
        bs = (k // B) * B
        t0, t1 = s_ts[bs], s_ts[min(bs + B, len(s_ts)) - 1]
        window = {(a, b) for a, b, t in zip(src, dst, ts) if t0 <= t <= t1}
        e = (int(ns[k]), int(nd[k]))
        assert e not in window, "inductive negative coincided with current batch window"
        assert e not in train_edges, "inductive negative leaked a training edge"
        if e in first_unseen and first_unseen[e] < t0:
            n_true_ind += 1
    assert n_true_ind / len(ns) > 0.90


def test_inductive_negatives_are_deterministic():
    src, dst, ts = _stream(n=500, nodes=40, seed=3)
    a1 = inductive_negatives(src[350:], dst[350:], ts[350:], src[:200], dst[:200], src, dst, ts, 20, seed=2)
    a2 = inductive_negatives(src[350:], dst[350:], ts[350:], src[:200], dst[:200], src, dst, ts, 20, seed=2)
    b1 = inductive_negatives(src[350:], dst[350:], ts[350:], src[:200], dst[:200], src, dst, ts, 20, seed=3)
    assert np.array_equal(a1[0], a2[0]) and np.array_equal(a1[1], a2[1])
    assert not np.array_equal(a1[1], b1[1])


def test_inductive_ranking_negatives_exclude_true_dst_and_use_unseen_history():
    # Train uses edges on nodes 1..20 (t in 1..100); post-train inductive edges use destinations 50..99.
    train_src = np.arange(1, 21, dtype=np.int64)
    train_dst = np.arange(2, 22, dtype=np.int64)
    train_ts = np.linspace(1.0, 50.0, 20)

    ind_src = np.repeat(np.arange(1, 11, dtype=np.int64), 5)
    ind_dst = np.arange(50, 100, dtype=np.int64)
    ind_ts = np.linspace(60.0, 120.0, 50)

    eval_src = np.array([1, 2, 3], dtype=np.int64)
    eval_dst = np.array([55, 60, 65], dtype=np.int64)
    eval_ts = np.array([130.0, 140.0, 150.0], dtype=np.float64)

    full_src = np.concatenate([train_src, ind_src, eval_src])
    full_dst = np.concatenate([train_dst, ind_dst, eval_dst])
    full_ts = np.concatenate([train_ts, ind_ts, eval_ts])

    neg_dst = generate_inductive_ranking_negatives(
        eval_src, eval_dst, eval_ts,
        train_src, train_dst,
        full_src, full_dst, full_ts,
        num_negatives=15, seed=2,
    )
    assert neg_dst.shape == (3, 15)
    assert not np.any(neg_dst == eval_dst[:, None])
    # All sampled ranking destinations must come strictly from post-train inductive pool [50..99].
    assert np.all((neg_dst >= 50) & (neg_dst < 100))


def test_stratified_binary_and_ranking_metrics_and_logit_audit():
    pos_l = np.array([2.0, 1.0, -1.0, 3.0])
    neg_l = np.array([-2.0, 2.0, -2.0, 0.0])
    pos_p = 1.0 / (1.0 + np.exp(-pos_l))
    neg_p = 1.0 / (1.0 + np.exp(-neg_l))

    new_m = np.array([False, False, True, True])
    warm_m = np.array([True, False, True, False])
    itypes = np.array([0, 1, 2, 0])
    tnames = ("RT", "RE", "MT")

    res = stratified_binary_metrics(
        pos_prob=pos_p, neg_prob=neg_p, new_node_mask=new_m,
        warm_pair_mask=warm_m, interaction_types=itypes, type_names=tnames,
        pos_logits=pos_l, neg_logits=neg_l,
    )
    # Only index 1 has neg_prob > pos_prob -> inversion rate = 1/4 = 0.25
    assert math.isclose(res["score_distribution"]["paired_inversion_rate"], 0.25)
    assert math.isclose(res["score_distribution"]["logit_margin_mean"], float(np.mean(pos_l - neg_l)))
    assert res["by_pair_warmth"]["warm"]["events"] == 2
    assert res["by_pair_warmth"]["cold"]["events"] == 2
    assert set(res["by_interaction_type"].keys()) == {"RT", "RE", "MT"}
    assert res["by_interaction_type"]["RT"]["events"] == 2

    # Stratified ranking metrics
    neg_scores = np.array([
        [-1.0, -2.0, -3.0],  # rank 1 (warm, RT, trans)
        [3.0, 2.0, 0.0],     # rank 3 (cold, RE, trans)
        [-2.0, -3.0, -4.0],  # rank 1 (warm, MT, new)
        [0.0, 1.0, 2.0],     # rank 1 (cold, RT, new)
    ])
    r_res = stratified_ranking_metrics(
        pos_scores=pos_l, neg_scores=neg_scores, new_node_mask=new_m,
        warm_pair_mask=warm_m, interaction_types=itypes, type_names=tnames,
    )
    assert math.isclose(r_res["by_pair_warmth"]["warm"]["mrr"], 1.0)
    assert math.isclose(r_res["by_pair_warmth"]["cold"]["mrr"], (1.0 / 3.0 + 1.0) / 2.0)
    assert math.isclose(r_res["by_interaction_type"]["RT"]["hits@1"], 1.0)
