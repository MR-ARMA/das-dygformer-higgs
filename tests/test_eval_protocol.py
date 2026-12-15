"""Unit tests for src/higgs/eval_protocol.py (no DyGLib or data needed).

    python -m pytest tests/test_eval_protocol.py -q
"""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from higgs.eval_protocol import (historical_negatives, load_negatives, pooled_metrics,  # noqa: E402
                                 positives_fingerprint, random_negatives, save_negatives)


def _stream(n=600, nodes=50, seed=0):
    r = np.random.RandomState(seed)
    src = r.randint(1, nodes, n); dst = r.randint(1, nodes, n)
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
    # ranking: 0.9(+) 0.85(-) 0.8(+) 0.1(-) -> AUC = 3/4 ; AP = (1/1 + 2/3)/2
    assert m["roc_auc"] == pytest.approx(0.75)
    assert m["average_precision"] == pytest.approx((1 + 2 / 3) / 2)
    exp_bce = -np.mean(np.log([0.9, 0.8, 0.9, 0.15]))
    assert m["bce"] == pytest.approx(exp_bce)

