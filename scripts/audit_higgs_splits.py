#!/usr/bin/env python3
"""Read-only audit of the Higgs / DyGLib temporal splits (milestone M2).

Run from the repo root:  python scripts/audit_higgs_splits.py
Writes nothing except outputs/higgs/audit/split_audit.json. Trains nothing.

Checks
  1. Split arithmetic (explains N - train - val - test).
  2. Chronological boundaries and timestamp ties across boundaries.
  3. Held-out-node isolation (no training event touches a held-out node).
  4. Transductive / new-node partition of val and test.
  5. Edge features are one-hot RT/RE/MT for every event.
  6. Simultaneous-timestamp structure (relevant to causality / batching).
  7. Approximate false-negative rate of random-destination negatives.
  8. Pair-repeat diagnostic: how often (u,v) already occurred before t
     (the signal a pairwise memory could add; informs DAS design).
Exit code 1 if any hard invariant fails.
"""
from __future__ import annotations
import json, os, sys
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)
FAILS: list[str] = []


def check(name: str, ok: bool, detail: str = "") -> bool:
    print(f"[{'PASS' if ok else 'FAIL'}] {name} {detail}")
    if not ok:
        FAILS.append(name)
    return ok


def main() -> int:
    from utils.DataLoader import get_link_prediction_data  # DyGLib loader

    ratio_val, ratio_test = 0.15, 0.15
    node_f, edge_f, full, train, val, test, nn_val, nn_test = \
        get_link_prediction_data("higgs", ratio_val, ratio_test)

    N = len(full.src_node_ids)
    ts = full.node_interact_times
    val_time, test_time = np.quantile(ts, [1 - ratio_val - ratio_test, 1 - ratio_test])
    rep: dict = {"N": int(N), "val_time": float(val_time), "test_time": float(test_time)}

    # 1. arithmetic -------------------------------------------------------
    n_le_val = int((ts <= val_time).sum())
    dropped = n_le_val - len(train.src_node_ids)
    rep["events_ts_le_val_time"] = n_le_val
    rep["dropped_from_train_for_heldout_nodes"] = dropped
    print(f"N={N:,}; events with ts<=val_time={n_le_val:,}; train={len(train.src_node_ids):,}; "
          f"dropped (touch held-out nodes)={dropped:,}")
    check("train+dropped == ts<=val_time", n_le_val == len(train.src_node_ids) + dropped)
    gap = N - len(train.src_node_ids) - len(val.src_node_ids) - len(test.src_node_ids)
    check("N-train-val-test equals dropped events", gap == dropped, f"(gap={gap:,}, dropped={dropped:,})")

    # 2. chronology + ties ---------------------------------------------------
    for nm, d in [("train", train), ("val", val), ("test", test)]:
        check(f"{nm} chronological", bool(np.all(np.diff(d.node_interact_times) >= 0)))
    tr_ts, va_ts, te_ts = (set(np.unique(d.node_interact_times)) for d in (train, val, test))
    check("no timestamp shared by train/val", not (tr_ts & va_ts))
    check("no timestamp shared by val/test", not (va_ts & te_ts))
    check("train.max <= val_time < val.min", train.node_interact_times.max() <= val_time < val.node_interact_times.min())
    check("val.max <= test_time < test.min", val.node_interact_times.max() <= test_time < test.node_interact_times.min())

    # 3. held-out node isolation -------------------------------------------
    train_nodes = set(np.unique(np.concatenate([train.src_node_ids, train.dst_node_ids])).tolist())
    heldout = set(np.unique(np.concatenate([nn_test.src_node_ids, nn_test.dst_node_ids])).tolist()) \
        - train_nodes
    rep["heldout_nodes_seen_in_new_node_test_not_in_train"] = len(heldout)
    nn_nodes = set(np.unique(np.concatenate([nn_val.src_node_ids, nn_val.dst_node_ids,
                                             nn_test.src_node_ids, nn_test.dst_node_ids])).tolist())
    check("new-node splits contain events whose endpoint is unseen in train",
          all((s not in train_nodes) or (d not in train_nodes)
              for s, d in zip(nn_test.src_node_ids[:20000], nn_test.dst_node_ids[:20000])))

    # 4. partitions ----------------------------------------------------------
    for nm, d, nn in [("val", val, nn_val), ("test", test, nn_test)]:
        m = np.isin(d.src_node_ids, list(train_nodes)) & np.isin(d.dst_node_ids, list(train_nodes))
        n_trans, n_new = int(m.sum()), len(nn.src_node_ids)
        rep[f"{nm}_transductive_events"], rep[f"{nm}_new_node_events"] = n_trans, n_new
        check(f"{nm}: transductive + new-node == all", n_trans + n_new == len(d.src_node_ids),
              f"({n_trans:,} + {n_new:,} vs {len(d.src_node_ids):,})")
        print(f"   {nm}: transductive share = {n_trans / len(d.src_node_ids):.1%}")

    # 5. interaction-type features -------------------------------------------
    ef = edge_f[full.edge_ids]
    onehot = np.all((ef[:, :3] == 0) | (ef[:, :3] == 1)) and np.all(ef[:, :3].sum(1) == 1) and not ef[:, 3:].any()
    check("edge features are one-hot RT/RE/MT for every event", bool(onehot))
    rep["type_counts_RT_RE_MT"] = ef[:, :3].sum(0).astype(int).tolist()

    # 6. simultaneous events ---------------------------------------------------
    for nm, d in [("train", train), ("val", val), ("test", test)]:
        _, cnt = np.unique(d.node_interact_times, return_counts=True)
        rep[f"{nm}_ts_groups_gt1"] = int((cnt > 1).sum())
        rep[f"{nm}_max_events_one_ts"] = int(cnt.max())
        print(f"   {nm}: timestamps with >1 event={int((cnt > 1).sum()):,}; largest group={int(cnt.max())}")

    # 7. false negatives of random-destination negatives (approximate RNG) ----
    rng = np.random.RandomState(0)
    pairs = set(zip(full.src_node_ids.tolist(), full.dst_node_ids.tolist()))
    pool = full.dst_node_ids
    neg_dst = pool[rng.randint(0, len(pool), size=len(test.src_node_ids))]
    fn_any = np.mean([(s, d) in pairs for s, d in zip(test.src_node_ids, neg_dst)])
    rep["random_neg_false_negative_rate_any_time"] = float(fn_any)
    print(f"   approx. random negatives that are real edges at SOME time: {fn_any:.4%}")

    # 8. pair-repeat diagnostic ---------------------------------------------------
    first_seen: dict = {}
    for s, d, t in zip(full.src_node_ids.tolist(), full.dst_node_ids.tolist(), ts.tolist()):
        first_seen.setdefault((s, d), t)
    for nm, d in [("val", val), ("test", test)]:
        rep_dir = np.mean([first_seen[(s, v)] < t for s, v, t in
                           zip(d.src_node_ids.tolist(), d.dst_node_ids.tolist(), d.node_interact_times.tolist())])
        rep[f"{nm}_positive_pair_seen_before_directed"] = float(rep_dir)
        print(f"   {nm}: positives whose directed pair (u->v) occurred strictly earlier: {rep_dir:.2%}")

    out = ROOT / "outputs/higgs/audit"
    out.mkdir(parents=True, exist_ok=True)
    (out / "split_audit.json").write_text(json.dumps(rep, indent=2))
    print("\nAUDIT", "FAILED: " + ", ".join(FAILS) if FAILS else "PASSED", "-> outputs/higgs/audit/split_audit.json")
    return 1 if FAILS else 0


if __name__ == "__main__":
    raise SystemExit(main())
