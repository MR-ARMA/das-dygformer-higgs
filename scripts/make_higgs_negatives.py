#!/usr/bin/env python3
"""Generate fixed validation/test negatives shared by every model (run once per dataset).

    python scripts/make_higgs_negatives.py                              # random + historical + inductive
    python scripts/make_higgs_negatives.py --dataset mathoverflow       # another dataset
    python scripts/make_higgs_negatives.py --strategies inductive       # inductive only

Output: outputs/<dataset>/negatives/{val,test}_{random,historical,inductive}_seed{0,2}.npz
Existing files are never overwritten. Generating test negatives does not
evaluate anything on the test set.
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))
os.chdir(ROOT)

from higgs.eval_protocol import (  # noqa: E402
    DEFAULT_SEEDS,
    STRATEGIES,
    historical_negatives,
    inductive_negatives,
    negative_path,
    positives_fingerprint,
    random_negatives,
    save_negatives,
)
from higgs.splits import load_higgs_splits  # noqa: E402


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset", default="higgs")
    p.add_argument("--strategies", nargs="+", default=list(STRATEGIES), choices=STRATEGIES)
    p.add_argument("--splits", nargs="+", default=["val", "test"], choices=["val", "test"])
    p.add_argument(
        "--historical-batch-size",
        type=int,
        default=200,
        help="batch window used to define 'historical' and 'inductive' (DyGLib default 200)",
    )
    p.add_argument("--out-dir", default=None, help="defaults to outputs/<dataset>/negatives")
    args = p.parse_args()

    S = load_higgs_splits(args.dataset)
    full = S.full
    train = S.train
    out = ROOT / (args.out_dir if args.out_dir is not None else f"outputs/{args.dataset}/negatives")

    full_pos_set = set(zip(full.src_node_ids.tolist(), full.dst_node_ids.tolist()))
    train_pos_set = set(zip(train.src_node_ids.tolist(), train.dst_node_ids.tolist()))

    for split in args.splits:
        d = getattr(S, split)
        fp = positives_fingerprint(d.src_node_ids, d.dst_node_ids, d.node_interact_times, d.edge_ids)
        seed = DEFAULT_SEEDS[split]
        for strategy in args.strategies:
            path = negative_path(out, split, strategy, seed)
            if path.exists():
                print(f"[skip] {path.relative_to(ROOT)} exists")
                continue
            t = time.perf_counter()
            if strategy == "random":
                ns, nd = random_negatives(d.src_node_ids, full.dst_node_ids, seed)
            elif strategy == "historical":
                ns, nd = historical_negatives(
                    d.src_node_ids, d.dst_node_ids, d.node_interact_times,
                    full.src_node_ids, full.dst_node_ids, full.node_interact_times,
                    batch_size=args.historical_batch_size, seed=seed,
                )
            elif strategy == "inductive":
                ns, nd = inductive_negatives(
                    d.src_node_ids, d.dst_node_ids, d.node_interact_times,
                    train.src_node_ids, train.dst_node_ids,
                    full.src_node_ids, full.dst_node_ids, full.node_interact_times,
                    batch_size=args.historical_batch_size, seed=seed,
                )
            else:
                raise ValueError(f"Unsupported strategy: {strategy}")

            ever_real = sum((a, b) in full_pos_set for a, b in zip(ns.tolist(), nd.tolist())) / len(ns)
            unseen_in_train = sum((a, b) not in train_pos_set for a, b in zip(ns.tolist(), nd.tolist())) / len(ns)
            meta = {
                "dataset": args.dataset,
                "split": split,
                "strategy": strategy,
                "seed": seed,
                "n": int(len(ns)),
                "positives_fingerprint": fp,
                "historical_batch_size": args.historical_batch_size if strategy in ("historical", "inductive") else None,
                "fraction_negatives_that_are_real_edges_at_some_time": ever_real,
                "fraction_negatives_unseen_in_train": unseen_in_train,
            }
            save_negatives(path, ns, nd, meta)
            print(
                f"[ok] {path.relative_to(ROOT)}  n={len(ns):,}  "
                f"real-edge={ever_real:.2%}  unseen-in-train={unseen_in_train:.2%}  "
                f"({time.perf_counter() - t:.1f}s)"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
