#!/usr/bin/env python3
"""Generate fixed K-negative ranking candidate sets for MRR and Hits@10 (run once per dataset).

    python scripts/make_ranking_negatives.py --num-negatives 50
    python scripts/make_ranking_negatives.py --dataset mathoverflow --num-negatives 50

Outputs under outputs/<dataset>/negatives/:
    test_ranking_random_K50_seed2.npz
    test_ranking_historical_K50_seed2.npz
    test_ranking_inductive_K50_seed2.npz

Existing files are never overwritten. Generating candidate pools does not
evaluate any model on the test split.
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

from higgs.eval_protocol import DEFAULT_SEEDS, STRATEGIES, positives_fingerprint  # noqa: E402
from higgs.ranking_metrics import (  # noqa: E402
    generate_historical_ranking_negatives,
    generate_inductive_ranking_negatives,
    generate_random_ranking_negatives,
    ranking_negative_path,
    save_ranking_negatives,
)
from higgs.splits import load_higgs_splits  # noqa: E402


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset", default="higgs")
    p.add_argument("--splits", nargs="+", default=["test"], choices=["val", "test"])
    p.add_argument("--strategies", nargs="+", default=list(STRATEGIES), choices=STRATEGIES)
    p.add_argument(
        "--num-negatives",
        type=int,
        default=50,
        help="Number of fixed negative candidates per positive query (default: 50 -> 51 candidates).",
    )
    p.add_argument("--out-dir", default=None, help="defaults to outputs/<dataset>/negatives")
    args = p.parse_args()

    if args.num_negatives < 10:
        raise SystemExit("--num-negatives must be >= 10 so Hits@10 is well-defined.")

    S = load_higgs_splits(args.dataset)
    full = S.full
    train = S.train
    out_dir = ROOT / (args.out_dir if args.out_dir is not None else f"outputs/{args.dataset}/negatives")

    for split in args.splits:
        d = getattr(S, split)
        fp = positives_fingerprint(d.src_node_ids, d.dst_node_ids, d.node_interact_times, d.edge_ids)
        seed = DEFAULT_SEEDS[split]
        for strategy in args.strategies:
            path = ranking_negative_path(out_dir, split, strategy, args.num_negatives, seed)
            if path.exists():
                print(f"[skip] {path.relative_to(ROOT)} exists")
                continue
            t0 = time.perf_counter()
            if strategy == "random":
                neg_dst = generate_random_ranking_negatives(
                    d.src_node_ids, d.dst_node_ids, full.dst_node_ids,
                    num_negatives=args.num_negatives, seed=seed + 100,
                )
            elif strategy == "historical":
                neg_dst = generate_historical_ranking_negatives(
                    d.src_node_ids, d.dst_node_ids, d.node_interact_times,
                    full.src_node_ids, full.dst_node_ids, full.node_interact_times,
                    num_negatives=args.num_negatives, seed=seed + 100,
                )
            elif strategy == "inductive":
                neg_dst = generate_inductive_ranking_negatives(
                    d.src_node_ids, d.dst_node_ids, d.node_interact_times,
                    train.src_node_ids, train.dst_node_ids,
                    full.src_node_ids, full.dst_node_ids, full.node_interact_times,
                    num_negatives=args.num_negatives, seed=seed + 100,
                )
            else:
                raise ValueError(f"Unsupported strategy: {strategy}")

            meta = {
                "dataset": args.dataset,
                "split": split,
                "strategy": strategy,
                "num_negatives": int(args.num_negatives),
                "seed": int(seed),
                "n": int(len(d.src_node_ids)),
                "positives_fingerprint": fp,
            }
            save_ranking_negatives(path, neg_dst, meta)
            print(
                f"[ok] {path.relative_to(ROOT)}  shape={neg_dst.shape}  "
                f"({time.perf_counter() - t0:.1f}s)"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
