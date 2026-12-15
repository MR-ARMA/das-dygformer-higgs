#!/usr/bin/env python3
"""Fast, strictly causal CPU baselines: EdgeBank (inf & tw) and Recency/Static Heuristics.

Evaluates all baselines on the exact same held-out test split, fixed binary negative
sets, and fixed K-candidate ranking negative sets used by neural models:
  1. EdgeBank_inf:             1.0 if directed (u -> v) appeared strictly before t, else 0.0
  2. EdgeBank_tw:              1.0 if directed (u -> v) appeared in (t - W, t), else 0.0
  3. Heuristic_Recency:        LogisticRegression on strictly causal pair memory + node roles
  4. Heuristic_Static_Recency: Same causal features + directed static follower indicators
                               (establishes how much of A4's gain comes from static ties alone)

Saves standard `test_report.json` and `train_log.json` under:
    outputs/<dataset>/runs/<run_name>/
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

from higgs.das_memory import (  # noqa: E402
    INTERACTION_TYPES,
    CausalDirectedPairIndex,
    StaticSocialPrior,
    decode_interaction_types,
)
from higgs.eval_protocol import (  # noqa: E402
    DEFAULT_SEEDS,
    historical_negatives,
    load_negatives,
    negative_path,
    pooled_metrics,
    positives_fingerprint,
    random_negatives,
)
from higgs.ranking_metrics import (  # noqa: E402
    compute_ranking_metrics,
    load_ranking_negatives,
    ranking_negative_path,
    select_eval_indices,
)
from higgs.splits import load_higgs_splits  # noqa: E402


DATASET_TYPE_NAMES = {
    "higgs": ("RT", "RE", "MT"),
    "mathoverflow": ("a2q", "c2q", "c2a"),
    "sx-mathoverflow": ("a2q", "c2q", "c2a"),
    "askubuntu": ("a2q", "c2q", "c2a"),
}


def _detect_num_types(dataset: str, edge_ids: np.ndarray, edge_raw_features: np.ndarray) -> tuple[int, tuple[str, ...]]:
    if edge_raw_features.shape[1] >= 3:
        sample = edge_raw_features[edge_ids[: min(2048, len(edge_ids))], :3]
        if np.all(sample.sum(axis=1) > 0.5) and np.all((sample == 0.0) | (sample == 1.0)):
            names = DATASET_TYPE_NAMES.get(dataset.lower(), INTERACTION_TYPES)
            return len(names), names
    return 1, ("ALL",)


def _estimate_tw_hours(train_index: CausalDirectedPairIndex, default_hours: float = 24.0) -> float:
    """Estimate EdgeBank time window W from median repeat duration on train_data (hours)."""
    diffs: list[np.ndarray] = []
    offsets = train_index.offsets
    ev_times = train_index.event_times
    for p in range(len(train_index.unique_keys)):
        s, e = int(offsets[p]), int(offsets[p + 1])
        if e - s >= 2:
            d = np.diff(ev_times[s:e])
            d = d[d > 0]
            if len(d) > 0:
                diffs.append(d)
    if not diffs:
        return float(default_hours)
    all_diffs = np.concatenate(diffs)
    return float(max(np.median(all_diffs) / train_index.time_scale, 0.25))


def _score_distribution(scores: np.ndarray) -> dict[str, float]:
    arr = np.asarray(scores, dtype=np.float64)
    q10, q50, q90 = np.quantile(arr, [0.10, 0.50, 0.90])
    return {
        "mean": float(arr.mean()),
        "std": float(arr.std()),
        "p10": float(q10),
        "p50": float(q50),
        "p90": float(q90),
    }


def _extract_pair_features(
    pair_index: CausalDirectedPairIndex,
    src: np.ndarray,
    dst: np.ndarray,
    ts: np.ndarray,
    static_prior: StaticSocialPrior | None = None,
    precomputed_role_u: np.ndarray | None = None,
    max_events_per_pair: int = 16,
) -> np.ndarray:
    """Build strictly causal 12-D dynamic (+ 3-D optional static) feature matrix."""
    dt_uv, _, mk_uv = pair_index.query_pairs(src, dst, ts, max_events_per_pair=max_events_per_pair)
    dt_vu, _, mk_vu = pair_index.query_pairs(dst, src, ts, max_events_per_pair=max_events_per_pair)

    cnt_uv = np.log1p(mk_uv.sum(axis=1).astype(np.float32))
    cnt_vu = np.log1p(mk_vu.sum(axis=1).astype(np.float32))
    # Most recent interaction is the last valid entry along axis 1.
    has_uv = mk_uv.any(axis=1)
    has_vu = mk_vu.any(axis=1)
    rec_uv = np.zeros(len(src), dtype=np.float32)
    rec_vu = np.zeros(len(src), dtype=np.float32)
    if np.any(has_uv):
        last_idx = mk_uv[has_uv].sum(axis=1) - 1
        dt_last = dt_uv[has_uv, last_idx]
        rec_uv[has_uv] = np.exp(-np.clip(dt_last, 0.0, None) / 24.0)
    if np.any(has_vu):
        last_idx = mk_vu[has_vu].sum(axis=1) - 1
        dt_last = dt_vu[has_vu, last_idx]
        rec_vu[has_vu] = np.exp(-np.clip(dt_last, 0.0, None) / 24.0)

    role_u = (
        precomputed_role_u
        if precomputed_role_u is not None
        else pair_index.query_node_roles(src, ts)
    )
    role_v = pair_index.query_node_roles(dst, ts)

    cols = [
        cnt_uv[:, None],
        rec_uv[:, None],
        cnt_vu[:, None],
        rec_vu[:, None],
        role_u,
        role_v,
    ]
    if static_prior is not None:
        s_uv = static_prior.lookup(src, dst)[:, None]
        s_vu = static_prior.lookup(dst, src)[:, None]
        cols.extend([s_uv, s_vu, s_uv * s_vu])

    return np.concatenate(cols, axis=1).astype(np.float32, copy=False)


class _EdgeBankScorer:
    def __init__(self, full_index: CausalDirectedPairIndex, tw_hours: float | None = None) -> None:
        self.full_index = full_index
        self.tw_hours = tw_hours

    def score_pairs(
        self,
        src: np.ndarray,
        dst: np.ndarray,
        ts: np.ndarray,
        precomputed_role_u: np.ndarray | None = None,
    ) -> np.ndarray:
        del precomputed_role_u
        dt, _, mk = self.full_index.query_pairs(src, dst, ts, max_events_per_pair=1)
        seen = mk[:, 0]
        if self.tw_hours is None:
            return seen.astype(np.float64)
        in_win = seen & (dt[:, 0] <= float(self.tw_hours))
        return in_win.astype(np.float64)


class _HeuristicLogRegScorer:
    def __init__(
        self,
        full_index: CausalDirectedPairIndex,
        scaler: StandardScaler,
        clf: LogisticRegression,
        static_prior: StaticSocialPrior | None = None,
    ) -> None:
        self.full_index = full_index
        self.scaler = scaler
        self.clf = clf
        self.static_prior = static_prior

    def score_pairs(
        self,
        src: np.ndarray,
        dst: np.ndarray,
        ts: np.ndarray,
        precomputed_role_u: np.ndarray | None = None,
    ) -> np.ndarray:
        x = _extract_pair_features(
            self.full_index,
            src,
            dst,
            ts,
            static_prior=self.static_prior,
            precomputed_role_u=precomputed_role_u,
        )
        x_s = self.scaler.transform(x)
        return self.clf.predict_proba(x_s)[:, 1].astype(np.float64)


def _fit_heuristic_logreg(
    train_data: Any,
    full_data: Any,
    train_index: CausalDirectedPairIndex,
    seed: int,
    hist_neg_ratio: float = 0.0,
    static_prior: StaticSocialPrior | None = None,
) -> tuple[StandardScaler, LogisticRegression, dict[str, Any]]:
    t0 = time.perf_counter()
    pos_src = np.asarray(train_data.src_node_ids, dtype=np.int64)
    pos_dst = np.asarray(train_data.dst_node_ids, dtype=np.int64)
    pos_ts = np.asarray(train_data.node_interact_times, dtype=np.float64)

    neg_src_rand, neg_dst_rand = random_negatives(pos_src, train_data.dst_node_ids, seed=seed)
    if hist_neg_ratio > 0.0:
        neg_src_hist, neg_dst_hist = historical_negatives(
            pos_src, pos_dst, pos_ts,
            pos_src, pos_dst, pos_ts,
            batch_size=200,
            seed=seed + 101,
        )
        rng = np.random.RandomState(seed + 202)
        use_hist = rng.random_sample(len(pos_src)) < float(hist_neg_ratio)
        neg_src = np.where(use_hist, neg_src_hist, neg_src_rand)
        neg_dst = np.where(use_hist, neg_dst_hist, neg_dst_rand)
    else:
        neg_src, neg_dst = neg_src_rand, neg_dst_rand

    x_pos = _extract_pair_features(train_index, pos_src, pos_dst, pos_ts, static_prior=static_prior)
    x_neg = _extract_pair_features(train_index, neg_src, neg_dst, pos_ts, static_prior=static_prior)
    x_all = np.vstack([x_pos, x_neg])
    y_all = np.concatenate([np.ones(len(x_pos), dtype=np.int64), np.zeros(len(x_neg), dtype=np.int64)])

    scaler = StandardScaler()
    x_scaled = scaler.fit_transform(x_all)
    clf = LogisticRegression(max_iter=500, C=1.0, random_state=seed)
    clf.fit(x_scaled, y_all)

    feat_names = [
        "log1p_cnt_uv", "recency_uv", "log1p_cnt_vu", "recency_vu",
        "u_log_out", "u_log_in", "u_asym", "u_recency",
        "v_log_out", "v_log_in", "v_asym", "v_recency",
    ]
    if static_prior is not None:
        feat_names.extend(["static_uv", "static_vu", "static_mutual"])

    fit_info = {
        "train_events": int(len(pos_src)),
        "train_hist_neg_ratio": float(hist_neg_ratio),
        "fit_seconds": float(time.perf_counter() - t0),
        "intercept": float(clf.intercept_[0]),
        "coefficients": {name: float(w) for name, w in zip(feat_names, clf.coef_[0].tolist())},
    }
    return scaler, clf, fit_info


def _evaluate_model(
    scorer: Any,
    model_label: str,
    run_name: str,
    dataset: str,
    seed: int,
    splits: Any,
    full_index: CausalDirectedPairIndex,
    neg_dir: Path,
    strategies: list[str],
    ranking_k: int,
    ranking_max_events: int,
    type_names: tuple[str, ...],
    extra_meta: dict[str, Any],
) -> dict[str, Any]:
    t0 = time.perf_counter()
    test = splits.test
    test_src = np.asarray(test.src_node_ids, dtype=np.int64)
    test_dst = np.asarray(test.dst_node_ids, dtype=np.int64)
    test_ts = np.asarray(test.node_interact_times, dtype=np.float64)
    test_eids = np.asarray(test.edge_ids, dtype=np.int64)
    new_mask = np.asarray(splits.test_new_node_mask, dtype=np.bool_)
    trans_mask = ~new_mask

    fp = positives_fingerprint(test_src, test_dst, test_ts, test_eids)
    num_types = len(type_names)
    test_types = decode_interaction_types(test_eids, splits.edge_features, num_types=num_types)

    # Warm vs. Cold pair mask (whether (u -> v) ever occurred strictly before t).
    _, _, warm_mk = full_index.query_pairs(test_src, test_dst, test_ts, max_events_per_pair=1)
    warm_mask = warm_mk[:, 0]
    cold_mask = ~warm_mask

    # Score positives once and reuse across all negative strategies.
    pos_scores_all = scorer.score_pairs(test_src, test_dst, test_ts)

    # Precompute ranking query subset and its source roles once.
    rank_idx = select_eval_indices(len(test_src), ranking_max_events)
    r_src = test_src[rank_idx]
    r_ts = test_ts[rank_idx]
    r_pos_scores = pos_scores_all[rank_idx]
    r_new_mask = new_mask[rank_idx]
    r_trans_mask = ~r_new_mask
    r_role_u_cached = (
        full_index.query_node_roles(r_src, r_ts)
        if isinstance(scorer, _HeuristicLogRegScorer)
        else None
    )

    neg_seed = DEFAULT_SEEDS["test"]
    results_by_strategy: dict[str, Any] = {}

    for strat in strategies:
        bin_path = negative_path(neg_dir, "test", strat, neg_seed)
        if not bin_path.is_file():
            print(f"  [skip] missing binary negatives for strategy={strat}: {bin_path.name}")
            continue
        neg_set = load_negatives(bin_path, fp)
        neg_scores_all = scorer.score_pairs(neg_set.neg_src, neg_set.neg_dst, test_ts)

        strat_entry: dict[str, Any] = {
            "all": pooled_metrics(pos_scores_all, neg_scores_all),
            "transductive": pooled_metrics(pos_scores_all[trans_mask], neg_scores_all[trans_mask]),
            "new_node": pooled_metrics(pos_scores_all[new_mask], neg_scores_all[new_mask]),
            "score_distribution": {
                "pos": _score_distribution(pos_scores_all),
                "neg": _score_distribution(neg_scores_all),
            },
            "by_pair_warmth": {},
            "by_interaction_type": {},
        }
        if np.any(warm_mask):
            strat_entry["by_pair_warmth"]["warm"] = pooled_metrics(
                pos_scores_all[warm_mask], neg_scores_all[warm_mask]
            )
        if np.any(cold_mask):
            strat_entry["by_pair_warmth"]["cold"] = pooled_metrics(
                pos_scores_all[cold_mask], neg_scores_all[cold_mask]
            )
        for r_id, t_name in enumerate(type_names):
            m_r = test_types == r_id
            if np.any(m_r):
                strat_entry["by_interaction_type"][t_name] = pooled_metrics(
                    pos_scores_all[m_r], neg_scores_all[m_r]
                )

        # Ranking evaluation (K candidates per query) if fixed ranking file exists.
        rank_path = ranking_negative_path(neg_dir, "test", strat, ranking_k, neg_seed)
        if rank_path.is_file():
            r_neg = load_ranking_negatives(rank_path, fp)
            r_neg_dst = r_neg.neg_dst[rank_idx]  # (Q, K)
            q_cnt, k_cnt = r_neg_dst.shape
            flat_src = np.repeat(r_src, k_cnt)
            flat_dst = r_neg_dst.reshape(-1)
            flat_ts = np.repeat(r_ts, k_cnt)
            flat_role_u = (
                np.repeat(r_role_u_cached, k_cnt, axis=0)
                if r_role_u_cached is not None
                else None
            )
            flat_neg_scores = scorer.score_pairs(
                flat_src, flat_dst, flat_ts, precomputed_role_u=flat_role_u
            )
            r_neg_scores = flat_neg_scores.reshape(q_cnt, k_cnt)

            strat_entry["ranking"] = {
                "all": compute_ranking_metrics(r_pos_scores, r_neg_scores),
                "transductive": compute_ranking_metrics(
                    r_pos_scores[r_trans_mask], r_neg_scores[r_trans_mask]
                ),
                "new_node": compute_ranking_metrics(
                    r_pos_scores[r_new_mask], r_neg_scores[r_new_mask]
                ),
            }

        results_by_strategy[strat] = strat_entry

    elapsed = float(time.perf_counter() - t0)
    report: dict[str, Any] = {
        "run_name": run_name,
        "model": model_label,
        "dataset": dataset,
        "seed": int(seed),
        "device": "cpu",
        "test_events": int(len(test_src)),
        "transductive_events": int(trans_mask.sum()),
        "new_node_events": int(new_mask.sum()),
        "warm_pair_events": int(warm_mask.sum()),
        "cold_pair_events": int(cold_mask.sum()),
        "elapsed_seconds": elapsed,
        "strategies": results_by_strategy,
        **extra_meta,
    }
    return report


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset", default="higgs")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument(
        "--models",
        nargs="+",
        default=["edgebank_inf", "edgebank_tw", "heuristic_recency", "heuristic_static_recency"],
        choices=["edgebank_inf", "edgebank_tw", "heuristic_recency", "heuristic_static_recency"],
    )
    p.add_argument("--strategies", nargs="+", default=["random", "historical", "inductive"])
    p.add_argument("--ranking-k", type=int, default=50)
    p.add_argument("--ranking-max-events", type=int, default=10000)
    p.add_argument("--tw-hours", default="auto", help="Window hours for EdgeBank_tw ('auto' or float).")
    p.add_argument("--train-hist-neg-ratio", type=float, default=0.0)
    p.add_argument(
        "--static-prior-mode",
        default="snapshot",
        choices=["snapshot", "prewindow", "none"],
    )
    p.add_argument("--static-keep-ratio", type=float, default=1.0)
    p.add_argument("--prewindow-fraction", type=float, default=0.2)
    p.add_argument("--force", action="store_true")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    neg_dir = ROOT / "outputs" / args.dataset / "negatives"
    runs_dir = ROOT / "outputs" / args.dataset / "runs"
    runs_dir.mkdir(parents=True, exist_ok=True)

    print(f"[setup] Loading dataset splits for {args.dataset}...")
    splits = load_higgs_splits(dataset_name=args.dataset)
    num_types, type_names = _detect_num_types(args.dataset, splits.full.edge_ids, splits.edge_features)

    print(f"[setup] Building strictly causal indices (num_types={num_types}: {type_names})...")
    train_index = CausalDirectedPairIndex.from_data(splits.train, splits.edge_features, num_types=num_types)
    full_index = CausalDirectedPairIndex.from_data(splits.full, splits.edge_features, num_types=num_types)

    # Optional static social prior for heuristic_static_recency.
    static_prior: StaticSocialPrior | None = None
    if "heuristic_static_recency" in args.models and args.static_prior_mode != "none":
        if args.static_prior_mode == "prewindow":
            static_prior = StaticSocialPrior.from_prewindow(
                splits.train, fraction=args.prewindow_fraction
            )
            print(f"[setup] Built pre-window static prior: {static_prior.num_edges:,} edges")
        else:
            sp_path = ROOT / "processed_data" / args.dataset / "static_social_keys.npy"
            if sp_path.is_file():
                static_prior = StaticSocialPrior.from_npy(sp_path)
                if args.static_keep_ratio < 1.0:
                    static_prior = static_prior.subsample(args.static_keep_ratio, seed=args.seed)
                print(
                    f"[setup] Loaded static prior ({static_prior.source_desc}): "
                    f"{static_prior.num_edges:,} edges"
                )
            else:
                print(f"[warn] Static prior file not found ({sp_path}); skipping heuristic_static_recency.")

    tw_hours = (
        _estimate_tw_hours(train_index)
        if str(args.tw_hours).lower() == "auto"
        else float(args.tw_hours)
    )
    print(f"[setup] EdgeBank_tw window W = {tw_hours:.2f} hours")

    suffix = ""
    if args.static_prior_mode == "prewindow":
        suffix = f"_prewin{int(args.prewindow_fraction * 100)}"
    elif args.static_keep_ratio < 1.0:
        suffix = f"_keep{int(args.static_keep_ratio * 100)}"

    model_specs = [
        ("edgebank_inf", "EdgeBank_inf", f"edgebank_inf_seed{args.seed}"),
        ("edgebank_tw", "EdgeBank_tw", f"edgebank_tw_seed{args.seed}"),
        ("heuristic_recency", "Heuristic_Recency", f"heuristic_recency_seed{args.seed}"),
        (
            "heuristic_static_recency",
            "Heuristic_Static_Recency",
            f"heuristic_static_recency{suffix}_seed{args.seed}",
        ),
    ]

    summary_rows: list[str] = []
    for key, label, run_name in model_specs:
        if key not in args.models:
            continue
        if key == "heuristic_static_recency" and static_prior is None:
            continue

        out_dir = runs_dir / run_name
        rep_path = out_dir / "test_report.json"
        if rep_path.is_file() and not args.force:
            print(f"[skip] {run_name} already exists (pass --force to recompute).")
            continue
        out_dir.mkdir(parents=True, exist_ok=True)

        print(f"\n>>> Running {run_name} ({label})...")
        extra_meta: dict[str, Any] = {}
        if key == "edgebank_inf":
            scorer: Any = _EdgeBankScorer(full_index, tw_hours=None)
            extra_meta["edgebank_window_hours"] = None
        elif key == "edgebank_tw":
            scorer = _EdgeBankScorer(full_index, tw_hours=tw_hours)
            extra_meta["edgebank_window_hours"] = float(tw_hours)
        elif key == "heuristic_recency":
            scaler, clf, fit_info = _fit_heuristic_logreg(
                splits.train, splits.full, train_index,
                seed=args.seed, hist_neg_ratio=args.train_hist_neg_ratio, static_prior=None,
            )
            scorer = _HeuristicLogRegScorer(full_index, scaler, clf, static_prior=None)
            extra_meta["heuristic_fit"] = fit_info
        else:
            scaler, clf, fit_info = _fit_heuristic_logreg(
                splits.train, splits.full, train_index,
                seed=args.seed, hist_neg_ratio=args.train_hist_neg_ratio, static_prior=static_prior,
            )
            scorer = _HeuristicLogRegScorer(full_index, scaler, clf, static_prior=static_prior)
            extra_meta["heuristic_fit"] = fit_info
            extra_meta["static_prior_source"] = static_prior.source_desc
            extra_meta["static_prior_num_edges"] = static_prior.num_edges

        report = _evaluate_model(
            scorer=scorer,
            model_label=label,
            run_name=run_name,
            dataset=args.dataset,
            seed=args.seed,
            splits=splits,
            full_index=full_index,
            neg_dir=neg_dir,
            strategies=list(args.strategies),
            ranking_k=args.ranking_k,
            ranking_max_events=args.ranking_max_events,
            type_names=type_names,
            extra_meta=extra_meta,
        )

        rep_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        train_log = {
            "run_name": run_name,
            "model": label,
            "dataset": args.dataset,
            "seed": int(args.seed),
            "finished": True,
            "cpu_baseline": True,
            "elapsed_seconds": report["elapsed_seconds"],
        }
        (out_dir / "train_log.json").write_text(json.dumps(train_log, indent=2) + "\n", encoding="utf-8")

        r_str = ""
        for strat in ("random", "historical"):
            if strat in report["strategies"]:
                s_all = report["strategies"][strat]["all"]
                r_mrr = report["strategies"][strat].get("ranking", {}).get("all", {}).get("mrr")
                mrr_txt = f" MRR={r_mrr*100:5.2f}" if r_mrr is not None else ""
                r_str += f" | {strat}: AP={s_all['average_precision']*100:5.2f} AUC={s_all['roc_auc']*100:5.2f}{mrr_txt}"
        line = f"  [done] {run_name:<34} ({report['elapsed_seconds']:4.1f}s){r_str}"
        print(line)
        summary_rows.append(line)

    if summary_rows:
        print("\n" + "=" * 95)
        print("CPU BASELINES SUMMARY")
        print("=" * 95)
        for row in summary_rows:
            print(row)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
