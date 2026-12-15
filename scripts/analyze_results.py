#!/usr/bin/env python3
"""Aggregate multi-seed, multi-dataset temporal link prediction results and generate paper artifacts.

Supports v1 and v2 neural reports (`train_higgs.py`) as well as CPU baselines
(`run_edgebank_and_heuristics.py`) across Random, Historical, and Inductive protocols.

Usage examples:
    python scripts/analyze_results.py --dataset higgs
    python scripts/analyze_results.py --dataset higgs --runs-dir outputs/higgs/runs_v2 --out-dir outputs/higgs/analysis_v2 --fig-dir figures/higgs_v2
    python scripts/analyze_results.py --dataset mathoverflow --runs-dir outputs/mathoverflow/runs_v2
    python scripts/analyze_results.py --dataset uci --runs-dir outputs/uci/runs_v2
"""
from __future__ import annotations

import argparse
import json
import math
import os
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]

# Published DyGLib reference benchmarks (Yu et al., NeurIPS 2023).
PAPER_BENCHMARKS = {
    "Reddit (Random NSS, Transductive AP)": {
        "DyGFormer": (99.22, 0.01),
        "TGN": (98.63, 0.06),
        "GraphMixer": (97.31, 0.01),
    },
    "LastFM (Random NSS, Transductive AP)": {
        "DyGFormer": (92.45, None),
    },
    "UCI (Random NSS, Transductive AP)": {
        "DyGFormer": (95.79, 0.17),
        "TGN": (92.34, 1.04),
        "GraphMixer": (93.25, 0.57),
    },
}

STRATEGIES = ("random", "historical", "inductive")

DISPLAY_ORDER = [
    ("EdgeBank_inf", "EdgeBank (inf)"),
    ("EdgeBank_tw", "EdgeBank (tw)"),
    ("Heuristic_Recency", "Heuristic (Causal Recency+Role)"),
    ("StaticGAT", "Static GAT (Lower Bound)"),
    ("GraphMixer", "GraphMixer"),
    ("TGN", "TGN"),
    ("DyGFormer", "DyGFormer (A1: γ=0)"),
    ("DASDyGFormer:untyped", "DAS-DyGFormer (A2: Untyped)"),
    ("DASDyGFormer:no_decay", "DAS-DyGFormer (A3: No Decay)"),
    ("DASDyGFormer:full", "DAS-DyGFormer (Full)"),
    ("Heuristic_Static_Recency", "Heuristic (+Static Prior)"),
    ("GraphMixer:static_prior", "GraphMixer (+Static Prior)"),
    ("DyGFormer:static_prior", "DyGFormer (+Static Prior)"),
    ("DASDyGFormer:static_prior", "DAS-DyGFormer (A4: +Static Prior)"),
    ("DASDyGFormer:static_prior:keep50", "DAS-DyGFormer (A4, 50% Static)"),
    ("DASDyGFormer:static_prior:keep20", "DAS-DyGFormer (A4, 20% Static)"),
    ("DASDyGFormer:static_prior:prewin20", "DAS-DyGFormer (A4, Pre-Window 20%)"),
    ("DyGFormer:static_prior:keep50", "DyGFormer (+Static, 50%)"),
    ("DyGFormer:static_prior:keep20", "DyGFormer (+Static, 20%)"),
    ("DyGFormer:static_prior:prewin20", "DyGFormer (+Static, Pre-Window 20%)"),
]


def _extract_static_variant_suffix(meta: dict[str, Any], run_name: str) -> str:
    lower = run_name.lower()
    src = str(meta.get("static_prior_source") or "").lower()
    if "prewin" in lower or "prewindow" in src:
        for tag in ("prewin10", "prewin20", "prewin30", "prewin50"):
            if tag in lower:
                return f":{tag}"
        return ":prewin20"
    for pct in (80, 50, 20, 10):
        if f"keep{pct}" in lower or f"keep=0.{pct}" in src:
            return f":keep{pct}"
    return ""


def canonical_group(meta: dict[str, Any], run_name: str) -> str:
    cfg = meta.get("config", {})
    model = meta.get("model") or cfg.get("model")
    das_mode = meta.get("das_mode") or cfg.get("das_mode")
    use_sp = bool(meta.get("use_static_prior") or cfg.get("use_static_prior"))
    suffix = _extract_static_variant_suffix(meta, run_name)

    if model in ("EdgeBank_inf", "EdgeBank_tw", "Heuristic_Recency", "Heuristic_Static_Recency"):
        return f"{model}{suffix}" if model == "Heuristic_Static_Recency" else str(model)
    if model == "DASDyGFormer":
        mode = das_mode or "full"
        if mode == "static_prior":
            return f"DASDyGFormer:static_prior{suffix}"
        return f"DASDyGFormer:{mode}"
    if model in ("DyGFormer", "GraphMixer") and (use_sp or "static_prior" in run_name.lower()):
        return f"{model}:static_prior{suffix}"
    if model:
        return str(model)

    lower = run_name.lower()
    if "edgebank_inf" in lower:
        return "EdgeBank_inf"
    if "edgebank_tw" in lower:
        return "EdgeBank_tw"
    if "heuristic_static" in lower:
        return f"Heuristic_Static_Recency{suffix}"
    if "heuristic_recency" in lower:
        return "Heuristic_Recency"
    if "dasdygformer" in lower:
        for mode in ("untyped", "no_decay", "static_prior"):
            if mode in lower:
                return f"DASDyGFormer:{mode}{suffix if mode == 'static_prior' else ''}"
        return "DASDyGFormer:full"
    if "dygformer" in lower:
        return f"DyGFormer:static_prior{suffix}" if "static_prior" in lower else "DyGFormer"
    if "graphmixer" in lower:
        return f"GraphMixer:static_prior{suffix}" if "static_prior" in lower else "GraphMixer"
    if "tgn" in lower:
        return "TGN"
    if "staticgat" in lower:
        return "StaticGAT"
    return run_name


def _ordered_groups(available: set[str]) -> list[tuple[str, str]]:
    known = [(k, lbl) for k, lbl in DISPLAY_ORDER if k in available]
    known_keys = {k for k, _ in known}
    extras = [(k, k) for k in sorted(available - known_keys)]
    return known + extras


def fmt_mean_std(vals: list[float], pct: bool = True, digits: int = 2) -> str:
    if not vals:
        return "—"
    arr = np.asarray(vals, dtype=np.float64) * (100.0 if pct else 1.0)
    if len(arr) == 1:
        return f"{arr[0]:.{digits}f}"
    return f"{arr.mean():.{digits}f} ± {arr.std(ddof=1):.{digits}f}"


def fmt_latex_mean_std(vals: list[float], pct: bool = True, digits: int = 2) -> str:
    if not vals:
        return "--"
    arr = np.asarray(vals, dtype=np.float64) * (100.0 if pct else 1.0)
    if len(arr) == 1:
        return f"{arr[0]:.{digits}f}"
    return f"{arr.mean():.{digits}f} $\\pm$ {arr.std(ddof=1):.{digits}f}"


def _binary_strat_node(report: dict[str, Any], strategy: str) -> dict[str, Any]:
    """Normalize binary strategy dict across neural (`results`) and CPU (`strategies`) reports."""
    if "results" in report and strategy in report["results"]:
        return report["results"][strategy]
    if "strategies" in report and strategy in report["strategies"]:
        return report["strategies"][strategy]
    return {}


def _ranking_strat_node(report: dict[str, Any], strategy: str) -> dict[str, Any]:
    """Normalize ranking strategy dict across neural (`ranking_results`) and CPU (`strategies.*.ranking`)."""
    if "ranking_results" in report and strategy in report["ranking_results"]:
        return report["ranking_results"][strategy]
    if "strategies" in report and strategy in report["strategies"]:
        return report["strategies"][strategy].get("ranking", {})
    return {}


def _get_seed(report: dict[str, Any]) -> int:
    if report.get("seed") is not None:
        return int(report["seed"])
    cfg_seed = report.get("config", {}).get("seed")
    return int(cfg_seed) if cfg_seed is not None else -1


def collect_runs(
    runs_dir: Path,
    include_prefix: str | None = None,
) -> tuple[dict[str, list[dict]], dict[str, list[dict]]]:
    train_logs: dict[str, list[dict]] = defaultdict(list)
    test_reports: dict[str, list[dict]] = defaultdict(list)

    if not runs_dir.is_dir():
        return train_logs, test_reports

    for sub in sorted(runs_dir.iterdir()):
        if not sub.is_dir() or "smoke" in sub.name.lower():
            continue
        if include_prefix and not sub.name.startswith(include_prefix):
            continue
        # Ignore legacy duplicate debug run if canonical run exists alongside it.
        if sub.name == "dygformer_seed0_v2" and (runs_dir / "dygformer_seed0").is_dir():
            continue

        tlog = sub / "train_log.json"
        trep = sub / "test_report.json"
        if tlog.is_file():
            data = json.loads(tlog.read_text(encoding="utf-8"))
            grp = canonical_group(data, sub.name)
            train_logs[grp].append(data)
        if trep.is_file():
            data = json.loads(trep.read_text(encoding="utf-8"))
            grp = canonical_group(data, sub.name)
            test_reports[grp].append(data)

    # Sort each group deterministically by seed.
    for d in (train_logs, test_reports):
        for grp in d:
            d[grp].sort(key=_get_seed)

    return train_logs, test_reports


def extract_metric_by_seed(
    reports: list[dict],
    strategy: str,
    subset: str,
    metric: str,
    ranking: bool = False,
) -> dict[int, float]:
    out: dict[int, float] = {}
    for idx, r in enumerate(reports):
        s_node = _ranking_strat_node(r, strategy) if ranking else _binary_strat_node(r, strategy)
        sub_node = s_node.get(subset) or {}
        val = sub_node.get(metric)
        if val is not None and not math.isnan(float(val)):
            seed = _get_seed(r)
            key = seed if seed not in out else (seed * 100 + idx)
            out[key] = float(val)
    return out


def extract_nested_metric_series(
    reports: list[dict],
    strategy: str,
    group_key: str,
    sub_key: str,
    metric: str,
    ranking: bool = False,
) -> list[float]:
    vals: list[float] = []
    for r in reports:
        s_node = _ranking_strat_node(r, strategy) if ranking else _binary_strat_node(r, strategy)
        val = (s_node.get(group_key) or {}).get(sub_key, {}).get(metric)
        if val is not None and not math.isnan(float(val)):
            vals.append(float(val))
    return vals


def paired_significance(
    base_by_seed: dict[int, float],
    cand_by_seed: dict[int, float],
) -> dict[str, Any]:
    """Compute mean delta (pp), paired t-test p-value, and Wilcoxon p-value over matched seeds."""
    shared = sorted(set(base_by_seed.keys()) & set(cand_by_seed.keys()))
    if not shared:
        if base_by_seed and cand_by_seed:
            diff_pp = (float(np.mean(list(cand_by_seed.values()))) - float(np.mean(list(base_by_seed.values())))) * 100.0
            return {"n_paired": 0, "delta_pp": diff_pp, "t_pval": None, "wilcoxon_pval": None}
        return {"n_paired": 0, "delta_pp": None, "t_pval": None, "wilcoxon_pval": None}

    b = np.asarray([base_by_seed[s] for s in shared], dtype=np.float64)
    c = np.asarray([cand_by_seed[s] for s in shared], dtype=np.float64)
    diffs = (c - b) * 100.0
    delta_pp = float(diffs.mean())

    t_pval: float | None = None
    w_pval: float | None = None
    if len(shared) >= 2:
        try:
            from scipy import stats  # type: ignore

            if np.allclose(diffs, 0.0):
                t_pval = 1.0
            else:
                res_t = stats.ttest_rel(c, b)
                if math.isfinite(float(res_t.pvalue)):
                    t_pval = float(res_t.pvalue)
            if len(shared) >= 3 and not np.allclose(diffs, 0.0):
                res_w = stats.wilcoxon(c, b, zero_method="wilcox", alternative="two-sided")
                if math.isfinite(float(res_w.pvalue)):
                    w_pval = float(res_w.pvalue)
        except Exception:
            pass

    return {
        "n_paired": int(len(shared)),
        "delta_pp": delta_pp,
        "delta_std_pp": (float(diffs.std(ddof=1)) if len(shared) > 1 else None),
        "t_pval": t_pval,
        "wilcoxon_pval": w_pval,
    }


def _fmt_pval(p: float | None) -> str:
    if p is None:
        return "—"
    if p < 0.001:
        return "<0.001***"
    if p < 0.01:
        return f"{p:.3f}**"
    if p < 0.05:
        return f"{p:.3f}*"
    return f"{p:.3f}"


def _detect_channels(test_reports: dict[str, list[dict]]) -> list[str]:
    found: list[str] = []
    for reps in test_reports.values():
        for r in reps:
            for strat in STRATEGIES:
                by_t = _binary_strat_node(r, strat).get("by_interaction_type") or {}
                for k in by_t:
                    if k not in found:
                        found.append(k)
    return found


def build_summary_tables(
    dataset: str,
    test_reports: dict[str, list[dict]],
    train_logs: dict[str, list[dict]],
) -> tuple[str, str, dict[str, Any]]:
    ordered = _ordered_groups(set(test_reports.keys()))
    channels = _detect_channels(test_reports)

    agg: dict[str, Any] = {
        "dataset": dataset,
        "models": {},
        "channels": channels,
        "paper_comparison": PAPER_BENCHMARKS,
        "das_learned_params": {},
        "attention_diagnostics": {},
        "significance_tests": {},
    }

    for key, label in ordered:
        reps = test_reports.get(key, [])
        if not reps:
            continue
        entry: dict[str, Any] = {
            "label": label,
            "num_seeds": len(reps),
            "seeds": [_get_seed(r) for r in reps],
        }
        for strat in STRATEGIES:
            entry[strat] = {}
            for subset in ("all", "transductive", "new_node"):
                ap_map = extract_metric_by_seed(reps, strat, subset, "average_precision", ranking=False)
                auc_map = extract_metric_by_seed(reps, strat, subset, "roc_auc", ranking=False)
                mrr_map = extract_metric_by_seed(reps, strat, subset, "mrr", ranking=True)
                h10_map = extract_metric_by_seed(reps, strat, subset, "hits@10", ranking=True)
                entry[strat][subset] = {
                    "ap": list(ap_map.values()),
                    "auc": list(auc_map.values()),
                    "mrr": list(mrr_map.values()),
                    "hits@10": list(h10_map.values()),
                    "ap_by_seed": ap_map,
                    "auc_by_seed": auc_map,
                    "mrr_by_seed": mrr_map,
                    "hits@10_by_seed": h10_map,
                }

            # Warm/Cold & per-channel stratification
            entry[strat]["warm_ap"] = extract_nested_metric_series(reps, strat, "by_pair_warmth", "warm", "average_precision")
            entry[strat]["cold_ap"] = extract_nested_metric_series(reps, strat, "by_pair_warmth", "cold", "average_precision")
            entry[strat]["warm_mrr"] = extract_nested_metric_series(reps, strat, "by_pair_warmth", "warm", "mrr", ranking=True)
            entry[strat]["cold_mrr"] = extract_nested_metric_series(reps, strat, "by_pair_warmth", "cold", "mrr", ranking=True)
            entry[strat]["by_channel_ap"] = {
                ch: extract_nested_metric_series(reps, strat, "by_interaction_type", ch, "average_precision")
                for ch in channels
            }
            entry[strat]["by_channel_mrr"] = {
                ch: extract_nested_metric_series(reps, strat, "by_interaction_type", ch, "mrr", ranking=True)
                for ch in channels
            }

            # Calibration / Logit distribution audit
            inv_rates, pos_lm, neg_lm, margins = [], [], [], []
            for r in reps:
                sd = _binary_strat_node(r, strat).get("score_distribution") or {}
                if sd.get("paired_inversion_rate") is not None:
                    inv_rates.append(float(sd["paired_inversion_rate"]))
                if isinstance(sd.get("pos_logit"), dict) and sd["pos_logit"].get("mean") is not None:
                    pos_lm.append(float(sd["pos_logit"]["mean"]))
                if isinstance(sd.get("neg_logit"), dict) and sd["neg_logit"].get("mean") is not None:
                    neg_lm.append(float(sd["neg_logit"]["mean"]))
                if sd.get("logit_margin_mean") is not None:
                    margins.append(float(sd["logit_margin_mean"]))
            entry[strat]["calibration"] = {
                "paired_inversion_rate": inv_rates,
                "pos_logit_mean": pos_lm,
                "neg_logit_mean": neg_lm,
                "logit_margin_mean": margins,
            }

        # Efficiency aggregation
        eff_params, eff_ep_sec, eff_lat, eff_vram = [], [], [], []
        for r in reps:
            eff = r.get("efficiency") or {}
            if eff.get("trainable_parameters") is not None:
                eff_params.append(float(eff["trainable_parameters"]))
            if eff.get("mean_epoch_seconds") is not None:
                eff_ep_sec.append(float(eff["mean_epoch_seconds"]))
            if eff.get("peak_train_vram_gib") is not None:
                eff_vram.append(float(eff["peak_train_vram_gib"]))
            lat = (eff.get("inference_latency") or {}).get("ms_per_512_pairs")
            if lat is not None:
                eff_lat.append(float(lat))
        # Fallback to train_log if efficiency not inside v1 test_report
        if not eff_ep_sec and key in train_logs:
            for lg in train_logs[key]:
                if lg.get("trainable_parameters") is not None and not eff_params:
                    eff_params.append(float(lg["trainable_parameters"]))
                eps = lg.get("epochs") or []
                if eps:
                    secs = [e["train_seconds"] for e in eps if e.get("train_seconds") is not None]
                    if secs:
                        eff_ep_sec.append(float(np.mean(secs)))
                    vrs = [e["peak_vram_gib"] for e in eps if e.get("peak_vram_gib") is not None]
                    if vrs and not eff_vram:
                        eff_vram.append(float(max(vrs)))
        entry["efficiency"] = {
            "trainable_parameters": eff_params,
            "mean_epoch_seconds": eff_ep_sec,
            "ms_per_512_pairs": eff_lat,
            "peak_train_vram_gib": eff_vram,
        }

        agg["models"][key] = entry

        das_list = [r["das_params"] for r in reps if "das_params" in r]
        if das_list:
            agg["das_learned_params"][key] = das_list
        diag_list = [r["attention_diagnostics"] for r in reps if "attention_diagnostics" in r]
        if diag_list:
            agg["attention_diagnostics"][key] = diag_list

    # ----------------------------------------------------------------------- #
    # Markdown Report
    # ----------------------------------------------------------------------- #
    ds_title = dataset.upper() if dataset == "uci" else dataset.capitalize()
    md: list[str] = [f"# DAS-DyGFormer on {ds_title} — Aggregated Experimental Results\n"]

    strat_titles = [
        ("random", "Random Negative Sampling"),
        ("historical", "Historical Negative Sampling"),
        ("inductive", "Inductive Negative Sampling"),
    ]
    active_strats = [
        (s, t) for s, t in strat_titles
        if any(agg["models"][k][s]["all"]["ap"] for k in agg["models"])
    ]

    for strat, strat_title in active_strats:
        md.append(f"## Test Performance — {strat_title} (% Mean ± Std)\n")
        md.append("| Model | Seeds | All AP | Trans. AP | New-Node AP | All AUC | All MRR | All Hits@10 |")
        md.append("|---|---:|---:|---:|---:|---:|---:|---:|")
        for key, label in ordered:
            if key not in agg["models"]:
                continue
            m = agg["models"][key]
            s = m[strat]
            if not s["all"]["ap"]:
                continue
            md.append(
                f"| {label} | {m['num_seeds']} | "
                f"{fmt_mean_std(s['all']['ap'])} | "
                f"{fmt_mean_std(s['transductive']['ap'])} | "
                f"{fmt_mean_std(s['new_node']['ap'])} | "
                f"{fmt_mean_std(s['all']['auc'])} | "
                f"{fmt_mean_std(s['all']['mrr'])} | "
                f"{fmt_mean_std(s['all']['hits@10'])} |"
            )
        md.append("")

    # Paired Statistical Significance Comparisons
    comparisons = [
        ("DAS_vs_DyGFormer", "DyGFormer", "DASDyGFormer:full",
         "DAS-DyGFormer (Full) vs. Vanilla DyGFormer (A1)"),
        ("A4_vs_DyGFormerStatic", "DyGFormer:static_prior", "DASDyGFormer:static_prior",
         "Fair Static-Prior Comparison: DAS-DyGFormer (A4) vs. DyGFormer (+Static Prior)"),
    ]
    for cmp_id, base_k, cand_k, title in comparisons:
        if base_k not in agg["models"] or cand_k not in agg["models"]:
            continue
        md.append(f"## {title}\n")
        md.append("| Strategy | Partition | Δ AP (pp) | p (t-test / Wilc.) | Δ AUC (pp) | Δ MRR (pp) | p_MRR | Δ Hits@10 (pp) |")
        md.append("|---|---|---:|---:|---:|---:|---:|---:|")
        cmp_store: dict[str, Any] = {}
        for strat, _ in active_strats:
            cmp_store[strat] = {}
            for subset in ("all", "transductive", "new_node"):
                b_sub = agg["models"][base_k][strat][subset]
                c_sub = agg["models"][cand_k][strat][subset]
                sig_ap = paired_significance(b_sub["ap_by_seed"], c_sub["ap_by_seed"])
                sig_auc = paired_significance(b_sub["auc_by_seed"], c_sub["auc_by_seed"])
                sig_mrr = paired_significance(b_sub["mrr_by_seed"], c_sub["mrr_by_seed"])
                sig_h10 = paired_significance(b_sub["hits@10_by_seed"], c_sub["hits@10_by_seed"])
                cmp_store[strat][subset] = {"ap": sig_ap, "auc": sig_auc, "mrr": sig_mrr, "hits@10": sig_h10}

                def _fmt_d(d_obj: dict[str, Any]) -> str:
                    return "—" if d_obj["delta_pp"] is None else f"{d_obj['delta_pp']:+.2f}"

                p_txt = _fmt_pval(sig_ap["t_pval"])
                if sig_ap["wilcoxon_pval"] is not None:
                    p_txt = f"{p_txt} / {_fmt_pval(sig_ap['wilcoxon_pval'])}"
                md.append(
                    f"| {strat} | {subset} | {_fmt_d(sig_ap)} | {p_txt} | "
                    f"{_fmt_d(sig_auc)} | {_fmt_d(sig_mrr)} | {_fmt_pval(sig_mrr['t_pval'])} | {_fmt_d(sig_h10)} |"
                )
        agg["significance_tests"][cmp_id] = cmp_store
        md.append("")

    # Stratified Breakdown: Warm vs. Cold Pairs + Per-Channel
    has_warm_cold = any(
        agg["models"][k][s]["warm_ap"] or agg["models"][k][s]["cold_ap"]
        for k in agg["models"] for s, _ in active_strats
    )
    if has_warm_cold:
        md.append("## Stratified Analysis — Warm vs. Cold Pairs & Interaction Channels (AP %)\n")
        ch_cols = [c for c in channels if c != "ALL"]
        header = "| Model | Strategy | Warm AP | Cold AP | Warm MRR | Cold MRR |" + "".join(
            f" {c} AP |" for c in ch_cols
        )
        sep = "|---|---|---:|---:|---:|---:|" + " ---:|" * len(ch_cols)
        md.append(header)
        md.append(sep)
        for strat, _ in active_strats:
            for key, label in ordered:
                if key not in agg["models"]:
                    continue
                s = agg["models"][key][strat]
                if not (s["warm_ap"] or s["cold_ap"]):
                    continue
                ch_vals = "".join(f" {fmt_mean_std(s['by_channel_ap'].get(c, []))} |" for c in ch_cols)
                md.append(
                    f"| {label} | {strat} | {fmt_mean_std(s['warm_ap'])} | {fmt_mean_std(s['cold_ap'])} | "
                    f"{fmt_mean_std(s['warm_mrr'])} | {fmt_mean_std(s['cold_mrr'])} |{ch_vals}"
                )
        md.append("")

    # Logit Calibration & Score Inversion Audit
    has_cal = any(
        agg["models"][k][s]["calibration"]["paired_inversion_rate"]
        for k in agg["models"] for s, _ in active_strats
    )
    if has_cal:
        md.append("## Calibration & Score Inversion Audit (Lower Inversion Rate Is Better)\n")
        md.append("| Model | Strategy | Pos Logit Mean | Neg Logit Mean | Logit Margin | Paired Inversion (%) |")
        md.append("|---|---|---:|---:|---:|---:|")
        for strat, _ in active_strats:
            for key, label in ordered:
                if key not in agg["models"]:
                    continue
                cal = agg["models"][key][strat]["calibration"]
                if not cal["paired_inversion_rate"]:
                    continue
                md.append(
                    f"| {label} | {strat} | "
                    f"{fmt_mean_std(cal['pos_logit_mean'], pct=False)} | "
                    f"{fmt_mean_std(cal['neg_logit_mean'], pct=False)} | "
                    f"{fmt_mean_std(cal['logit_margin_mean'], pct=False)} | "
                    f"{fmt_mean_std(cal['paired_inversion_rate'], pct=True)} |"
                )
        md.append("")

    # Efficiency & Resource Profile
    has_eff = any(
        agg["models"][k]["efficiency"]["trainable_parameters"] or agg["models"][k]["efficiency"]["mean_epoch_seconds"]
        for k in agg["models"]
    )
    if has_eff:
        md.append("## Computational Efficiency & Resource Profile\n")
        md.append("| Model | Trainable Params | Mean Epoch (s) | Infer (ms / 512 pairs) | Peak VRAM (GiB) |")
        md.append("|---|---:|---:|---:|---:|")
        for key, label in ordered:
            if key not in agg["models"]:
                continue
            eff = agg["models"][key]["efficiency"]
            if not (eff["trainable_parameters"] or eff["mean_epoch_seconds"]):
                continue
            p_str = f"{int(round(np.mean(eff['trainable_parameters']))):,}" if eff["trainable_parameters"] else "—"
            md.append(
                f"| {label} | {p_str} | "
                f"{fmt_mean_std(eff['mean_epoch_seconds'], pct=False, digits=1)} | "
                f"{fmt_mean_std(eff['ms_per_512_pairs'], pct=False, digits=1)} | "
                f"{fmt_mean_std(eff['peak_train_vram_gib'], pct=False, digits=2)} |"
            )
        md.append("")

    # Learned DAS Dynamics & Directional Steering Interpretability
    if "DASDyGFormer:full" in agg["das_learned_params"]:
        das_runs = agg["das_learned_params"]["DASDyGFormer:full"]
        ch_names = list(das_runs[0]["lambda_per_hour"].keys())
        md.append("## Learned DAS-DyGFormer Continuous-Time Memory Dynamics (Full Model)\n")
        md.append("| Channel | Learned λ_r (hour⁻¹) | Half-Life ln(2)/λ_r (hours) | Learned Weight w_r |")
        md.append("|---|---:|---:|---:|")
        for rname in ch_names:
            lams = [d["lambda_per_hour"][rname] for d in das_runs if rname in d.get("lambda_per_hour", {})]
            hls = [
                d["half_life_hours"][rname] for d in das_runs
                if rname in d.get("half_life_hours", {}) and d["half_life_hours"][rname] is not None
            ]
            ws = [d["type_weights"][rname] for d in das_runs if rname in d.get("type_weights", {})]
            md.append(
                f"| {rname} | {fmt_mean_std(lams, pct=False)} | "
                f"{fmt_mean_std(hls, pct=False)} | {fmt_mean_std(ws, pct=False)} |"
            )
        md.append("")

        # Attention entropy / cross-attention mass diagnostics if present
        if "DASDyGFormer:full" in agg["attention_diagnostics"]:
            diags = agg["attention_diagnostics"]["DASDyGFormer:full"]
            md.append("## DAS-DyGFormer Attention Diagnostics (Positive vs. Historical Negative Queries)\n")
            md.append("| Layer | Pos Entropy | Hist-Neg Entropy | Pos src→dst Mass | Hist-Neg src→dst Mass |")
            md.append("|---|---:|---:|---:|---:|")
            n_layers = len(diags[0]["positive"]["layers"])
            for li in range(n_layers):
                p_ent = [float(np.mean(d["positive"]["layers"][li]["mean_entropy_per_head"])) for d in diags]
                n_ent = [
                    float(np.mean(d["historical_negative"]["layers"][li]["mean_entropy_per_head"]))
                    for d in diags if "historical_negative" in d
                ]
                p_m = [float(np.mean(d["positive"]["layers"][li]["src_to_dst_mass_per_head"])) for d in diags]
                n_m = [
                    float(np.mean(d["historical_negative"]["layers"][li]["src_to_dst_mass_per_head"]))
                    for d in diags if "historical_negative" in d
                ]
                md.append(
                    f"| Layer {li} | {fmt_mean_std(p_ent, pct=False, digits=3)} | "
                    f"{fmt_mean_std(n_ent, pct=False, digits=3)} | "
                    f"{fmt_mean_std(p_m, pct=True)} | {fmt_mean_std(n_m, pct=True)} |"
                )
            md.append("")

    # ----------------------------------------------------------------------- #
    # LaTeX Table (3-protocol publication table)
    # ----------------------------------------------------------------------- #
    tex: list[str] = [
        "% Auto-generated by scripts/analyze_results.py (v2)",
        r"\begin{table*}[t]",
        r"\centering",
        rf"\caption{{Temporal Link Prediction performance (\%, Mean $\pm$ Std across seeds) on {ds_title} under Random, Historical, and Inductive Negative Sampling.}}",
        rf"\label{{tab:{dataset}_main_results}}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{lccc|ccc|ccc}",
        r"\toprule",
        r"& \multicolumn{3}{c|}{\textbf{Random NS}} & \multicolumn{3}{c|}{\textbf{Historical NS}} & \multicolumn{3}{c}{\textbf{Inductive NS}} \\",
        r"\textbf{Model} & All AP & New AP & MRR & All AP & New AP & MRR & All AP & New AP & MRR \\",
        r"\midrule",
    ]
    for key, label in ordered:
        if key not in agg["models"]:
            continue
        m = agg["models"][key]
        r, h, ind = m["random"], m["historical"], m["inductive"]
        lbl_tex = label.replace("γ", r"$\gamma$").replace("%", r"\%")
        tex.append(
            f"{lbl_tex} & "
            f"{fmt_latex_mean_std(r['all']['ap'])} & {fmt_latex_mean_std(r['new_node']['ap'])} & {fmt_latex_mean_std(r['all']['mrr'])} & "
            f"{fmt_latex_mean_std(h['all']['ap'])} & {fmt_latex_mean_std(h['new_node']['ap'])} & {fmt_latex_mean_std(h['all']['mrr'])} & "
            f"{fmt_latex_mean_std(ind['all']['ap'])} & {fmt_latex_mean_std(ind['new_node']['ap'])} & {fmt_latex_mean_std(ind['all']['mrr'])} \\\\"
        )
    tex.extend([r"\bottomrule", r"\end{tabular}}", r"\end{table*}"])

    return "\n".join(md) + "\n", "\n".join(tex) + "\n", agg


def generate_figures(
    dataset: str,
    train_logs: dict[str, list[dict]],
    agg: dict[str, Any],
    fig_dir: Path,
) -> None:
    # Force Agg backend BEFORE importing matplotlib to avoid Jupyter inline backend crashes.
    os.environ["MPLBACKEND"] = "Agg"
    import matplotlib
    matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt

    fig_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({
        "font.size": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
    })
    ordered = _ordered_groups(set(agg["models"].keys()) | set(train_logs.keys()))

    # Fig 1: Validation learning curves (Random AP & Historical AP across epochs)
    neural_logs = {k: v for k, v in train_logs.items() if any(lg.get("epochs") for lg in v)}
    if neural_logs:
        fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6))
        for key, label in ordered:
            logs = neural_logs.get(key, [])
            if not logs:
                continue
            log = logs[0]
            eps = [e["epoch"] for e in log.get("epochs", [])]
            if not eps:
                continue
            rand_ap = [
                e["val"]["random"]["all"]["average_precision"] * 100
                for e in log["epochs"] if "random" in e.get("val", {})
            ]
            hist_ap = [
                e["val"]["historical"]["all"]["average_precision"] * 100
                for e in log["epochs"] if "historical" in e.get("val", {})
            ]
            if len(rand_ap) == len(eps):
                axes[0].plot(eps, rand_ap, marker="o", markersize=3, label=label)
            if len(hist_ap) == len(eps):
                axes[1].plot(eps, hist_ap, marker="s", markersize=3, label=label)
        axes[0].set_title(f"{dataset.upper()} Validation AP — Random NS")
        axes[0].set_xlabel("Epoch")
        axes[0].set_ylabel("Average Precision (%)")
        axes[0].legend(fontsize=7.5)
        axes[1].set_title(f"{dataset.upper()} Validation AP — Historical NS")
        axes[1].set_xlabel("Epoch")
        axes[1].set_ylabel("Average Precision (%)")
        if axes[1].get_legend_handles_labels()[0]:
            axes[1].legend(fontsize=7.5)
        fig.tight_layout()
        fig.savefig(fig_dir / "fig1_validation_curves.png", dpi=300)
        fig.savefig(fig_dir / "fig1_validation_curves.pdf")
        plt.close(fig)

    # Fig 2: Main model comparison across Random, Historical, and Inductive NS
    main_keys = [
        k for k in (
            "EdgeBank_inf", "Heuristic_Recency", "StaticGAT", "GraphMixer",
            "TGN", "DyGFormer", "DASDyGFormer:full",
        ) if k in agg["models"]
    ]
    active_strats = [s for s in STRATEGIES if any(agg["models"][k][s]["all"]["ap"] for k in main_keys)]
    if main_keys and active_strats:
        fig, axes = plt.subplots(1, len(active_strats), figsize=(5.2 * len(active_strats), 4.8), sharey=True)
        if len(active_strats) == 1:
            axes = [axes]
        labels = [
            agg["models"][k]["label"].replace(" (Lower Bound)", "").replace(" (A1: γ=0)", "")
            for k in main_keys
        ]
        x = np.arange(len(main_keys))
        w = 0.26
        for ax, strat in zip(axes, active_strats):
            for idx_sub, (sub, sub_lbl) in enumerate([("all", "All"), ("transductive", "Trans."), ("new_node", "New-Node")]):
                means = [
                    np.mean(agg["models"][k][strat][sub]["ap"]) * 100 if agg["models"][k][strat][sub]["ap"] else 0.0
                    for k in main_keys
                ]
                stds = [
                    np.std(agg["models"][k][strat][sub]["ap"], ddof=1) * 100
                    if len(agg["models"][k][strat][sub]["ap"]) > 1 else 0.0
                    for k in main_keys
                ]
                ax.bar(x + (idx_sub - 1) * w, means, width=w, yerr=stds, capsize=2.5, label=sub_lbl)
            ax.set_xticks(x)
            ax.set_xticklabels(labels, rotation=22, ha="right", fontsize=8.5)
            ax.set_title(f"{strat.capitalize()} NS")
            ax.legend(fontsize=8)
        axes[0].set_ylabel("Test Average Precision (%)")
        fig.suptitle(f"{dataset.upper()} — Temporal Link Prediction across Negative Sampling Protocols", y=1.02)
        fig.tight_layout()
        fig.savefig(fig_dir / "fig2_model_comparison_protocols.png", dpi=300, bbox_inches="tight")
        fig.savefig(fig_dir / "fig2_model_comparison_protocols.pdf", bbox_inches="tight")
        plt.close(fig)

    # Fig 3: Ablation Study (A1-A4) + Fair Static-Prior Comparison
    abl_keys = [
        k for k in (
            "DyGFormer", "DASDyGFormer:untyped", "DASDyGFormer:no_decay", "DASDyGFormer:full",
            "Heuristic_Static_Recency", "GraphMixer:static_prior", "DyGFormer:static_prior",
            "DASDyGFormer:static_prior",
        ) if k in agg["models"]
    ]
    if len(abl_keys) >= 2:
        fig, ax = plt.subplots(figsize=(max(8.5, 1.3 * len(abl_keys)), 4.8))
        x = np.arange(len(abl_keys))
        bar_strats = [s for s in STRATEGIES if any(agg["models"][k][s]["all"]["ap"] for k in abl_keys)]
        w = 0.78 / max(len(bar_strats), 1)
        for si, strat in enumerate(bar_strats):
            means = [
                np.mean(agg["models"][k][strat]["all"]["ap"]) * 100 if agg["models"][k][strat]["all"]["ap"] else 0.0
                for k in abl_keys
            ]
            stds = [
                np.std(agg["models"][k][strat]["all"]["ap"], ddof=1) * 100
                if len(agg["models"][k][strat]["all"]["ap"]) > 1 else 0.0
                for k in abl_keys
            ]
            offset = (si - (len(bar_strats) - 1) / 2.0) * w
            ax.bar(x + offset, means, width=w, yerr=stds, capsize=2.5, label=f"{strat.capitalize()} NS (All AP)")
        ax.set_xticks(x)
        ax.set_xticklabels([agg["models"][k]["label"] for k in abl_keys], rotation=20, ha="right", fontsize=8.5)
        ax.set_ylabel("Test Average Precision (%)")
        ax.set_title(f"{dataset.upper()} — Controlled Ablations (A1–A4) & Fair Static-Prior Baselines")
        ax.legend(fontsize=8.5)
        fig.tight_layout()
        fig.savefig(fig_dir / "fig3_ablation_and_fair_static.png", dpi=300)
        fig.savefig(fig_dir / "fig3_ablation_and_fair_static.pdf")
        plt.close(fig)

    # Fig 4: Learned DAS Continuous-Time Dynamics & Directional Steering Weights
    if "DASDyGFormer:full" in agg["das_learned_params"]:
        das_runs = agg["das_learned_params"]["DASDyGFormer:full"]
        ch_names = list(das_runs[0]["lambda_per_hour"].keys())
        palette = ["#1f77b4", "#d62728", "#2ca02c", "#9467bd"]

        fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.4))
        t_hours = np.linspace(0.0, 24.0, 200)
        for ci, rname in enumerate(ch_names):
            curves = np.array([
                d["type_weights"][rname] * np.exp(-d["lambda_per_hour"][rname] * t_hours)
                for d in das_runs
            ])
            c_mean = curves.mean(axis=0)
            lam_m = float(np.mean([d["lambda_per_hour"][rname] for d in das_runs]))
            w_m = float(np.mean([d["type_weights"][rname] for d in das_runs]))
            col = palette[ci % len(palette)]
            axes[0].plot(t_hours, c_mean, lw=2, color=col, label=f"{rname} (λ={lam_m:.2f}/h, w={w_m:.2f})")
            if len(curves) > 1:
                c_std = curves.std(axis=0, ddof=1)
                axes[0].fill_between(t_hours, c_mean - c_std, c_mean + c_std, color=col, alpha=0.18)
        axes[0].set_title(r"Learned Memory Kernel $w_r e^{-\lambda_r \Delta t}$")
        axes[0].set_xlabel("Elapsed Time Δt (hours)")
        axes[0].set_ylabel("Effective Contribution")
        axes[0].legend(fontsize=8)

        w_means = [float(np.mean([d["type_weights"][r] for d in das_runs])) for r in ch_names]
        w_stds = [
            float(np.std([d["type_weights"][r] for d in das_runs], ddof=1)) if len(das_runs) > 1 else 0.0
            for r in ch_names
        ]
        axes[1].bar(ch_names, w_means, yerr=w_stds, capsize=3, color=[palette[i % len(palette)] for i in range(len(ch_names))])
        axes[1].set_title(r"Learned Channel Weights $w_r$")
        axes[1].set_ylabel(r"Weight $w_r$")

        # Heatmap across all available v2 directional steering scalars
        n_layers = len(das_runs[0]["steering_layers"])
        scalar_keys = [
            (k, short) for k, short in [
                ("gamma_self", "γ_s→"),
                ("gamma_self_rev", "γ_s←"),
                ("gamma_cross", "γ_c→"),
                ("gamma_cross_rev", "γ_c←"),
                ("gamma_role", "γ_role"),
                ("gamma_dir_cooc_chain", "γ_chain"),
                ("gamma_dir_cooc_shared", "γ_shrd"),
            ] if k in das_runs[0]["steering_layers"][0]
        ]
        mat = np.zeros((n_layers, len(scalar_keys)))
        for li in range(n_layers):
            for si, (sk, _) in enumerate(scalar_keys):
                mat[li, si] = float(np.mean([np.mean(d["steering_layers"][li][sk]) for d in das_runs]))
        vmax = max(float(np.max(np.abs(mat))), 1e-3)
        im = axes[2].imshow(mat, cmap="coolwarm", aspect="auto", vmin=-vmax, vmax=vmax)
        axes[2].set_yticks(range(n_layers))
        axes[2].set_yticklabels([f"Layer {i}" for i in range(n_layers)])
        axes[2].set_xticks(range(len(scalar_keys)))
        axes[2].set_xticklabels([short for _, short in scalar_keys], rotation=28, ha="right", fontsize=8.5)
        axes[2].set_title("Mean Steering Scalars per Layer")
        fig.colorbar(im, ax=axes[2], fraction=0.046)

        fig.tight_layout()
        fig.savefig(fig_dir / "fig4_das_learned_dynamics.png", dpi=300)
        fig.savefig(fig_dir / "fig4_das_learned_dynamics.pdf")
        plt.close(fig)

    # Fig 5: Warm vs. Cold Pair AP & Historical Paired Inversion Rate
    wc_keys = [
        k for k, _ in ordered
        if k in agg["models"] and (agg["models"][k]["historical"]["warm_ap"] or agg["models"][k]["historical"]["cold_ap"])
    ]
    if wc_keys:
        fig, axes = plt.subplots(1, 2, figsize=(13.0, 4.6))
        x = np.arange(len(wc_keys))
        w = 0.36
        warm_m = [np.mean(agg["models"][k]["historical"]["warm_ap"]) * 100 if agg["models"][k]["historical"]["warm_ap"] else 0.0 for k in wc_keys]
        cold_m = [np.mean(agg["models"][k]["historical"]["cold_ap"]) * 100 if agg["models"][k]["historical"]["cold_ap"] else 0.0 for k in wc_keys]
        axes[0].bar(x - w / 2, warm_m, width=w, label="Warm Pairs (prior u→v)")
        axes[0].bar(x + w / 2, cold_m, width=w, label="Cold Pairs (first u→v)")
        axes[0].set_xticks(x)
        axes[0].set_xticklabels([agg["models"][k]["label"] for k in wc_keys], rotation=24, ha="right", fontsize=8)
        axes[0].set_ylabel("Historical Test AP (%)")
        axes[0].set_title("Warm vs. Cold Pair Performance (Historical NS)")
        axes[0].legend(fontsize=8)

        inv_keys = [k for k in wc_keys if agg["models"][k]["historical"]["calibration"]["paired_inversion_rate"]]
        if inv_keys:
            ix = np.arange(len(inv_keys))
            inv_vals = [np.mean(agg["models"][k]["historical"]["calibration"]["paired_inversion_rate"]) * 100 for k in inv_keys]
            axes[1].bar(ix, inv_vals, color="#d62728", alpha=0.8)
            axes[1].axhline(50.0, color="gray", linestyle="--", linewidth=1, label="Random Chance (50%)")
            axes[1].set_xticks(ix)
            axes[1].set_xticklabels([agg["models"][k]["label"] for k in inv_keys], rotation=24, ha="right", fontsize=8)
            axes[1].set_ylabel("Paired Inversion Rate P(neg > pos) (%)")
            axes[1].set_title("Historical NS Calibration Audit (Lower Is Better)")
            axes[1].legend(fontsize=8)
        else:
            axes[1].axis("off")

        fig.tight_layout()
        fig.savefig(fig_dir / "fig5_calibration_and_warm_cold.png", dpi=300)
        fig.savefig(fig_dir / "fig5_calibration_and_warm_cold.pdf")
        plt.close(fig)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset", default="higgs")
    p.add_argument("--runs-dir", default=None, help="Defaults to outputs/<dataset>/runs")
    p.add_argument("--out-dir", default=None, help="Defaults to outputs/<dataset>/analysis")
    p.add_argument("--fig-dir", default=None, help="Defaults to figures (for higgs) or figures/<dataset>")
    p.add_argument("--include-prefix", default=None, help="Optional run folder prefix filter (e.g. 'v2_')")
    return p.parse_args()


def run_analysis(
    root: Path = ROOT,
    dataset: str = "higgs",
    runs_dir: Path | None = None,
    out_dir: Path | None = None,
    fig_dir: Path | None = None,
    include_prefix: str | None = None,
) -> int:
    r_dir = runs_dir or (root / f"outputs/{dataset}/runs")
    o_dir = out_dir or (root / f"outputs/{dataset}/analysis")
    f_dir = fig_dir or (root / ("figures" if dataset == "higgs" else f"figures/{dataset}"))
    o_dir.mkdir(parents=True, exist_ok=True)

    train_logs, test_reports = collect_runs(r_dir, include_prefix=include_prefix)
    md_text, tex_text, agg = build_summary_tables(dataset, test_reports, train_logs)

    (o_dir / "aggregated_results.json").write_text(json.dumps(agg, indent=2), encoding="utf-8")
    (o_dir / "results_summary.md").write_text(md_text, encoding="utf-8")
    (o_dir / "results_tables.tex").write_text(tex_text, encoding="utf-8")
    generate_figures(dataset, train_logs, agg, f_dir)

    print(md_text)
    print(f"[ok] Saved summary -> {o_dir}")
    print(f"[ok] Saved figures -> {f_dir}")
    return 0


def main() -> int:
    args = parse_args()
    os.chdir(ROOT)
    return run_analysis(
        root=ROOT,
        dataset=args.dataset,
        runs_dir=(ROOT / args.runs_dir if args.runs_dir else None),
        out_dir=(ROOT / args.out_dir if args.out_dir else None),
        fig_dir=(ROOT / args.fig_dir if args.fig_dir else None),
        include_prefix=args.include_prefix,
    )


if __name__ == "__main__":
    raise SystemExit(main())
