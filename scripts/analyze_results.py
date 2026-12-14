#!/usr/bin/env python3
"""Aggregate multi-seed Higgs results, compare with DyGLib paper benchmarks, and generate figures.

Run from repo root after completing training & --eval-test runs:
    python scripts/analyze_results.py

Outputs:
    outputs/higgs/analysis/aggregated_results.json
    outputs/higgs/analysis/results_summary.md
    outputs/higgs/analysis/results_tables.tex
    figures/fig1_validation_curves.{png,pdf}
    figures/fig2_model_comparison_random_vs_historical.{png,pdf}
    figures/fig3_ablation_study.{png,pdf}
    figures/fig4_das_learned_dynamics.{png,pdf}
"""
from __future__ import annotations

import json
import math
import os
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]

# Published DyGLib reference benchmarks from Proposal Appendix C (Yu et al., NeurIPS 2023).
PAPER_BENCHMARKS = {
    "Reddit (Random NSS, Transductive AP)": {
        "DyGFormer": (99.22, 0.01),
        "TGN": (98.63, 0.06),
        "GraphMixer": (97.31, 0.01),
    },
    "LastFM (Random NSS, Transductive AP)": {
        "DyGFormer": (92.45, None),
    },
}

DISPLAY_ORDER = [
    ("StaticGAT", "Static GAT (Lower Bound)"),
    ("GraphMixer", "GraphMixer"),
    ("TGN", "TGN"),
    ("DyGFormer", "DyGFormer (A1: γ=0)"),
    ("DASDyGFormer:untyped", "DAS-DyGFormer (A2: Untyped)"),
    ("DASDyGFormer:no_decay", "DAS-DyGFormer (A3: No Decay)"),
    ("DASDyGFormer:full", "DAS-DyGFormer (Full)"),
    ("DASDyGFormer:static_prior", "DAS-DyGFormer (A4: +Static Prior)"),
]


def canonical_group(meta: dict[str, Any], run_name: str) -> str:
    model = meta.get("model") or meta.get("config", {}).get("model")
    das_mode = meta.get("das_mode") or meta.get("config", {}).get("das_mode")
    if model == "DASDyGFormer":
        return f"DASDyGFormer:{das_mode or 'full'}"
    if model:
        return str(model)
    lower = run_name.lower()
    if "dasdygformer" in lower:
        for mode in ("untyped", "no_decay", "static_prior"):
            if mode in lower:
                return f"DASDyGFormer:{mode}"
        return "DASDyGFormer:full"
    if "dygformer" in lower:
        return "DyGFormer"
    if "graphmixer" in lower:
        return "GraphMixer"
    if "tgn" in lower:
        return "TGN"
    if "staticgat" in lower:
        return "StaticGAT"
    return run_name


def fmt_mean_std(vals: list[float], pct: bool = True) -> str:
    if not vals:
        return "—"
    arr = np.asarray(vals, dtype=np.float64) * (100.0 if pct else 1.0)
    if len(arr) == 1:
        return f"{arr[0]:.2f}"
    return f"{arr.mean():.2f} ± {arr.std(ddof=1):.2f}"


def fmt_latex_mean_std(vals: list[float], pct: bool = True) -> str:
    if not vals:
        return "--"
    arr = np.asarray(vals, dtype=np.float64) * (100.0 if pct else 1.0)
    if len(arr) == 1:
        return f"{arr[0]:.2f}"
    return f"{arr.mean():.2f} $\\pm$ {arr.std(ddof=1):.2f}"


def collect_runs(runs_dir: Path) -> tuple[dict[str, list[dict]], dict[str, list[dict]]]:
    train_logs: dict[str, list[dict]] = defaultdict(list)
    test_reports: dict[str, list[dict]] = defaultdict(list)

    if not runs_dir.is_dir():
        return train_logs, test_reports

    for sub in sorted(runs_dir.iterdir()):
        if not sub.is_dir() or "smoke" in sub.name.lower():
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

    return train_logs, test_reports


def extract_metric_series(
    reports: list[dict], strategy: str, subset: str, metric: str, ranking: bool = False
) -> list[float]:
    vals: list[float] = []
    root_key = "ranking_results" if ranking else "results"
    for r in reports:
        node = r.get(root_key, {}).get(strategy, {}).get(subset, {})
        if metric in node and node[metric] is not None and not math.isnan(node[metric]):
            vals.append(float(node[metric]))
    return vals


def build_summary_tables(
    test_reports: dict[str, list[dict]], train_logs: dict[str, list[dict]]
) -> tuple[str, str, dict]:
    agg: dict[str, Any] = {"models": {}, "paper_comparison": PAPER_BENCHMARKS, "das_learned_params": {}}

    for key, label in DISPLAY_ORDER:
        reps = test_reports.get(key, [])
        if not reps:
            continue
        entry: dict[str, Any] = {"label": label, "num_seeds": len(reps), "seeds": [r.get("seed") for r in reps]}
        for strat in ("random", "historical"):
            entry[strat] = {}
            for subset in ("all", "transductive", "new_node"):
                ap = extract_metric_series(reps, strat, subset, "average_precision", ranking=False)
                auc = extract_metric_series(reps, strat, subset, "roc_auc", ranking=False)
                mrr = extract_metric_series(reps, strat, subset, "mrr", ranking=True)
                h10 = extract_metric_series(reps, strat, subset, "hits@10", ranking=True)
                entry[strat][subset] = {"ap": ap, "auc": auc, "mrr": mrr, "hits@10": h10}
        agg["models"][key] = entry

        das_list = [r["das_params"] for r in reps if "das_params" in r]
        if das_list:
            agg["das_learned_params"][key] = das_list

    md: list[str] = ["# DAS-DyGFormer on SNAP Twitter Higgs — Aggregated Experimental Results\n"]

    for strat, strat_title in [("random", "Random Negative Sampling"), ("historical", "Historical Negative Sampling")]:
        md.append(f"## Test Performance — {strat_title} (% Mean ± Std)\n")
        md.append("| Model | Seeds | All AP | Trans. AP | New-Node AP | All AUC | All MRR | All Hits@10 |")
        md.append("|---|---:|---:|---:|---:|---:|---:|---:|")
        for key, label in DISPLAY_ORDER:
            if key not in agg["models"]:
                continue
            m = agg["models"][key]
            s = m[strat]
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

    if "DyGFormer" in agg["models"] and "DASDyGFormer:full" in agg["models"]:
        md.append("## Improvement of DAS-DyGFormer (Full) over Vanilla DyGFormer (A1)\n")
        md.append("| Negative Sampling | Partition | Δ AP (pp) | Δ AUC (pp) | Δ MRR (pp) | Δ Hits@10 (pp) |")
        md.append("|---|---|---:|---:|---:|---:|")
        base = agg["models"]["DyGFormer"]
        das = agg["models"]["DASDyGFormer:full"]
        for strat in ("random", "historical"):
            for subset in ("all", "transductive", "new_node"):
                def _delta(metric: str) -> str:
                    b_vals = base[strat][subset][metric]
                    d_vals = das[strat][subset][metric]
                    if not b_vals or not d_vals:
                        return "—"
                    diff = (np.mean(d_vals) - np.mean(b_vals)) * 100.0
                    return f"{diff:+.2f}"
                md.append(
                    f"| {strat} | {subset} | {_delta('ap')} | {_delta('auc')} | "
                    f"{_delta('mrr')} | {_delta('hits@10')} |"
                )
        md.append("")

    md.append("## Cross-Dataset Comparison with Published DyGLib Paper (Yu et al., NeurIPS 2023)\n")
    md.append("| Model | Reddit (Paper, Trans. AP) | LastFM (Paper, Trans. AP) | Higgs (Ours, Trans. AP) | Higgs (Ours, New-Node AP) |")
    md.append("|---|---:|---:|---:|---:|")
    for model_key in ("DyGFormer", "TGN", "GraphMixer"):
        red = PAPER_BENCHMARKS["Reddit (Random NSS, Transductive AP)"].get(model_key)
        red_s = f"{red[0]:.2f} ± {red[1]:.2f}" if red else "—"
        lfm = PAPER_BENCHMARKS["LastFM (Random NSS, Transductive AP)"].get(model_key)
        lfm_s = f"{lfm[0]:.2f}" if lfm else "—"
        if model_key in agg["models"]:
            h_tr = fmt_mean_std(agg["models"][model_key]["random"]["transductive"]["ap"])
            h_nn = fmt_mean_std(agg["models"][model_key]["random"]["new_node"]["ap"])
        else:
            h_tr, h_nn = "pending", "pending"
        md.append(f"| {model_key} | {red_s} | {lfm_s} | {h_tr} | {h_nn} |")
    md.append("")

    if "DASDyGFormer:full" in agg["das_learned_params"]:
        das_runs = agg["das_learned_params"]["DASDyGFormer:full"]
        md.append("## Learned DAS-DyGFormer Continuous-Time Memory Dynamics (Full Model)\n")
        md.append("| Channel | Learned λ_r (hour⁻¹) | Half-Life ln(2)/λ_r (hours) | Learned Weight w_r |")
        md.append("|---|---:|---:|---:|")
        for rname in ("RT", "RE", "MT"):
            lams = [d["lambda_per_hour"][rname] for d in das_runs]
            hls = [d["half_life_hours"][rname] for d in das_runs if d["half_life_hours"][rname] is not None]
            ws = [d["type_weights"][rname] for d in das_runs]
            md.append(
                f"| {rname} | {fmt_mean_std(lams, pct=False)} | "
                f"{fmt_mean_std(hls, pct=False)} | {fmt_mean_std(ws, pct=False)} |"
            )
        md.append("")

    tex: list[str] = [
        "% Auto-generated by scripts/analyze_results.py",
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{Temporal Link Prediction performance (\%, Mean $\pm$ Std across seeds) on SNAP Twitter Higgs under Random and Historical Negative Sampling.}",
        r"\label{tab:higgs_main_results}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{lcccc|cccc}",
        r"\toprule",
        r"& \multicolumn{4}{c|}{\textbf{Random Negative Sampling}} & \multicolumn{4}{c}{\textbf{Historical Negative Sampling}} \\",
        r"\textbf{Model} & All AP & Trans. AP & New-Node AP & MRR / Hits@10 & All AP & Trans. AP & New-Node AP & MRR / Hits@10 \\",
        r"\midrule",
    ]
    for key, label in DISPLAY_ORDER:
        if key not in agg["models"]:
            continue
        m = agg["models"][key]
        r, h = m["random"], m["historical"]
        lbl_tex = label.replace("γ", r"$\gamma$")
        tex.append(
            f"{lbl_tex} & {fmt_latex_mean_std(r['all']['ap'])} & {fmt_latex_mean_std(r['transductive']['ap'])} & "
            f"{fmt_latex_mean_std(r['new_node']['ap'])} & {fmt_latex_mean_std(r['all']['mrr'])} / {fmt_latex_mean_std(r['all']['hits@10'])} & "
            f"{fmt_latex_mean_std(h['all']['ap'])} & {fmt_latex_mean_std(h['transductive']['ap'])} & "
            f"{fmt_latex_mean_std(h['new_node']['ap'])} & {fmt_latex_mean_std(h['all']['mrr'])} / {fmt_latex_mean_std(h['all']['hits@10'])} \\\\"
        )
    tex.extend([r"\bottomrule", r"\end{tabular}}", r"\end{table*}"])

    return "\n".join(md) + "\n", "\n".join(tex) + "\n", agg


def generate_figures(train_logs: dict[str, list[dict]], agg: dict[str, Any], fig_dir: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({
        "font.size": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
    })

    if train_logs:
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
        for key, label in DISPLAY_ORDER:
            logs = train_logs.get(key, [])
            if not logs:
                continue
            log = logs[0]
            eps = [e["epoch"] for e in log.get("epochs", [])]
            if not eps:
                continue
            all_ap = [e["val"]["random"]["all"]["average_precision"] * 100 for e in log["epochs"] if "random" in e.get("val", {})]
            tr_ap = [e["val"]["random"].get("transductive", {}).get("average_precision", float("nan")) * 100 for e in log["epochs"] if "random" in e.get("val", {})]
            if len(all_ap) == len(eps):
                axes[0].plot(eps, all_ap, marker="o", markersize=3, label=label)
                axes[1].plot(eps, tr_ap, marker="s", markersize=3, label=label)
        axes[0].set_title("Validation AP — All Events (Random NS)")
        axes[0].set_xlabel("Epoch")
        axes[0].set_ylabel("Average Precision (%)")
        axes[0].legend(fontsize=8)
        axes[1].set_title("Validation AP — Transductive Subset (Random NS)")
        axes[1].set_xlabel("Epoch")
        axes[1].set_ylabel("Average Precision (%)")
        axes[1].legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(fig_dir / "fig1_validation_curves.png", dpi=300)
        fig.savefig(fig_dir / "fig1_validation_curves.pdf")
        plt.close(fig)

    main_keys = [k for k in ("StaticGAT", "GraphMixer", "TGN", "DyGFormer", "DASDyGFormer:full") if k in agg["models"]]
    if main_keys:
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), sharey=True)
        labels = [agg["models"][k]["label"].replace(" (Lower Bound)", "").replace(" (A1: γ=0)", "") for k in main_keys]
        x = np.arange(len(main_keys))
        w = 0.25
        for ax, strat, title in [(axes[0], "random", "Random Negative Sampling"), (axes[1], "historical", "Historical Negative Sampling")]:
            for idx_sub, (sub, sub_lbl) in enumerate([("all", "All Test"), ("transductive", "Transductive"), ("new_node", "New-Node")]):
                means = [np.mean(agg["models"][k][strat][sub]["ap"]) * 100 if agg["models"][k][strat][sub]["ap"] else 0.0 for k in main_keys]
                stds = [np.std(agg["models"][k][strat][sub]["ap"], ddof=1) * 100 if len(agg["models"][k][strat][sub]["ap"]) > 1 else 0.0 for k in main_keys]
                ax.bar(x + (idx_sub - 1) * w, means, width=w, yerr=stds, capsize=3, label=sub_lbl)
            ax.set_xticks(x)
            ax.set_xticklabels(labels, rotation=18, ha="right")
            ax.set_title(title)
            ax.set_ylabel("Test Average Precision (%)")
            ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(fig_dir / "fig2_model_comparison_random_vs_historical.png", dpi=300)
        fig.savefig(fig_dir / "fig2_model_comparison_random_vs_historical.pdf")
        plt.close(fig)

    abl_keys = [
        k for k in ("DyGFormer", "DASDyGFormer:untyped", "DASDyGFormer:no_decay", "DASDyGFormer:full", "DASDyGFormer:static_prior")
        if k in agg["models"]
    ]
    if len(abl_keys) >= 2:
        fig, ax = plt.subplots(figsize=(8.5, 4.5))
        x = np.arange(len(abl_keys))
        w = 0.35
        r_means = [np.mean(agg["models"][k]["random"]["all"]["ap"]) * 100 if agg["models"][k]["random"]["all"]["ap"] else 0.0 for k in abl_keys]
        h_means = [np.mean(agg["models"][k]["historical"]["all"]["ap"]) * 100 if agg["models"][k]["historical"]["all"]["ap"] else 0.0 for k in abl_keys]
        ax.bar(x - w / 2, r_means, width=w, label="Random NS (All Test AP)")
        ax.bar(x + w / 2, h_means, width=w, label="Historical NS (All Test AP)")
        ax.set_xticks(x)
        ax.set_xticklabels([agg["models"][k]["label"] for k in abl_keys], rotation=15, ha="right")
        ax.set_ylabel("Test Average Precision (%)")
        ax.set_title("Controlled Ablation Study (A1–A4)")
        ax.legend()
        fig.tight_layout()
        fig.savefig(fig_dir / "fig3_ablation_study.png", dpi=300)
        fig.savefig(fig_dir / "fig3_ablation_study.pdf")
        plt.close(fig)

    if "DASDyGFormer:full" in agg["das_learned_params"]:
        das_runs = agg["das_learned_params"]["DASDyGFormer:full"]
        fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.2))
        t_hours = np.linspace(0.0, 24.0, 200)
        colors = {"RT": "#1f77b4", "RE": "#d62728", "MT": "#2ca02c"}
        for rname in ("RT", "RE", "MT"):
            lam_mean = float(np.mean([d["lambda_per_hour"][rname] for d in das_runs]))
            w_mean = float(np.mean([d["type_weights"][rname] for d in das_runs]))
            axes[0].plot(
                t_hours, w_mean * np.exp(-lam_mean * t_hours), lw=2, color=colors[rname],
                label=f"{rname} (λ={lam_mean:.2f}/h, w={w_mean:.2f})",
            )
        axes[0].set_title(r"Learned Effective Memory Kernel $w_r e^{-\lambda_r \Delta t}$")
        axes[0].set_xlabel("Elapsed Time Δt (hours)")
        axes[0].set_ylabel("Effective Contribution")
        axes[0].legend(fontsize=8)

        rnames = ["RT", "RE", "MT"]
        w_means = [float(np.mean([d["type_weights"][r] for d in das_runs])) for r in rnames]
        axes[1].bar(rnames, w_means, color=[colors[r] for r in rnames])
        axes[1].set_title(r"Learned Channel Weights $w_r$")
        axes[1].set_ylabel(r"Weight $w_r$")

        n_layers = len(das_runs[0]["steering_layers"])
        n_heads = len(das_runs[0]["steering_layers"][0]["gamma_self"])
        mat = np.zeros((n_layers, n_heads * 2))
        for l_idx in range(n_layers):
            gs = np.mean([d["steering_layers"][l_idx]["gamma_self"] for d in das_runs], axis=0)
            gc = np.mean([d["steering_layers"][l_idx]["gamma_cross"] for d in das_runs], axis=0)
            mat[l_idx, :n_heads] = gs
            mat[l_idx, n_heads:] = gc
        im = axes[2].imshow(mat, cmap="coolwarm", aspect="auto")
        axes[2].set_yticks(range(n_layers))
        axes[2].set_yticklabels([f"Layer {i}" for i in range(n_layers)])
        axes[2].set_xticks(range(n_heads * 2))
        axes[2].set_xticklabels([f"γ_s H{h}" for h in range(n_heads)] + [f"γ_c H{h}" for h in range(n_heads)], rotation=25)
        axes[2].set_title(r"Learned Steering Scalars $\gamma^{(l,h)}$")
        fig.colorbar(im, ax=axes[2], fraction=0.046)

        fig.tight_layout()
        fig.savefig(fig_dir / "fig4_das_learned_dynamics.png", dpi=300)
        fig.savefig(fig_dir / "fig4_das_learned_dynamics.pdf")
        plt.close(fig)


def run_analysis(root: Path = ROOT) -> int:
    runs_dir = root / "outputs/higgs/runs"
    out_dir = root / "outputs/higgs/analysis"
    fig_dir = root / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)

    train_logs, test_reports = collect_runs(runs_dir)
    md_text, tex_text, agg = build_summary_tables(test_reports, train_logs)

    (out_dir / "aggregated_results.json").write_text(json.dumps(agg, indent=2), encoding="utf-8")
    (out_dir / "results_summary.md").write_text(md_text, encoding="utf-8")
    (out_dir / "results_tables.tex").write_text(tex_text, encoding="utf-8")
    generate_figures(train_logs, agg, fig_dir)

    print(md_text)
    print(f"[ok] Saved summary -> {out_dir}")
    print(f"[ok] Saved figures -> {fig_dir}")
    return 0


def main() -> int:
    os.chdir(ROOT)
    return run_analysis(ROOT)


if __name__ == "__main__":
    raise SystemExit(main())
