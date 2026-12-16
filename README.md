# DAS-DyGFormer: Dynamic Attention Steering with Continuous-Time Multi-Channel Memory

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/) [![PyTorch 2.x](https://img.shields.io/badge/PyTorch-2.x-ee4c2c.svg)](https://pytorch.org/) [![Tests](https://img.shields.io/badge/pytest-23%2F23%20passed-brightgreen.svg)](tests/) [![Built on DyGLib](https://img.shields.io/badge/Built%20on-DyGLib%20\(NeurIPS%202023\)-blueviolet.svg)](https://github.com/yule-BUAA/DyGLib)

**DAS-DyGFormer** (*Dynamic Attention-Steered DyGFormer*) is a parameter-efficient extension of the patch-based temporal transformer **DyGFormer** designed for directed, multi-channel continuous-time dynamic graphs. Built on top of [DyGLib](https://github.com/yule-BUAA/DyGLib), it augments multi-head self-attention with a **strictly causal ($t_k < t$), continuous-time exponential-decay pair memory** and **zero-initialized per-head attention steering** ($\gamma_{\text{self}}, \gamma_{\text{cross}}$) at a cost of only **+340 trainable parameters** ($+0.03\%$).

This repository archives the complete source code, 23 automated unit/causality tests, multi-protocol evaluation pipelines (**Random**, **Historical**, and **Inductive** negative sampling), saved JSON logs, aggregated LaTeX/Markdown tables, and 300-DPI figures across three dynamic graph benchmarks spanning distinct repetition regimes: **MathOverflow**, **SNAP Twitter Higgs**, and **UCI Messages**.

---

## Model Architecture

<p align="center"> <img src="figures/das_dygformer_architecture.png" alt="DAS-DyGFormer Architecture" width="100%" /> <br /> <em>Figure 1: End-to-end architecture of DAS-DyGFormer, combining the DyGFormer sequence patching backbone with a strictly causal continuous-time multi-channel pair memory and zero-initialized dynamic attention steering.</em> </p>

### Core Mechanism

1. **Strictly Causal Pair History Index ($t_k < t$):** `src/higgs/das_memory.py` maintains a vectorized, zero-leakage index of directed interactions for every node pair $(u, v)$ across channels $r \in \{1, \dots, R\}$.

2. **Continuous-Time Multi-Channel Decay Memory:** Aggregates beyond-window directed history with learnable channel weights $`w_r > 0`$ and decay rates $`\lambda_r = \text{softplus}(\tilde{\lambda}_r) > 0`$ (yielding interpretable half-lives $`\tau_{1/2}^{(r)} = \ln(2)/\lambda_r`$):

   $$
   M_{u \to v}(t) = \sum_{r=1}^{R} w_r \sum_{(u,v,t_k,r) \in \mathcal{H}_{<t}} \exp\big(-\lambda_r (t - t_k)\big), \qquad \phi(M) = \log(1 + M)
   $$

3. **Zero-Initialized Dynamic Attention Steering (DAS):** `src/higgs/das_dygformer.py` injects intra-sequence temporal recency $`B_{\text{self}}(t)`$ and cross-endpoint pair memory $`B_{\text{cross}}(u, v, t)`$ (plus optional static social prior $`\beta_{\text{static}} s_{u,v}`$ in Ablation A4) directly into Transformer attention logits:

   $$
   \text{Attn}^{(\ell,h)}(Q, K, V) = \text{softmax}\!\left(\frac{Q K^\top}{\sqrt{d_k}} + \gamma_{\text{self}}^{(\ell,h)} B_{\text{self}}(t) + \gamma_{\text{cross}}^{(\ell,h)} B_{\text{cross}}(u, v, t)\right) V
   $$

   Initializing $`\gamma_{\text{self}} = \gamma_{\text{cross}} = 0`$ guarantees exact mathematical equivalence to vanilla DyGFormer at step 0 and smooth gradient-guided steering.

4. **v1 $\to$ v2 Hard-Negative Remediation:** Diagnosed a severe Historical NS score-inversion collapse under random-only training (Higgs Historical AP: `33.03%` for DAS Full, `50.00%` for DyGFormer) and resolved it via **30% mixed causal historical negative training** and **harmonic AP validation selection**, lifting Higgs Historical AP to **`97.75%`** (`+64.72 pp`).

---

## Benchmark Datasets

All datasets use strict chronological **70/15/15** train/val/test splits with **10% held-out inductive nodes** and verified zero timestamp-boundary leakage.

| Dataset | Events | Nodes | Channels ($R$) | Static Graph | EdgeBank (inf) Rand AP | Structural Regime |
| --- | ---: | ---: | --- | --- | ---: | --- |
| **SNAP Twitter Higgs** | 563,069 | 304,691 | 3 (`RT`, `RE`, `MT`) | 9,910,172 follower ties | 55.91% | Ultra-sparse, viral burst |
| **MathOverflow** | 506,550 | 24,818 | 3 (`a2q`, `c2q`, `c2a`) | None | 77.23% | Moderate repetition, Q&A |
| **UCI Messages** | 59,835 | 1,899 | 1 (`ALL`) | None | 83.24% | High repetition, dense (3 seeds) |

---

## Experimental Results (v2)

All neural models are evaluated on identical pre-generated negative pools across **Random**, **Historical**, and **Inductive** negative sampling using pairwise **AP / AUC** and tie-safe $K=50$ candidate ranking (**MRR**, **Hits@10**).

### 1. MathOverflow (3-Channel, Seed 0)

DAS-DyGFormer delivers its largest gains on moderate-repetition multi-channel graphs, outperforming vanilla DyGFormer by **+5.82 pp Historical AP**, **+6.46 pp Inductive AP**, **+9.03 pp Historical MRR**, and **+13.07 to +14.37 pp Cold-Pair AP**, while surpassing GraphMixer in hard-negative MRR. Removing exponential decay (`A3: No Decay`) drops Historical MRR by **-6.33 pp**, confirming that continuous-time decay is the primary driver.

| Model | Rand AP | Rand MRR | Hist AP | Hist MRR | Ind AP | Ind MRR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| EdgeBank (inf) | 77.23 | 49.00 | 42.20 | 27.54 | 42.20 | 27.88 |
| Heuristic (Causal Recency+Role) | 94.92 | 81.76 | 92.04 | 57.44 | 91.75 | 57.82 |
| TGN | 79.67 | 32.59 | 57.16 | 11.51 | 57.23 | 11.60 |
| GraphMixer | **97.41** | **82.17** | **95.45** | 63.97 | **94.57** | 63.54 |
| DyGFormer (`A1: γ=0`) | 91.04 | 64.04 | 85.75 | 55.91 | 84.96 | 55.86 |
| DAS-DyGFormer (`A3: No Decay`) | 94.63 | 71.40 | 88.70 | 58.61 | 88.35 | 58.63 |
| DAS-DyGFormer (`A2: Untyped`) | 94.29 | 73.74 | 91.83 | **65.40** | 91.61 | **65.15** |
| **DAS-DyGFormer (Full)** | 94.31 | 73.31 | 91.57 | 64.94 | 91.42 | 64.67 |

<p align="center"> <img src="figures/mathoverflow_v2/fig3_ablation_and_fair_static.png" width="49%" alt="MathOverflow Ablation" /> <img src="figures/mathoverflow_v2/fig5_calibration_and_warm_cold.png" width="49%" alt="MathOverflow Calibration and Warm/Cold" /> </p>

### 2. SNAP Twitter Higgs (3-Channel + Static Follower Network, Seed 0)

Without external static priors, DAS-DyGFormer consistently improves **MRR** (`+0.44 / +0.63 / +0.77 pp`) and **Hits@10** (`+0.98 / +0.74 / +0.58 pp`) over DyGFormer across all three protocols, with concentrated gains on **Warm Pairs** (`+1.72 pp` Random AP, `+2.91 / +3.56 pp` Historical/Inductive MRR). Under fair static-prior evaluation, both models nearly double hard-negative MRR, with nonlinear feature fusion (`DyGFormer + Static Prior`) outperforming scalar attention-bias injection (`DAS A4`) due to lower logit overconfidence on cold pairs.

| Model | Rand AP | Rand MRR | Hist AP | Hist MRR | Ind AP | Ind MRR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Static GAT (Lower Bound) | 61.49 | 14.50 | 53.30 | 9.30 | 52.19 | 7.95 |
| GraphMixer | 91.61 | 69.69 | 91.74 | 36.17 | 90.01 | 34.13 |
| DyGFormer (`A1: γ=0`) | **92.47** | 71.76 | **98.06** | 36.11 | **97.77** | 34.22 |
| **DAS-DyGFormer (Full)** | 92.30 | **72.20** | 97.75 | **36.74** | 97.61 | **35.00** |
| *DyGFormer (+Static Prior)* | **97.76** | **88.45** | **98.23** | **64.48** | **98.13** | **63.75** |
| *DAS-DyGFormer (`A4: +Static`)* | 97.35 | 82.93 | 97.27 | 60.20 | 97.05 | 59.64 |

<p align="center"> <img src="figures/higgs_v2/fig2_model_comparison_protocols.png" width="49%" alt="Higgs Model Comparison" /> <img src="figures/higgs_v2/fig3_ablation_and_fair_static.png" width="49%" alt="Higgs Fair Static Prior" /> </p>

### 3. UCI Messages (Single-Channel, 3 Seeds: Mean ± Std)

On high-repetition UCI, DAS-DyGFormer matches DyGFormer in mean accuracy ($p > 0.28$), cuts Transductive Random AP seed variance by **$3.8\times$** ($\pm 0.50$ vs. $\pm 1.93$), and outperforms GraphMixer by **+17.69 pp Historical MRR** and **+21.82 pp Inductive MRR**.

| Model (3 Seeds) | Rand AP | Rand MRR | Hist AP | Hist MRR | Ind AP | Ind MRR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| TGN | 66.97 ± 1.41 | 30.89 ± 2.03 | 75.84 ± 2.57 | 28.92 ± 1.31 | 76.24 ± 2.01 | 27.90 ± 0.68 |
| GraphMixer | 92.03 ± 0.65 | 65.49 ± 1.63 | **92.66 ± 0.84** | 53.97 ± 0.73 | **91.75 ± 0.64** | 46.59 ± 0.27 |
| DyGFormer (`A1`) | 93.29 ± 0.90 | **76.70 ± 0.57** | 90.59 ± 0.18 | **72.00 ± 0.73** | 87.85 ± 0.26 | **68.66 ± 0.61** |
| **DAS-DyGFormer (Full)** | **93.69 ± 0.31** | 76.30 ± 0.50 | 90.58 ± 0.41 | 71.66 ± 0.41 | 87.97 ± 0.50 | 68.41 ± 0.62 |

Learned continuous-time decay half-lives align naturally with real-world domain tempo:

* **SNAP Twitter Higgs (viral news bursts):** **3.07 hours** ($\lambda_r = 0.23\,\text{h}^{-1}$, $w_r = 1.24$)
* **UCI Messages (campus messaging):** **3.29 ± 0.02 hours** ($\lambda = 0.21\,\text{h}^{-1}$, $w = 1.13 \pm 0.01$)
* **MathOverflow (technical Q&A threads):** **3.84–4.16 hours** ($\lambda_r = 0.17\text{--}0.18\,\text{h}^{-1}$, $w_r = 1.20\text{--}1.25$)

---

## Repository Structure

```text
das-dygformer-higgs/
├── src/higgs/
│   ├── das_memory.py              # CausalDirectedPairIndex, MultiChannelCausalMemory, StaticSocialPrior
│   ├── das_dygformer.py           # DASDyGFormer with zero-init per-head attention steering
│   ├── static_prior_wrappers.py   # Fair Static-Prior wrappers for DyGFormer & GraphMixer
│   ├── static_gat.py              # Train-only Static GAT lower bound
│   ├── eval_protocol.py           # Deterministic Random / Historical / Inductive negative protocol
│   └── ranking_metrics.py         # Tie-safe K-negative MRR and Hits@K
├── scripts/
│   ├── train_higgs.py             # Unified trainer for all models & datasets (v2 mixed NS + harmonic selection)
│   ├── run_edgebank_and_heuristics.py
│   ├── analyze_results.py         # Multi-seed aggregator, LaTeX/Markdown tables, and 5 publication figures
│   ├── preprocess_higgs.py & prepare_extra_datasets.py
│   └── make_higgs_negatives.py & make_ranking_negatives.py
├── tests/
│   ├── test_das_correctness.py    # Strict causality, zero-init equivalence, gradients, ablations
│   └── test_eval_protocol.py      # Split integrity and negative-sampling verification
├── outputs/                       # Saved JSON reports, Markdown summaries, and LaTeX tables (uci/mathoverflow/higgs)
├── figures/
│   ├── das_dygformer_architecture.png
│   ├── higgs_v2/                  # 5 publication-ready plots (PDF & PNG)
│   ├── mathoverflow_v2/           # 5 publication-ready plots (PDF & PNG)
│   └── uci_v2/                    # 5 publication-ready plots (PDF & PNG)
└── models/, utils/                # Upstream DyGLib backbone modules
```

---

## Quickstart & Reproduction

### 1. Environment Setup

```bash
git clone https://github.com/MR-ARMA/das-dygformer-higgs.git
cd das-dygformer-higgs
pip install torch numpy pandas scikit-learn scipy matplotlib pytest tabulate
```

### 2. Run Unit & Causality Tests

```bash
pytest tests/test_das_correctness.py tests/test_eval_protocol.py -q
# Expected: 23 passed
```

### 3. Train & Evaluate DAS-DyGFormer (Example: MathOverflow)

```bash
python scripts/train_higgs.py \
  --dataset mathoverflow \
  --model DASDyGFormer --das-mode full \
  --seed 0 --run-name v2_dasdygformer_seed0 \
  --out-root outputs/mathoverflow/runs_v2 \
  --ckpt-root checkpoints/mathoverflow/runs_v2 \
  --epochs 15 --patience 4 --batch-size 200 --eval-batch-size 512 \
  --train-hist-neg-ratio 0.3 --selection-metric harmonic_ap \
  --extra-val-strategies historical \
  --test-strategies random historical inductive \
  --eval-test
```

### 4. Regenerate Tables & Figures from Saved Results

All v2 JSON logs are already committed in `outputs/*/runs_v2/`. To regenerate Markdown/LaTeX tables and all 5 figures for any dataset (`higgs`, `mathoverflow`, or `uci`):

```bash
python scripts/analyze_results.py \
  --dataset mathoverflow \
  --runs-dir outputs/mathoverflow/runs_v2 \
  --out-dir outputs/mathoverflow/analysis_v2 \
  --fig-dir figures/mathoverflow_v2
```

---

## Acknowledgments

This project builds upon [DyGLib](https://github.com/yule-BUAA/DyGLib) and incorporates baseline implementations inspired by [TGN](https://github.com/twitter-research/tgn), [GraphMixer](https://github.com/CongWeilin/GraphMixer), and [EdgeBank](https://github.com/fpour/DGB). Datasets are sourced from [SNAP](https://snap.stanford.edu/data/) (Twitter Higgs, MathOverflow) and [DGB](https://zenodo.org/record/7213796) (UCI).

## Citation

```bibtex
@misc{mahdizadeh2026dasdygformer,
  title={DAS-DyGFormer: Dynamic Attention Steering with Continuous-Time Multi-Channel Memory for Temporal Link Prediction},
  author={Mahdizadeh, Alireza},
  year={2026},
  howpublished={\url{https://github.com/MR-ARMA/das-dygformer-higgs}}
}

@inproceedings{yu2023towards,
  title={Towards Better Dynamic Graph Learning: New Architecture and Unified Library},
  author={Yu, Le and Sun, Leilei and Du, Bowen and Lv, Weifeng},
  booktitle={Advances in Neural Information Processing Systems (NeurIPS)},
  year={2023}
}
```
