# DAS-DyGFormer on UCI — Aggregated Experimental Results

## Test Performance — Random Negative Sampling (% Mean ± Std)

| Model | Seeds | All AP | Trans. AP | New-Node AP | All AUC | All MRR | All Hits@10 |
|---|---:|---:|---:|---:|---:|---:|---:|
| EdgeBank (inf) | 1 | 83.24 | 84.50 | 82.60 | 84.40 | 52.76 | 71.29 |
| EdgeBank (tw) | 1 | 58.36 | 55.90 | 59.63 | 58.41 | 19.97 | 16.90 |
| Heuristic (Causal Recency+Role) | 1 | 92.55 | 91.60 | 93.15 | 89.37 | 73.93 | 85.62 |
| GraphMixer | 3 | 92.03 ± 0.65 | 90.09 ± 0.99 | 92.94 ± 0.50 | 90.43 ± 0.75 | 65.49 ± 1.63 | 85.06 ± 1.78 |
| TGN | 3 | 66.97 ± 1.41 | 65.15 ± 1.94 | 67.86 ± 1.25 | 63.07 ± 2.95 | 30.89 ± 2.03 | 46.70 ± 4.92 |
| DyGFormer (A1: γ=0) | 3 | 93.29 ± 0.90 | 92.13 ± 1.93 | 93.77 ± 0.47 | 91.85 ± 0.67 | 76.70 ± 0.57 | 82.81 ± 0.45 |
| DAS-DyGFormer (Full) | 3 | 93.69 ± 0.31 | 93.64 ± 0.50 | 93.71 ± 0.29 | 91.80 ± 0.37 | 76.30 ± 0.50 | 82.10 ± 0.59 |

## Test Performance — Historical Negative Sampling (% Mean ± Std)

| Model | Seeds | All AP | Trans. AP | New-Node AP | All AUC | All MRR | All Hits@10 |
|---|---:|---:|---:|---:|---:|---:|---:|
| EdgeBank (inf) | 1 | 44.03 | 44.57 | 43.76 | 35.65 | 35.75 | 70.45 |
| EdgeBank (tw) | 1 | 58.45 | 56.03 | 59.69 | 58.45 | 19.81 | 16.90 |
| Heuristic (Causal Recency+Role) | 1 | 94.08 | 92.66 | 94.79 | 92.57 | 65.95 | 79.00 |
| GraphMixer | 3 | 92.66 ± 0.84 | 91.08 ± 1.06 | 93.43 ± 0.71 | 90.13 ± 1.26 | 53.97 ± 0.73 | 80.47 ± 1.71 |
| TGN | 3 | 75.84 ± 2.57 | 73.90 ± 2.59 | 76.74 ± 2.83 | 70.26 ± 3.74 | 28.92 ± 1.31 | 41.87 ± 4.30 |
| DyGFormer (A1: γ=0) | 3 | 90.59 ± 0.18 | 90.68 ± 0.28 | 90.54 ± 0.15 | 88.65 ± 0.45 | 72.00 ± 0.73 | 80.54 ± 0.60 |
| DAS-DyGFormer (Full) | 3 | 90.58 ± 0.41 | 90.50 ± 0.48 | 90.62 ± 0.39 | 88.61 ± 0.52 | 71.66 ± 0.41 | 79.91 ± 0.31 |

## Test Performance — Inductive Negative Sampling (% Mean ± Std)

| Model | Seeds | All AP | Trans. AP | New-Node AP | All AUC | All MRR | All Hits@10 |
|---|---:|---:|---:|---:|---:|---:|---:|
| EdgeBank (inf) | 1 | 44.03 | 44.57 | 43.76 | 35.65 | 33.10 | 71.01 |
| EdgeBank (tw) | 1 | 58.45 | 56.03 | 59.69 | 58.45 | 19.71 | 16.90 |
| Heuristic (Causal Recency+Role) | 1 | 92.89 | 91.04 | 93.79 | 91.02 | 62.83 | 76.05 |
| GraphMixer | 3 | 91.75 ± 0.64 | 89.61 ± 0.83 | 92.75 ± 0.54 | 89.31 ± 0.98 | 46.59 ± 0.27 | 74.82 ± 0.96 |
| TGN | 3 | 76.24 ± 2.01 | 74.76 ± 2.77 | 76.96 ± 2.04 | 71.03 ± 3.09 | 27.90 ± 0.68 | 42.06 ± 2.41 |
| DyGFormer (A1: γ=0) | 3 | 87.85 ± 0.26 | 87.83 ± 0.31 | 87.87 ± 0.27 | 85.58 ± 0.48 | 68.66 ± 0.61 | 80.28 ± 0.68 |
| DAS-DyGFormer (Full) | 3 | 87.97 ± 0.50 | 87.82 ± 0.60 | 88.04 ± 0.45 | 85.70 ± 0.61 | 68.41 ± 0.62 | 79.85 ± 0.39 |

## DAS-DyGFormer (Full) vs. Vanilla DyGFormer (A1)

| Strategy | Partition | Δ AP (pp) | p (t-test / Wilc.) | Δ AUC (pp) | Δ MRR (pp) | p_MRR | Δ Hits@10 (pp) |
|---|---|---:|---:|---:|---:|---:|---:|
| random | all | +0.41 | 0.551 / 0.750 | -0.05 | -0.40 | 0.549 | -0.71 |
| random | transductive | +1.51 | 0.281 / 0.500 | +0.34 | -0.53 | 0.358 | -0.87 |
| random | new_node | -0.05 | 0.903 / 0.750 | -0.23 | -0.34 | 0.655 | -0.62 |
| historical | all | -0.01 | 0.981 / 1.000 | -0.04 | -0.34 | 0.620 | -0.62 |
| historical | transductive | -0.18 | 0.318 / 0.500 | -0.26 | -0.29 | 0.552 | -0.69 |
| historical | new_node | +0.08 | 0.765 / 1.000 | +0.06 | -0.36 | 0.655 | -0.59 |
| inductive | all | +0.11 | 0.774 / 1.000 | +0.12 | -0.26 | 0.701 | -0.43 |
| inductive | transductive | -0.01 | 0.971 / 1.000 | -0.03 | -0.26 | 0.619 | -0.24 |
| inductive | new_node | +0.17 | 0.671 / 1.000 | +0.20 | -0.25 | 0.733 | -0.52 |

## Stratified Analysis — Warm vs. Cold Pairs & Interaction Channels (AP %)

| Model | Strategy | Warm AP | Cold AP | Warm MRR | Cold MRR |
|---|---|---:|---:|---:|---:|
| EdgeBank (inf) | random | 97.20 | 50.00 | — | — |
| EdgeBank (tw) | random | 61.79 | 50.00 | — | — |
| Heuristic (Causal Recency+Role) | random | 94.71 | 84.66 | — | — |
| GraphMixer | random | 95.24 ± 0.46 | 81.76 ± 1.29 | 74.02 ± 1.62 | 44.31 ± 1.66 |
| TGN | random | 69.56 ± 1.45 | 58.87 ± 1.46 | 36.44 ± 2.35 | 17.10 ± 1.24 |
| DyGFormer (A1: γ=0) | random | 97.49 ± 0.40 | 75.50 ± 2.33 | 90.39 ± 0.60 | 42.71 ± 0.56 |
| DAS-DyGFormer (Full) | random | 97.64 ± 0.17 | 76.39 ± 0.94 | 90.26 ± 0.55 | 41.64 ± 0.53 |
| EdgeBank (inf) | historical | 50.00 | 50.00 | — | — |
| EdgeBank (tw) | historical | 61.85 | 50.00 | — | — |
| Heuristic (Causal Recency+Role) | historical | 95.61 | 88.91 | — | — |
| GraphMixer | historical | 95.67 ± 0.63 | 83.91 ± 1.48 | 61.55 ± 0.79 | 35.13 ± 0.58 |
| TGN | historical | 78.12 ± 2.75 | 69.54 ± 2.27 | 34.21 ± 1.49 | 15.78 ± 0.90 |
| DyGFormer (A1: γ=0) | historical | 95.13 ± 0.15 | 75.47 ± 1.56 | 85.86 ± 0.85 | 37.59 ± 0.49 |
| DAS-DyGFormer (Full) | historical | 95.22 ± 0.28 | 74.81 ± 1.25 | 85.74 ± 0.59 | 36.70 ± 0.33 |
| EdgeBank (inf) | inductive | 50.00 | 50.00 | — | — |
| EdgeBank (tw) | inductive | 61.85 | 50.00 | — | — |
| Heuristic (Causal Recency+Role) | inductive | 94.87 | 86.42 | — | — |
| GraphMixer | inductive | 94.89 ± 0.50 | 82.63 ± 1.06 | 53.63 ± 0.36 | 29.13 ± 0.15 |
| TGN | inductive | 78.60 ± 2.31 | 69.57 ± 1.33 | 32.95 ± 0.74 | 15.35 ± 0.62 |
| DyGFormer (A1: γ=0) | inductive | 93.37 ± 0.24 | 69.13 ± 2.14 | 81.83 ± 0.72 | 35.98 ± 0.43 |
| DAS-DyGFormer (Full) | inductive | 93.56 ± 0.31 | 68.61 ± 1.66 | 81.79 ± 0.75 | 35.16 ± 0.36 |

## Calibration & Score Inversion Audit (Lower Inversion Rate Is Better)

| Model | Strategy | Pos Logit Mean | Neg Logit Mean | Logit Margin | Paired Inversion (%) |
|---|---|---:|---:|---:|---:|
| GraphMixer | random | 0.52 ± 0.10 | -2.73 ± 0.29 | 3.26 ± 0.19 | 8.91 ± 0.69 |
| TGN | random | -0.05 ± 0.05 | -0.16 ± 0.12 | 0.11 ± 0.08 | 29.99 ± 4.01 |
| DyGFormer (A1: γ=0) | random | 1.93 ± 0.06 | -1.44 ± 0.02 | 3.37 ± 0.04 | 9.96 ± 0.26 |
| DAS-DyGFormer (Full) | random | 1.93 ± 0.15 | -1.39 ± 0.07 | 3.32 ± 0.15 | 10.28 ± 0.35 |
| GraphMixer | historical | 0.52 ± 0.10 | -2.59 ± 0.35 | 3.12 ± 0.25 | 9.88 ± 1.36 |
| TGN | historical | -0.05 ± 0.05 | -0.18 ± 0.13 | 0.14 ± 0.09 | 30.03 ± 3.89 |
| DyGFormer (A1: γ=0) | historical | 1.93 ± 0.06 | -1.06 ± 0.15 | 2.98 ± 0.09 | 11.13 ± 0.40 |
| DAS-DyGFormer (Full) | historical | 1.93 ± 0.15 | -1.04 ± 0.04 | 2.97 ± 0.16 | 11.13 ± 0.50 |
| GraphMixer | inductive | 0.52 ± 0.10 | -2.54 ± 0.32 | 3.07 ± 0.22 | 10.72 ± 0.85 |
| TGN | inductive | -0.05 ± 0.05 | -0.19 ± 0.14 | 0.14 ± 0.09 | 28.72 ± 3.09 |
| DyGFormer (A1: γ=0) | inductive | 1.93 ± 0.06 | -0.79 ± 0.16 | 2.72 ± 0.10 | 14.29 ± 0.50 |
| DAS-DyGFormer (Full) | inductive | 1.93 ± 0.15 | -0.79 ± 0.05 | 2.72 ± 0.16 | 14.20 ± 0.70 |

## Computational Efficiency & Resource Profile

| Model | Trainable Params | Mean Epoch (s) | Infer (ms / 512 pairs) | Peak VRAM (GiB) |
|---|---:|---:|---:|---:|
| GraphMixer | 642,501 | 31.2 ± 0.6 | 108.0 ± 3.0 | 0.93 ± 0.00 |
| TGN | 963,969 | 6.4 ± 0.1 | 14.9 ± 0.7 | 0.26 ± 0.00 |
| DyGFormer (A1: γ=0) | 1,087,035 | 39.9 ± 0.8 | 237.1 ± 9.9 | 0.98 ± 0.00 |
| DAS-DyGFormer (Full) | 1,087,371 | 119.4 ± 4.8 | 634.5 ± 11.0 | 1.01 ± 0.00 |

## Learned DAS-DyGFormer Continuous-Time Memory Dynamics (Full Model)

| Channel | Learned λ_r (hour⁻¹) | Half-Life ln(2)/λ_r (hours) | Learned Weight w_r |
|---|---:|---:|---:|
| ALL | 0.21 ± 0.00 | 3.29 ± 0.02 | 1.13 ± 0.01 |

## DAS-DyGFormer Attention Diagnostics (Positive vs. Historical Negative Queries)

| Layer | Pos Entropy | Hist-Neg Entropy | Pos src→dst Mass | Hist-Neg src→dst Mass |
|---|---:|---:|---:|---:|
| Layer 0 | 3.529 ± 0.071 | 3.561 ± 0.054 | 46.26 ± 0.46 | 46.43 ± 0.78 |
| Layer 1 | 2.090 ± 0.038 | 1.783 ± 0.315 | 47.76 ± 1.08 | 49.76 ± 1.59 |

