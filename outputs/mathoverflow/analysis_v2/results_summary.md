# DAS-DyGFormer on Mathoverflow — Aggregated Experimental Results

## Test Performance — Random Negative Sampling (% Mean ± Std)

| Model | Seeds | All AP | Trans. AP | New-Node AP | All AUC | All MRR | All Hits@10 |
|---|---:|---:|---:|---:|---:|---:|---:|
| EdgeBank (inf) | 1 | 77.23 | 85.75 | 72.76 | 77.86 | 49.00 | 57.15 |
| EdgeBank (tw) | 1 | 64.17 | 66.02 | 63.19 | 64.17 | 31.16 | 28.43 |
| Heuristic (Causal Recency+Role) | 1 | 94.92 | 97.19 | 93.63 | 92.26 | 81.76 | 87.73 |
| GraphMixer | 1 | 97.41 | 97.87 | 97.15 | 97.05 | 82.17 | 94.52 |
| TGN | 1 | 79.67 | 90.24 | 73.26 | 77.23 | 32.59 | 67.83 |
| DyGFormer (A1: γ=0) | 1 | 91.04 | 94.81 | 88.90 | 88.58 | 64.04 | 79.69 |
| DAS-DyGFormer (A2: Untyped) | 1 | 94.29 | 96.43 | 93.03 | 93.01 | 73.74 | 86.90 |
| DAS-DyGFormer (A3: No Decay) | 1 | 94.63 | 97.04 | 93.18 | 93.69 | 71.40 | 88.41 |
| DAS-DyGFormer (Full) | 1 | 94.31 | 96.46 | 93.04 | 93.07 | 73.31 | 87.15 |

## Test Performance — Historical Negative Sampling (% Mean ± Std)

| Model | Seeds | All AP | Trans. AP | New-Node AP | All AUC | All MRR | All Hits@10 |
|---|---:|---:|---:|---:|---:|---:|---:|
| EdgeBank (inf) | 1 | 42.20 | 44.60 | 41.56 | 28.52 | 27.54 | 51.94 |
| EdgeBank (tw) | 1 | 64.15 | 66.00 | 63.18 | 64.16 | 30.82 | 28.43 |
| Heuristic (Causal Recency+Role) | 1 | 92.04 | 94.19 | 90.87 | 90.14 | 57.44 | 79.44 |
| GraphMixer | 1 | 95.45 | 95.99 | 95.17 | 94.21 | 63.97 | 82.32 |
| TGN | 1 | 57.16 | 68.52 | 50.76 | 54.33 | 11.51 | 23.35 |
| DyGFormer (A1: γ=0) | 1 | 85.75 | 90.08 | 83.27 | 83.67 | 55.91 | 68.77 |
| DAS-DyGFormer (A2: Untyped) | 1 | 91.83 | 93.84 | 90.75 | 89.65 | 65.40 | 76.17 |
| DAS-DyGFormer (A3: No Decay) | 1 | 88.70 | 91.33 | 87.29 | 86.29 | 58.61 | 71.14 |
| DAS-DyGFormer (Full) | 1 | 91.57 | 93.52 | 90.52 | 89.37 | 64.94 | 75.48 |

## Test Performance — Inductive Negative Sampling (% Mean ± Std)

| Model | Seeds | All AP | Trans. AP | New-Node AP | All AUC | All MRR | All Hits@10 |
|---|---:|---:|---:|---:|---:|---:|---:|
| EdgeBank (inf) | 1 | 42.20 | 44.60 | 41.56 | 28.52 | 27.88 | 53.25 |
| EdgeBank (tw) | 1 | 64.11 | 65.92 | 63.16 | 64.14 | 30.85 | 28.43 |
| Heuristic (Causal Recency+Role) | 1 | 91.75 | 93.96 | 90.54 | 89.91 | 57.82 | 79.38 |
| GraphMixer | 1 | 94.57 | 95.27 | 94.19 | 92.95 | 63.54 | 81.65 |
| TGN | 1 | 57.23 | 68.20 | 51.02 | 54.94 | 11.60 | 24.05 |
| DyGFormer (A1: γ=0) | 1 | 84.96 | 89.51 | 82.35 | 82.61 | 55.86 | 68.35 |
| DAS-DyGFormer (A2: Untyped) | 1 | 91.61 | 93.60 | 90.54 | 89.31 | 65.15 | 75.92 |
| DAS-DyGFormer (A3: No Decay) | 1 | 88.35 | 91.03 | 86.90 | 85.75 | 58.63 | 71.11 |
| DAS-DyGFormer (Full) | 1 | 91.42 | 93.37 | 90.37 | 89.10 | 64.67 | 74.90 |

## DAS-DyGFormer (Full) vs. Vanilla DyGFormer (A1)

| Strategy | Partition | Δ AP (pp) | p (t-test / Wilc.) | Δ AUC (pp) | Δ MRR (pp) | p_MRR | Δ Hits@10 (pp) |
|---|---|---:|---:|---:|---:|---:|---:|
| random | all | +3.27 | — | +4.49 | +9.27 | — | +7.46 |
| random | transductive | +1.65 | — | +2.47 | +4.60 | — | +5.10 |
| random | new_node | +4.14 | — | +5.37 | +11.68 | — | +8.69 |
| historical | all | +5.82 | — | +5.71 | +9.03 | — | +6.71 |
| historical | transductive | +3.44 | — | +3.65 | +3.30 | — | +4.04 |
| historical | new_node | +7.25 | — | +6.78 | +12.01 | — | +8.09 |
| inductive | all | +6.46 | — | +6.49 | +8.82 | — | +6.55 |
| inductive | transductive | +3.86 | — | +4.26 | +3.17 | — | +3.89 |
| inductive | new_node | +8.01 | — | +7.65 | +11.74 | — | +7.93 |

## Stratified Analysis — Warm vs. Cold Pairs & Interaction Channels (AP %)

| Model | Strategy | Warm AP | Cold AP | Warm MRR | Cold MRR | a2q AP | c2q AP | c2a AP |
|---|---|---:|---:|---:|---:| ---:| ---:| ---:|
| EdgeBank (inf) | random | 98.58 | 50.00 | — | — | 65.31 | 78.44 | 81.77 |
| EdgeBank (tw) | random | 74.84 | 50.00 | — | — | 55.21 | 66.45 | 65.60 |
| Heuristic (Causal Recency+Role) | random | 97.71 | 89.84 | — | — | 88.55 | 94.12 | 98.55 |
| GraphMixer | random | 99.24 | 94.06 | 91.55 | 69.66 | 93.47 | 97.56 | 98.67 |
| TGN | random | 85.90 | 70.09 | 39.48 | 23.42 | 73.82 | 76.48 | 86.68 |
| DyGFormer (A1: γ=0) | random | 96.73 | 80.38 | 83.06 | 38.68 | 80.00 | 90.87 | 95.57 |
| DAS-DyGFormer (A2: Untyped) | random | 97.47 | 88.46 | 86.16 | 57.17 | 87.92 | 94.38 | 96.76 |
| DAS-DyGFormer (A3: No Decay) | random | 97.90 | 88.62 | 83.82 | 54.84 | 88.35 | 94.51 | 97.31 |
| DAS-DyGFormer (Full) | random | 97.50 | 88.41 | 85.77 | 56.68 | 88.02 | 94.41 | 96.75 |
| EdgeBank (inf) | historical | 50.00 | 50.00 | — | — | 41.67 | 42.46 | 43.23 |
| EdgeBank (tw) | historical | 74.83 | 50.00 | — | — | 55.19 | 66.43 | 65.59 |
| Heuristic (Causal Recency+Role) | historical | 95.94 | 85.63 | — | — | 83.60 | 91.35 | 96.52 |
| GraphMixer | historical | 98.35 | 91.21 | 73.60 | 51.12 | 90.84 | 95.44 | 97.61 |
| TGN | historical | 64.00 | 47.31 | 14.41 | 7.66 | 50.32 | 55.27 | 63.26 |
| DyGFormer (A1: γ=0) | historical | 93.37 | 72.12 | 75.71 | 29.51 | 71.86 | 85.36 | 91.64 |
| DAS-DyGFormer (A2: Untyped) | historical | 95.93 | 85.54 | 79.66 | 46.39 | 84.99 | 91.64 | 95.16 |
| DAS-DyGFormer (A3: No Decay) | historical | 93.97 | 80.56 | 73.18 | 39.17 | 79.16 | 88.57 | 93.08 |
| DAS-DyGFormer (Full) | historical | 95.73 | 85.19 | 79.42 | 45.63 | 84.57 | 91.41 | 94.94 |
| EdgeBank (inf) | inductive | 50.00 | 50.00 | — | — | 41.67 | 42.46 | 43.23 |
| EdgeBank (tw) | inductive | 74.78 | 50.00 | — | — | 55.17 | 66.41 | 65.52 |
| Heuristic (Causal Recency+Role) | inductive | 95.73 | 85.13 | — | — | 83.34 | 91.13 | 96.18 |
| GraphMixer | inductive | 97.93 | 89.62 | 73.21 | 50.64 | 89.26 | 94.60 | 97.02 |
| TGN | inductive | 64.01 | 47.50 | 14.47 | 7.78 | 50.61 | 55.28 | 63.31 |
| DyGFormer (A1: γ=0) | inductive | 92.98 | 70.56 | 75.68 | 29.41 | 70.51 | 84.63 | 91.05 |
| DAS-DyGFormer (A2: Untyped) | inductive | 95.81 | 85.19 | 79.51 | 46.01 | 84.63 | 91.48 | 94.95 |
| DAS-DyGFormer (A3: No Decay) | inductive | 93.77 | 79.92 | 73.17 | 39.24 | 78.73 | 88.26 | 92.77 |
| DAS-DyGFormer (Full) | inductive | 95.65 | 84.93 | 79.06 | 45.48 | 84.29 | 91.32 | 94.79 |

## Calibration & Score Inversion Audit (Lower Inversion Rate Is Better)

| Model | Strategy | Pos Logit Mean | Neg Logit Mean | Logit Margin | Paired Inversion (%) |
|---|---|---:|---:|---:|---:|
| GraphMixer | random | 3.16 | -3.38 | 6.54 | 3.25 |
| TGN | random | 0.16 | -0.28 | 0.44 | 22.58 |
| DyGFormer (A1: γ=0) | random | 2.11 | -1.00 | 3.11 | 12.98 |
| DAS-DyGFormer (A2: Untyped) | random | 2.70 | -1.76 | 4.46 | 7.39 |
| DAS-DyGFormer (A3: No Decay) | random | 2.37 | -2.15 | 4.52 | 6.59 |
| DAS-DyGFormer (Full) | random | 2.63 | -1.72 | 4.35 | 7.30 |
| GraphMixer | historical | 3.16 | -2.42 | 5.58 | 5.88 |
| TGN | historical | 0.16 | 0.12 | 0.04 | 45.60 |
| DyGFormer (A1: γ=0) | historical | 2.11 | -0.95 | 3.06 | 16.33 |
| DAS-DyGFormer (A2: Untyped) | historical | 2.70 | -1.62 | 4.32 | 10.39 |
| DAS-DyGFormer (A3: No Decay) | historical | 2.37 | -1.19 | 3.56 | 13.71 |
| DAS-DyGFormer (Full) | historical | 2.63 | -1.54 | 4.17 | 10.63 |
| GraphMixer | inductive | 3.16 | -2.15 | 5.31 | 6.89 |
| TGN | inductive | 0.16 | 0.10 | 0.05 | 45.16 |
| DyGFormer (A1: γ=0) | inductive | 2.11 | -0.85 | 2.96 | 17.40 |
| DAS-DyGFormer (A2: Untyped) | inductive | 2.70 | -1.57 | 4.26 | 10.54 |
| DAS-DyGFormer (A3: No Decay) | inductive | 2.37 | -1.11 | 3.48 | 14.15 |
| DAS-DyGFormer (Full) | inductive | 2.63 | -1.49 | 4.12 | 10.82 |

## Computational Efficiency & Resource Profile

| Model | Trainable Params | Mean Epoch (s) | Infer (ms / 512 pairs) | Peak VRAM (GiB) |
|---|---:|---:|---:|---:|
| GraphMixer | 642,501 | 156.8 | 85.7 | 1.69 |
| TGN | 963,969 | 99.6 | 57.7 | 1.92 |
| DyGFormer (A1: γ=0) | 1,087,035 | 314.9 | 242.1 | 1.29 |
| DAS-DyGFormer (A2: Untyped) | 1,087,371 | 748.2 | 509.3 | 1.31 |
| DAS-DyGFormer (A3: No Decay) | 1,087,372 | 663.5 | 494.4 | 1.30 |
| DAS-DyGFormer (Full) | 1,087,375 | 759.3 | 489.4 | 1.31 |

## Learned DAS-DyGFormer Continuous-Time Memory Dynamics (Full Model)

| Channel | Learned λ_r (hour⁻¹) | Half-Life ln(2)/λ_r (hours) | Learned Weight w_r |
|---|---:|---:|---:|
| a2q | 0.17 | 4.00 | 1.23 |
| c2q | 0.17 | 4.16 | 1.25 |
| c2a | 0.18 | 3.84 | 1.20 |

## DAS-DyGFormer Attention Diagnostics (Positive vs. Historical Negative Queries)

| Layer | Pos Entropy | Hist-Neg Entropy | Pos src→dst Mass | Hist-Neg src→dst Mass |
|---|---:|---:|---:|---:|
| Layer 0 | 3.552 | 3.606 | 49.39 | 47.72 |
| Layer 1 | 3.988 | 3.898 | 51.75 | 52.30 |

