# MIKASA-VLA Auto-Generated Experiment Tables (EL4033 Group 3)

### T1. Main Results — Tier A Pooled (n = 60 paired rollouts/method)

| Method | SR (%) [95% CI] | Placement (cm) | Sep. err. (cm) | Max tilt (deg) | Tension imb. (%) | Droop M6 (cm) | Time (s) | Compute (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| C-Priv (oracle) | 100.0 [94.0, 100.0] | 3.51 ± 1.30 | 0.00 ± 0.00 | 0.01 ± 0.00 | 0.0 ± 0.0 | 4.74 ± 0.64 | 14.7 ± 0.0 | 0.02 ± 0.00 |
| C-CV | **100.0 [94.0, 100.0]** | **3.66 ± 1.37** | 0.14 ± 0.00 | **0.01 ± 0.01** | **0.0 ± 0.0** | **4.75 ± 0.63** | 14.7 ± 0.0 | 0.05 ± 0.01 |
| V-Naive | 31.7 [21.3, 44.2] | 4.09 ± 1.63 | 0.22 ± 0.06 | 0.39 ± 0.32 | 0.8 ± 0.7 | 15.81 ± 8.02 | 13.8 ± 0.5 | 385.13 ± 10.48 |
| V-Guided | 95.0 [86.3, 98.3] | 3.95 ± 1.95 | **0.13 ± 0.03** | 0.29 ± 0.23 | 0.4 ± 0.4 | 13.59 ± 4.43 | **13.5 ± 0.7** | 383.75 ± 3.93 |

### T1b. Paired Comparisons — Tier A Pooled (Δ = A − B on shared seeds)

| Comparison (A vs B) | ΔSR (pp) | McNemar b / c | p-value | ΔSep. (cm) [95% CI] | ΔTilt (deg) [95% CI] | ΔM6 (cm) [95% CI] | Pairs (carry/succ) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| V-Guided vs V-Naive | +63.3 | 39 / 1 | <0.001 | -0.09 [-0.10, -0.07] | -0.09 [-0.18, -0.02] | -2.22 [-3.25, -1.25] | 60 / 18 |
| V-Guided vs C-CV | -5.0 | 0 / 3 | 0.250 | -0.01 [-0.02, -0.00] | +0.28 [0.23, 0.34] | +8.84 [7.91, 9.81] | 60 / 57 |
| C-CV vs C-Priv | +0.0 | 0 / 0 | 1.000 | +0.14 [0.14, 0.14] | +0.01 [0.00, 0.01] | +0.01 [0.01, 0.01] | 60 / 60 |

### A1. Tier A Per-Cell Success Rate (k / 10) & M9 Failure Breakdown

| Cell | C-Priv | C-CV | V-Naive | V-Guided |
| :--- | :---: | :---: | :---: | :---: |
| A_m0.2_blue | 10/10 | 10/10 | 9/10 | 9/10 |
| A_m0.2_red | 10/10 | 10/10 | 10/10 | 10/10 |
| A_m0.4_blue | 10/10 | 10/10 | 0/10 | 9/10 |
| A_m0.4_red | 10/10 | 10/10 | 0/10 | 9/10 |
| A_m0.6_blue | 10/10 | 10/10 | 0/10 | 10/10 |
| A_m0.6_red | 10/10 | 10/10 | 0/10 | 10/10 |

**M9 Failure Mode Counts (Tier A):**

| Method | missed_latch | hurdle_collision | drop_unlatch | wrong_pad | uav_collision | placement_oob | timeout |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| C-Priv | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| C-CV | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| V-Naive | 0 | 40 | 0 | 0 | 0 | 1 | 0 |
| V-Guided | 0 | 0 | 0 | 0 | 0 | 3 | 0 |

### T2. Tier B Held-Out Stress & Robustness (n = 10 seeds/condition; format: SR% / Droop M6 cm)

| Condition | C-Priv | C-CV | V-Naive | V-Guided |
| :--- | :---: | :---: | :---: | :---: |
| Tier A reference (pooled) | 100% / 4.7 | 100% / 4.8 | 32% / 15.8 | 95% / 13.6 |
| OOD Mass 0.8 kg | 100% / 6.4 | 100% / 6.4 | 0% / 26.9 | 0% / 28.4 |
| OOD Mass 1.0 kg | 100% / 7.2 | 100% / 7.2 | 0% / 17.8 | 0% / 39.9 |
| OOD Offset ± 0.30 m / ± 25° | 100% / 4.6 | 100% / 4.7 | 0% / 13.2 | 90% / 13.5 |
| Mid-Flight Pad Switch | 100% / 4.8 | 100% / 4.8 | 0% / 13.5 | 100% / 13.6 |
| Camera Noise L1 (σ=0.02) | N/A† | 100% / 4.6 | 0% / 13.8 | 80% / 13.7 |
| Camera Noise L2 (σ=0.05) | N/A† | 100% / 4.6 | 0% / 13.4 | 80% / 13.5 |

**M9 Failure Mode Counts (Tier B):**

| Method | missed_latch | hurdle_collision | drop_unlatch | wrong_pad | uav_collision | placement_oob | timeout |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| C-Priv | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| C-CV | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| V-Naive | 0 | 40 | 0 | 0 | 0 | 0 | 20 |
| V-Guided | 0 | 20 | 0 | 0 | 0 | 5 | 0 |

### T3. Φ_coop Ablation (Tier A seeds 1000..1004 n = 30 + Tier B 0.8 kg n = 10)

| Variant | SR Tier A (%) [CI] | Sep. (cm) | Tilt (deg) | Droop M6 (cm) | Imb. (%) | SR Tier B 0.8kg (%) | Hook (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| V-Naive | 33.3 [19.2, 51.2] | 0.22 ± 0.06 | 0.45 ± 0.38 | 15.80 ± 8.11 | 0.8 ± 0.7 | 0% | 0.00 |
| V-Naive+Int | 93.3 [78.7, 98.2] | 0.19 ± 0.02 | 0.24 ± 0.16 | 5.04 ± 0.56 | 0.4 ± 0.5 | 80% | 0.00 |
| Full Phi_coop | 96.7 [83.3, 99.4] | 0.14 ± 0.02 | 0.25 ± 0.11 | 13.52 ± 4.40 | 0.4 ± 0.5 | 0% | 5.24 |
| w/o sag | 26.7 [14.2, 44.4] | 0.14 ± 0.04 | 0.32 ± 0.30 | 15.88 ± 8.09 | 0.7 ± 0.6 | 0% | 5.25 |
| w/o separation | 90.0 [74.4, 96.5] | 0.24 ± 0.05 | 0.34 ± 0.26 | 13.61 ± 4.49 | 0.3 ± 0.4 | 0% | 4.79 |
| w/o level | 96.7 [83.3, 99.4] | 0.14 ± 0.03 | 0.43 ± 0.27 | 13.51 ± 4.49 | 0.5 ± 0.5 | 0% | 5.11 |
| w/o phase gating | 93.3 [78.7, 98.2] | 0.14 ± 0.03 | 0.26 ± 0.22 | 13.56 ± 4.43 | 0.4 ± 0.4 | 0% | 5.38 |
| Fixed Delta-z | 66.7 [48.8, 80.8] | 0.15 ± 0.02 | 0.28 ± 0.14 | 13.78 ± 4.09 | 0.4 ± 0.5 | 0% | 5.34 |
