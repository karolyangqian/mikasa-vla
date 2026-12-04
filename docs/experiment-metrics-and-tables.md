# MIKASA-VLA: Metrik dan Format Tabel Eksperimen (v2 — Audit Synced)

Revisi v2, 4 Des 2026 (disinkronkan dengan `docs/MIKASA-VLA_Execution_Plan_Revised.pdf` v2 dan `docs/EL4033-Project-Assignment.pdf`, Group 3).

## Ringkasan

7 metrik inti (M1–M7) + 2 metrik diagnostik (M8–M9), disajikan dalam **4 tabel utama yang muat di batas ketat 10 halaman IEEEtran** + tabel detail (per-sel & breakdown komputasi) di repo GitHub (`docs/`). Semua angka berasal dari satu log CSV per-rollout (`scripts/evaluate.py` $\to$ `scripts/aggregate_tables.py`).

**Metode yang dibandingkan:**

| Kode | Metode | Inner Loop | Peran |
| --- | --- | --- | --- |
| `C-Priv` | Classical-Privileged (state ground-truth) | SE(3) + Integral | Oracle / batas atas |
| `C-CV` | Classical-OpenCV (HSV + oblique homography) | SE(3) + Integral | Baseline klasik resmi |
| `V-Naive` | SmolVLA, sampling biasa | SE(3) PD-only | VLA tanpa guidance |
| `V-Naive+Int` | SmolVLA + SE(3) Integral *(baris wajib T3)* | SE(3) + Integral | Uji kontrol: sag saja vs. kopling kooperatif |
| `V-Guided` | SmolVLA + $\Phi_\text{coop}$ (phase-gated, $\hat{A} = x_t - t v_\theta$) | SE(3) PD-only | Metode utama (klaim inti) |
| `V-RTC` *(stretch)* | SmolVLA + Real-Time Chunking ($d \in \{0, 2\}$) | SE(3) PD-only | Stretch Phase 4 jika jadwal mendahului |

**Kondisi (dari `configs/scenarios.yaml`):**
- **Tier A (Core Cooperative Matrix, static pad):** massa $\{0.2, 0.4, 0.6\}$ kg $\times$ pad $\{\text{blue}, \text{red}\}$ $\times$ seed `1000–1009` = **60 rollout berpasangan per metode** (offset $\pm 0.20$ m lateral / $\pm 15^\circ$ yaw deterministik per seed; tanpa pad switch agar fisika kooperatif terisolasi bersih dan chunk $H=50$ tidak korup).
- **Tier B (Held-Out Stress, seed `2000–2009`, $n = 10$ per kondisi):** massa $0.8$ kg, massa $1.0$ kg (terverifikasi $\text{TWR} = 1.88 \ge 1.5$ pada 0.80 kg X-4, `ctrlrange="0 6.0"`), offset $\pm 0.30$ m / $\pm 25^\circ$, **Mid-Flight Pad Switch** ($t_\text{sw} = t_\text{both\_latched} + \mathcal{U}[2.0, 4.0]$ s), camera noise level 1 ($\sigma = 0.02$), camera noise level 2 ($\sigma = 0.05$).

**Prinsip statistik (bebas survivor bias):**
- Success rate (M1) memakai **Wilson 95% CI**, ditulis `xx.x [lo, hi]`.
- **Perbaikan survivor bias:** Metrik fase carry (**M3, M4, M5, M8**) dihitung pada **semua episode yang mencapai dual-latch** (hingga release atau kegagalan), bukan hanya episode sukses — agar kegagalan sag/tilt berat milik `V-Naive` tidak tersembunyi. Metrik akhir episode (**M2, M6**) dihitung pada episode sukses dengan jumlah pasangan $n_{A \cap B}$ ditulis eksplisit.
- Metrik kontinu ditulis `mean ± std` antar seed. Perbandingan berpasangan memakai **McNemar** (exact binomial jika $b + c < 25$) untuk SR dan **paired bootstrap 95% CI (10.000 resample)** untuk metrik kontinu.

## Definisi Metrik (Terkunci untuk v2)

| # | Metrik (nama di paper) | Definisi Terkunci | Satuan | Populasi dihitung | Agregasi |
| --- | --- | --- | --- | --- | --- |
| M1 | Success rate (SR) | Beam di pad yang benar, placement error **$< 12$ cm** (pusat beam di dalam pad $0.40\times 0.40$ m), tilt akhir **$< 10^\circ$**, kedua latch lepas bersih, **tanpa tabrakan hurdle/lantai saat carry**, dalam $T_\text{max} = 25$ s | % | Semua rollout | Wilson 95% CI; McNemar |
| M2 | Placement error | Jarak horizontal pusat beam ke pusat pad target saat selesai release | cm | Sukses saja ($n_{A\cap B}$) | mean ± std |
| M3 | Inter-UAV separation error | RMS dari $\lvert \|p_1 - p_2\|_2 - d_\text{nom} \rvert$ ($d_\text{nom} = 0.90$ m) | cm | Semua dual-latched (fase carry) | mean ± std |
| M4 | Beam tilt | $\max \lvert\text{sudut beam terhadap horizontal}\rvert$ selama carry | deg | Semua dual-latched (fase carry) | mean ± std |
| M5 | Cable-tension imbalance | Mean dari $\lvert T_1 - T_2 \rvert / (T_1 + T_2)$ **hanya pada frame taut ($T_1 + T_2 > 0.2\,m_\text{obj}g$)** (anti-NaN $0/0$) | % | Semua dual-latched (frame taut) | mean ± std |
| M6 | Completion time | Waktu dari reset sampai kedua latch lepas sukses | s | Sukses saja ($n_{A\cap B}$) | mean ± std |
| M7 | Compute time per decision | Wall-clock satu keputusan policy (10 Hz), di luar physics | ms | Semua step keputusan | mean ± std + hardware |
| M8 | Payload sag | RMS dari $\max(0, z_\text{cmd} - z_\text{actual})$ rata-rata dua UAV saat carry | cm | Semua dual-latched (fase carry) | mean ± std |
| M9 | Failure mode | Kategori eksklusif: `missed_latch`, `hurdle_collision`, `drop_unlatch`, `wrong_pad`, `uav_collision`, `timeout`, `placement_oob` | count | Episode gagal | Jumlah per kategori |

## Layout Tabel (Disesuaikan ke Batas Ketat 10 Halaman IEEEtran)

Prioritas badan paper (**4 tabel ringkas + 3 figur**): `T1` (Main Tier A + Paired Stats), `T2` (Tier B Robustness), `T3` ($\Phi_\text{coop}$ Ablation incl. `V-Naive+Int`), `T4` (SotA Comparison untuk EL4033 Kriteria b). Tabel per-sel (`A1`) dan compute breakdown (`A2`) disimpan di repo GitHub (`docs/`) dan diringkas dalam teks.

### T1. Main Results & Paired Comparisons — Tier A Pooled ($n = 60$ paired rollouts/method)

| Method | SR (%) [95% CI] | Placement (cm) | Sep. err. (cm) | Max tilt (deg) | Tension imb. (%) | Sag (cm) | Time (s) | Compute (ms) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| C-Priv (oracle) | | | | | | | | |
| C-CV | | | | | | | | |
| V-Naive | | | | | | | | |
| V-Guided | | | | | | | | |

**Paired Deltas ($\Delta = A - B$ pada `(sel, seed)` identik; negatif = $A$ lebih baik untuk error):**

| Comparison (A vs B) | $\Delta$SR (pp) | McNemar $b / c$ | $p$-value | $\Delta$Sep. (cm) [95% CI] | $\Delta$Tilt (deg) [95% CI] | $\Delta$Sag (cm) [95% CI] |
| --- | --- | --- | --- | --- | --- | --- |
| V-Guided vs V-Naive | | | | | | |
| V-Guided vs C-CV | | | | | | |
| C-CV vs C-Priv | | | | | | |

### T2. Tier B Held-Out Stress & Robustness ($n = 10$ seeds per condition)

Format sel: `SR % / Sag cm` (atau `SR % / Placement cm`). C-Priv tidak terpengaruh noise kamera (`–`).

| Condition | C-Priv | C-CV | V-Naive | V-Guided |
| --- | --- | --- | --- | --- |
| Tier A reference (pooled, $n=60$) | | | | |
| OOD Mass 0.8 kg | | | | |
| OOD Mass 1.0 kg | | | | |
| OOD Offset $\pm 0.30$ m / $\pm 25^\circ$ | | | | |
| Mid-Flight Pad Switch ($t_\text{latch} + \mathcal{U}[2,4]$ s) | | | | |
| Camera noise L1 ($\sigma = 0.02$) | – | | | |
| Camera noise L2 ($\sigma = 0.05$) | – | | | |

### T3. $\Phi_\text{coop}$ Ablation (Tier A $n=30$ paired + Tier B 0.8 kg $n=10$)

Baris **`V-Naive + Integral`** menguji kontroler integral inner-loop 100 Hz pada VLA untuk membuktikan bahwa kompensasi integral terdesentralisasi hanya mengatasi sag per-UAV, bukan kopling kooperatif antar-UAV ($\lambda_\text{sep}, \lambda_\text{lev}$).

| Variant | SR Tier A (%) [CI] | Sep. err. (cm) | Max tilt (deg) | Sag (cm) | Tension imb. (%) | SR Tier B 0.8 kg (%) | Overhead (ms) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| V-Naive (PD only) | | | | | | | |
| **V-Naive + Integral (100 Hz)** | | | | | | | |
| Full $\Phi_\text{coop}$ | | | | | | | |
| w/o sag term ($\lambda_z = 0$) | | | | | | | |
| w/o separation term ($\lambda_\text{sep} = 0$) | | | | | | | |
| w/o level term ($\lambda_\text{lev} = 0$) | | | | | | | |
| w/o phase gating | | | | | | | |
| Fixed $\Delta z$ (open-loop) | | | | | | | |

### T4. State-of-the-Art Comparison (EL4033 Section 1 & Rubric b)

Tabel perbandingan kualitatif/kuantitatif metode klasik (`SE(3)+Integral`, `NMPC`, `Sreenath & Kumar 2013`) dan learning (`π0 / AirVLA`, `SmolVLA`, `ACT / Diffusion Policy`, `MIKASA-VLA`): parameter/VRAM, latensi inferensi, multi-UAV coupling, adaptasi massa OOD tanpa retraining.

### Tabel Lampiran Repo (`docs/`): A1 (Per-Cell Tier A), A2 (Compute Breakdown), A3 (Stretch RTC Latency $d \in \{0, 2\}$)

Disimpan terpisah di hasil agregasi repo agar PDF tetap $\le 10$ halaman.

## Figur Paper (3 Figur Utama)

| Figur | Isi | Sumber |
| --- | --- | --- |
| **F1. System & Scene** | Diagram arsitektur MIKASA-VLA + tangkapan 2 kamera oblique (`cam_top_oblique`, `cam_side_oblique`) dengan hurdle, marker hijau/magenta, pad biru/merah | Snapshot MuJoCo + diagram |
| **F2. Time-Series Rollout** | Sep. error, beam tilt, sag & tinggi beam terhadap hurdle untuk `V-Naive` vs `V-Guided` (seed sama, 0.6 kg), fase latch/carry/release diarsir | Log per-step |
| **F3. Sensitivity Heatmap** | Heatmap SR & sep. error pada grid $\lambda \times \eta$ (4×4, 10 seed pada 0.6 kg) memvalidasi batas stabilitas $\eta L_\Phi < 2$ | Sweep Phase 4 |

## Skema Log CSV Per-Rollout (`outputs/*.csv`)

```csv
method,tier,condition,mass_kg,pad,offset_lat_m,offset_yaw_deg,pad_switch_t_s,cam_noise_sigma,delay_steps,use_integral,lambda_z,lambda_sep,lambda_lev,eta,seed,dual_latched,success,failure_mode,placement_err_cm,sep_err_rms_cm,tilt_max_deg,tension_imb_pct,sag_rms_cm,completion_time_s,compute_ms_mean,compute_ms_std,guidance_ms_mean,n_decisions
```

## Status Keputusan Tim (Semua Terkunci v2)

- [x] Definisi sukses: `< 12 cm`, tilt akhir `< 10°`, tanpa tabrakan hurdle/lantai saat carry, $T_\text{max} = 25$ s.
- [x] Struktur Tier A: static-pad (3 massa × 2 pad × 10 seed = 60); offset diacak deterministik per seed.
- [x] Mid-Flight Pad Switch: dipindah ke Tier B ($t_\text{sw} = t_\text{both\_latched} + \mathcal{U}[2,4]$ s) dengan dataset chunk-safe.
- [x] Spread = `std` antar seed; metrik carry dihitung pada semua episode `dual_latched == 1`.
- [x] Rumus M5 di-mask ke $T_1 + T_2 > 0.2\,m_\text{obj}g$; M4 = max tilt selama carry.
- [x] Level noise kamera Tier B: Gaussian $\sigma \in \{0.02, 0.05\}$ pada piksel $[0, 1]$.
- [x] Tambah baris `V-Naive + Integral` di T3; RTC (`V-RTC`) dijadikan stretch Phase 4.
- [x] Panduan resmi EL4033 (`docs/EL4033-Project-Assignment.pdf`) sudah diintegrasikan (Group 3, PDF $\le 10$ hal., video $\le 4$ mnt, GenAI Declaration wajib).
