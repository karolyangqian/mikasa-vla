# MIKASA-VLA: Metrik dan Format Tabel Eksperimen

Draft usulan, 1 Des 2026. Versi yang bisa di-edit/comment: https://claude.ai/artifact/9sVD1zZ7uYoCKX7SHurWfF

## Ringkasan

Usulannya: 7 metrik inti (sesuai Sec. 1b draft) + 2 metrik tambahan opsional, disajikan dalam 6 tabel utama untuk paper + 1 tabel lampiran/repo. Semua angka berasal dari satu log per-rollout, jadi AI tinggal agregasi lalu isi sel.

Sumber: `docs/MIKASA-VLA_Execution_Plan_Revised.pdf` (commit cf37ef5, 30 Nov). Panduan resmi EL4033 tidak ada di repo, jadi rujukan ke "EL4033 Section x" diambil dari draft saja.

**Metode yang dibandingkan (baris tabel):**

| Kode | Metode | Peran |
| --- | --- | --- |
| C-Priv | Classical-Privileged (state ground-truth) | Oracle / batas atas |
| C-CV | Classical-OpenCV | Baseline resmi |
| V-Naive | SmolVLA, sampling biasa | VLA tanpa guidance |
| V-RTC | SmolVLA + Real-Time Chunking | Uji latensi |
| V-Guided | SmolVLA + Φcoop (phase-gated) | Metode utama (klaim inti) |

**Kondisi (kolom/kelompok):** Tier A = massa {0.2, 0.4, 0.6} kg × pad {blue, red}, seed 1000–1009 → 6 sel × 10 seed = 60 rollout berpasangan per metode. Tier B = 0.8 kg, 1.0 kg, offset ±0.30 m/±25°, noise kamera. Latensi d ∈ {0, 1, 2, 4} step.

**Prinsip penyajian:**

- Success rate selalu dengan Wilson 95% CI, ditulis `xx% [lo, hi]`.
- Metrik kontinu ditulis `mean ± std` antar seed. Kecuali dinyatakan lain, hanya dari rollout yang sukses supaya tidak bias oleh episode yang jatuh (jumlah n ditulis).
- Perbandingan antar metode pakai statistik berpasangan: McNemar untuk sukses, paired bootstrap 95% CI untuk selisih metrik kontinu.
- Batas 10 halaman → tabel utama ringkas (pooled), detail per-sel boleh pindah ke repo.

## Definisi metrik

M1–M7 wajib (disebut eksplisit di draft Sec. 1b). M8–M9 usulan tambahan karena langsung menguji klaim Φcoop dan memberi bahan diskusi kegagalan. Ambang dan fase yang bertanda **(tebakan)** belum ditentukan di draft.

| # | Metrik (nama di paper) | Definisi | Satuan | Fase dihitung | Agregasi |
| --- | --- | --- | --- | --- | --- |
| M1 | Success rate (SR) | Episode sukses / total. Sukses = beam di pad yang benar, placement error < 5 cm, tilt akhir < 10°, kedua latch terlepas, tanpa tabrakan, dalam T_max = 25 s **(tebakan ambang)** | % | Akhir episode | Wilson 95% CI; McNemar |
| M2 | Placement error | Jarak horizontal pusat beam ke pusat pad target saat release | cm | Akhir episode | mean ± std (sukses saja) |
| M3 | Inter-UAV separation error | RMS dari \| ‖p1 − p2‖ − d_nom \| | cm | Carry (kedua latch tertutup) | mean ± std |
| M4 | Beam tilt | Max \|sudut beam terhadap horizontal\| **(tebakan: max, bukan RMS)** | deg | Carry | mean ± std |
| M5 | Cable-tension imbalance | mean dari \|T1 − T2\| / (T1 + T2) **(tebakan rumus)** | % | Carry | mean ± std |
| M6 | Completion time | Waktu dari reset sampai release sukses | s | Seluruh episode | mean ± std (sukses saja) |
| M7 | Compute time per decision | Wall-clock satu keputusan policy (10 Hz), di luar physics | ms | Semua step keputusan | mean ± std, + hardware |
| M8 | Payload sag *(usulan)* | RMS dari max(0, z_cmd − z_actual) rata-rata dua UAV | cm | Carry | mean ± std |
| M9 | Failure mode *(usulan)* | Kategori: missed latch, drop/unlatch, wrong pad, collision, timeout, placement di luar toleransi | count | Episode gagal | Jumlah per kategori |

Kenapa M8: sag adalah besaran yang dilawan oleh suku sag Φcoop dan integral compensator klasik, jadi ini bukti paling langsung untuk klaim inti. Kenapa M9: video wajib menampilkan failure case, dan tabel ini memudahkan memilih klipnya.

Untuk paired comparison:

```latex
\Delta = \frac{1}{N}\sum_{i=1}^{N}\left(m_i^{A} - m_i^{B}\right), \quad i = \text{(sel, seed) yang sama untuk A dan B}
```

CI dari Δ pakai paired bootstrap (10.000 resample pasangan). McNemar pakai b = A sukses & B gagal, c = A gagal & B sukses (exact binomial kalau b + c < 25).

## Format tabel kosong

Enam tabel untuk badan paper (T1–T6), satu untuk lampiran/repo (T7). Header pakai bahasa Inggris supaya bisa langsung dipindah ke IEEEtran. Prioritas kalau halaman mepet: T1, T2, T4, T5 wajib; T3 dan T6 bisa jadi figur atau pindah ke repo.

### T1. Main results, Tier A pooled (n = 60 paired rollouts per method)

Format sel: SR = `xx.x [lo, hi]`; lainnya `mean ± std`. Bold nilai terbaik per kolom (kecuali C-Priv, karena oracle).

| Method | SR (%) [95% CI] | Placement err. (cm) | Sep. err. (cm) | Max tilt (deg) | Tension imb. (%) | Sag (cm) | Time (s) | Compute (ms) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| C-Priv (oracle) | | | | | | | | |
| C-CV | | | | | | | | |
| V-Naive | | | | | | | | |
| V-RTC | | | | | | | | |
| V-Guided | | | | | | | | |

### T2. Paired comparisons, Tier A pooled

Δ = metode A − metode B pada (sel, seed) yang sama. Nilai negatif = A lebih baik untuk metrik error.

| Comparison (A vs B) | ΔSR (pp) | McNemar b / c | p-value | ΔPlacement (cm) [95% CI] | ΔSep. err. (cm) [95% CI] | ΔTilt (deg) [95% CI] | ΔSag (cm) [95% CI] |
| --- | --- | --- | --- | --- | --- | --- | --- |
| V-Guided vs V-Naive | | | | | | | |
| V-Guided vs C-CV | | | | | | | |
| C-CV vs C-Priv | | | | | | | |
| V-RTC vs V-Naive | | | | | | | |

Baris 1 = klaim inti Φcoop. Baris 3 = memisahkan error persepsi dari error kontrol (sesuai Sec. 4d).

### T3. Tier A per-cell success rate (n = 10 per cell)

| Mass (kg) | Pad | C-Priv | C-CV | V-Naive | V-RTC | V-Guided |
| --- | --- | --- | --- | --- | --- | --- |
| 0.2 | blue | | | | | |
| 0.2 | red | | | | | |
| 0.4 | blue | | | | | |
| 0.4 | red | | | | | |
| 0.6 | blue | | | | | |
| 0.6 | red | | | | | |

Sel ditulis `k/10`. Dengan n = 10, CI per sel sangat lebar, jadi kesimpulan diambil dari T1/T2 (pooled).

### T4. Tier B robustness (held-out conditions, n = 10 seeds per condition)

Format sel: `SR % / placement err. cm`. Baris 0.8 dan 1.0 kg hanya diisi kalau thrust-to-weight ≥ 1.5 lolos.

| Condition | C-Priv | C-CV | V-Naive | V-Guided |
| --- | --- | --- | --- | --- |
| Tier A reference (pooled) | | | | |
| Mass 0.8 kg | | | | |
| Mass 1.0 kg | | | | |
| Offset ±0.30 m / ±25° | | | | |
| Camera noise, level 1 | | | | |
| Camera noise, level 2 | | | | |

**(tebakan)** Level noise kamera belum didefinisikan di draft; usul 2 level (mis. Gaussian σ = 0.02 dan 0.05 pada piksel ternormalisasi). C-Priv tidak terpengaruh noise kamera, jadi baris noise untuk C-Priv boleh diisi "–".

### T5. Φcoop ablation (Tier A pooled + Tier B 0.8 kg untuk Δz)

| Variant | SR Tier A (%) [CI] | Sep. err. (cm) | Max tilt (deg) | Sag (cm) | Tension imb. (%) | SR Tier B 0.8 kg (%) | Guidance overhead (ms) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| V-Naive (no guidance) | | | | | | | |
| Full Φcoop | | | | | | | |
| w/o sag term (λz = 0) | | | | | | | |
| w/o separation term (λsep = 0) | | | | | | | |
| w/o level term (λlev = 0) | | | | | | | |
| w/o phase gating | | | | | | | |
| Fixed Δz (not closed-loop) | | | | | | | |

Kolom Tier B 0.8 kg ada karena klaim adaptasi massa OOD datang dari Δz closed-loop (Sec. 2.1).

### T6. Latency sweep (Tier A pooled SR %, n = 60)

| Delay d (steps) | Delay (ms) | V-Naive | V-RTC | V-Guided |
| --- | --- | --- | --- | --- |
| 0 | 0 | | | |
| 1 | 100 | | | |
| 2 | 200 | | | |
| 4 | 400 | | | |

Draft minta kurva latency-vs-success, jadi di paper ini lebih baik jadi figur (F2); tabelnya tetap dipakai sebagai sumber angka.

### T7. Compute breakdown per decision (lampiran / Complexity section)

| Pipeline | Component | Time (ms) mean ± std | Complexity | Hardware |
| --- | --- | --- | --- | --- |
| Classical | OpenCV perception | | | |
| Classical | Min-jerk planning | | | |
| Classical | SE(3) control (100 Hz, per call) | | | |
| VLA | VLM encoding (2 cams + prompt) | | | |
| VLA | Action expert, 10 ODE steps | | | |
| VLA | Φcoop gradient (all steps) | | O(H) per step | |
| VLA | Total per decision | | | |

Kolom Complexity mendukung komitmen analisis Sec. 6b (complexity per-decision kedua pipeline).

## Figur yang disarankan

Tiga figur cukup untuk 10 halaman; semuanya bisa dibuat `scripts/plot_results.py` dari log yang sama.

| Figur | Isi | Sumber angka | Kenapa perlu |
| --- | --- | --- | --- |
| F1. Time series contoh rollout | Sep. error, beam tilt, sag vs waktu untuk V-Naive vs V-Guided (seed sama, 0.6 kg), fase latch/carry/release diarsir | Log per-step | Menunjukkan efek Φcoop secara visual, bukan cuma rata-rata |
| F2. Latency vs success | SR (titik + Wilson CI) vs delay 0/100/200/400 ms, satu garis per metode | T6 | Draft eksplisit minta kurva ini |
| F3. λ / η sensitivity | Heatmap SR atau sep. error terhadap 2 parameter (mis. λsep × η), sisanya fix | Sweep Block 4 | Komitmen analisis sensitivitas Sec. 6b |

Opsional kalau ada tempat: bar chart SR per sel Tier A (pengganti T3).

## Skema log per-rollout

Satu baris per rollout (metode × kondisi × seed). Kalau harness (`aggregate.py`) menulis CSV dengan kolom ini, semua tabel di atas bisa diisi otomatis tanpa interpretasi ulang.

```csv
method,tier,condition,mass_kg,pad,offset_lat_m,offset_yaw_deg,pad_switch_t_s,cam_noise_level,delay_steps,lambda_z,lambda_sep,lambda_lev,eta,seed,success,failure_mode,placement_err_cm,sep_err_rms_cm,tilt_max_deg,tension_imb_pct,sag_rms_cm,completion_time_s,compute_ms_mean,compute_ms_std,n_decisions
V-Guided,A,A_m0.4_blue,0.4,blue,0.12,-8.0,4.3,0,0,1.0,1.0,1.0,0.1,1003,1,none,,,,,,,,,
```

Catatan: baris contoh di atas hanya ilustrasi format, angkanya kosong. Untuk F1 perlu log per-step terpisah (t, phase, p1, p2, z_cmd, z_actual, tilt, T1, T2) untuk beberapa seed saja.

## Yang perlu diputuskan tim

Draft belum menjawab hal-hal ini; tabel di atas sudah pakai tebakan, tinggal dikoreksi.

- [ ] Definisi sukses: ambang placement error, tilt akhir, dan T_max (tebakan: 5 cm, 10°, 25 s).
- [ ] Struktur sel Tier A: draft menghitung 3 massa × 2 pad × 10 seed = 60, berarti offset dan pad switch diacak per seed, bukan faktor sel. Benar begitu?
- [ ] Pad switch: semua episode Tier A pakai switch, atau sebagian? Kalau sebagian, perlu kolom SR terpisah untuk episode dengan switch.
- [ ] "Spread" di draft = std, IQR, atau min–max? Saat ini pakai std.
- [ ] Rumus tension imbalance dan tilt (max vs RMS).
- [ ] Level noise kamera untuk Tier B.
- [ ] V-Guided + RTC digabung juga atau tidak? Draft membandingkan Naive vs RTC vs Guided sebagai tiga terpisah.
- [ ] Panduan resmi EL4033 tidak ada di repo (hanya plan). Kalau ada aturan format tabel/metrik dari dosen, upload supaya bisa dicek.
