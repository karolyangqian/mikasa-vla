# MIKASA-VLA

**Multi-UAV Imitation and Kinetic-Aware Sampling Architecture**  
**EL4033 Robotics — Institut Teknologi Bandung (Group 3: Karol, Bennaya, Yayat, Gregorius Yoga Robianto, Dimas)**

MIKASA-VLA benchmarks classical geometric $\mathrm{SE}(3)$ control (`C-Priv`, `C-CV`) against a fine-tuned **SmolVLA (450M)** vision-language-action policy (`V-Naive`, `V-Naive+Int`) and our training-free test-time kinetic-aware flow-matching sampler (**`V-Guided` / $\Phi_{\text{coop}}$**) for dual-quadrotor slung-beam transport in **MuJoCo (`3.17.0`)**.

- **Final IEEE Report:** [`docs/EL4033-Project-Group3.pdf`](docs/EL4033-Project-Group3.pdf) ([LaTeX source](docs/EL4033-Project-Group3.tex))
- **Pretrained 20k Checkpoint, Raw Dataset (`mikasa_raw_v2.tar`), & Demo Videos (Google Drive):** <https://drive.google.com/drive/folders/1kLZ3z7NdjMTe42IvUxF2D2rJ_E_pzr38>
- **Colab Training & Evaluation Notebook:** <https://colab.research.google.com/drive/1ARUDngqf4c1qC7DKJASwGOjBCFG1Lc6b> ([`notebooks/colab_train_smolvla.ipynb`](notebooks/colab_train_smolvla.ipynb))
- **Verified Summary Results (Pinned `mujoco==3.17.0`, $n=60$ paired Tier A rollouts/method):**
  - `C-Priv` (oracle): `100.0% [94.0, 100.0]` SR (`3.51 cm` placement, `4.74 cm` sag, `0.02 ms`)
  - `C-CV` (OpenCV): `100.0% [94.0, 100.0]` SR (`3.66 cm` placement, `4.75 cm` sag, `0.05 ms`)
  - `V-Naive` (`SmolVLA` PD-only): `31.7% [21.3, 44.2]` SR (`40` hurdle collisions at `0.4–0.6 kg`)
  - `V-Guided` (`SmolVLA + Phi_coop`): **`95.0% [86.3, 98.3]`** SR (**`+63.3 pp`, McNemar $p<0.001$**, `0` hurdle collisions, `+5.24 ms` overhead)

---

## Architecture Overview

- **Physics & Control (`mikasa_vla/assets/`, `mikasa_vla/controllers/`, `mikasa_vla/envs/`):**
  - `500 Hz` MuJoCo dynamics, `100 Hz` Lee et al. geometric $\mathrm{SE}(3)$ tracker with toggleable vertical integral compensator ($k_{I,z}=24.0$, Routh--Hurwitz stable $<126.0$ unloaded / $<77.54$ at $1.0\text{ kg}$ load), and `10 Hz` policy interface (`8-D` action: two 3-D waypoints + two Schmitt-hysteresis latch commands; `20-D` noisy proprioceptive state; two fixed oblique `256x256` RGB cameras).
  - Dual `0.80 kg` symmetric X-4 quadrotors (`48 N` collective thrust; `TWR=1.88` at `1.0 kg` payload), unilateral spatial tendon tethers (`L=0.45 m`, `k=700 N/m`, `b=18 N·s/m`), rigid `0.25 m` hurdle at `x=0`, and language-conditioned Blue/Red delivery pads.
- **Classical & Deep-Learning Policies (`mikasa_vla/policies/`, `mikasa_vla/guidance/`):**
  - `C-Priv` & `C-CV`: Shared 5-stage minimum-jerk virtual-structure planner + integral $\mathrm{SE}(3)$ fed by oracle state or `OpenCVPolicy` HSV centroids + oblique ray-plane projection homography.
  - `V-Naive` / `V-Naive+Int`: Fine-tuned `lerobot/smolvla_base` flow-matching policy (`PD-only` / with inner-loop integral).
  - `V-Guided`: `SmolVLA` + test-time $\Phi_{\text{coop}}$ velocity-hook guidance (`denoise_step`, exact LeRobot clean estimate $\hat{A}=x_t - t v_\theta$) with oracle-free thrust-residual sag estimation, formation separation, beam leveling, and dual-latched/descent gating.
- **Dataset Pipeline (`mikasa_vla/data/`):**
  - Chunk-safe DART trajectory collector (`359` filtered episodes: `341` train / `18` val, `50` re-targeting sub-episodes, `51,259` frames, test seeds strictly disjoint) and LeRobot v3 exporter.
- **Evaluation & Publication Artifacts (`mikasa_vla/eval/`, `mikasa_vla/viz/`, `results/`):**
  - Resumable experiment suite (`scripts/run_experiment_suite.py`) outputting canonical CSVs (`results/csv/`), IEEE LaTeX/Markdown tables (`results/tables/`), and `300 DPI PNG` + vector `PDF` figures (`results/figures/`).

---

## Local Setup & Installation

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements-local.txt   # pins mujoco==3.17.0 for exact simulator parity
pip install -e . --no-deps
```

Verify all `24` unit and closed-loop MuJoCo tests:

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 MUJOCO_GL=egl .venv/bin/pytest -v
```

---

## Reproducing the Results

All deterministic test scenarios and fixed seeds are specified in [`configs/scenarios.yaml`](configs/scenarios.yaml).

### 1. Reproduce Classical Baselines (`C-Priv` & `C-CV` on Tier A + Tier B)
```bash
MUJOCO_GL=egl .venv/bin/python scripts/run_experiment_suite.py \
  --classical_only \
  --out_dir outputs/classical_baselines \
  --skip_ablations --skip_sensitivity
```

### 2. Reproduce the Full Chunk-Safe DART Dataset (`359` Episodes)
```bash
MUJOCO_GL=egl .venv/bin/python scripts/generate_dataset.py --out_dir data/mikasa_raw_v2
MUJOCO_GL=egl .venv/bin/python scripts/verify_dataset.py --raw_dir data/mikasa_raw_v2 --check_videos 10 --replay_count 5
```

### 3. Fine-Tune SmolVLA (20k Steps) & Run Full VLA Eval Suite (Colab L4 / A100)
Run [`notebooks/colab_train_smolvla.ipynb`](notebooks/colab_train_smolvla.ipynb) in Google Colab (**L4 24 GB** or **A100**) with **Runtime -> Restart session and run all**, or run locally with a GPU checkpoint + `stats.json` downloaded from the Drive link above:

```bash
MUJOCO_GL=egl .venv/bin/python scripts/run_experiment_suite.py \
  --checkpoint /path/to/final_20k_pretrained_model \
  --stats /path/to/dataset_stats.json \
  --device cuda \
  --out_dir outputs/suite
```

### 4. Regenerate Tables, Figures, & Side-by-Side MP4 Videos from Saved CSVs
```bash
.venv/bin/python scripts/aggregate_tables.py \
  --tier_a results/csv/tier_a.csv \
  --tier_b results/csv/tier_b.csv \
  --ablations results/csv/ablations.csv \
  --out_dir results/tables

MUJOCO_GL=egl .venv/bin/python scripts/plot_results.py \
  --out_dir results/figures \
  --trace_naive results/traces/V-Naive_A_m0.6_blue_s1000.csv \
  --trace_guided results/traces/V-Guided_A_m0.6_blue_s1000.csv \
  --sensitivity_csv results/csv/sensitivity.csv
```

### 5. Compile the Final IEEE Report (`docs/EL4033-Project-Group3.pdf`)
```bash
cd docs && pdflatex EL4033-Project-Group3.tex && pdflatex EL4033-Project-Group3.tex
```

---

## Repository Structure

```text
mikasa-vla/
├── configs/scenarios.yaml                 # Fixed Tier A & Tier B scenario matrix & seeds
├── docs/
│   ├── EL4033-Project-Group3.tex          # 8-page IEEE two-column final report source
│   ├── EL4033-Project-Group3.pdf          # Compiled final submission PDF (8 pages <= 10 limit)
│   ├── experiment-metrics-and-tables.md   # Canonical CSV schema & statistical protocol
│   ├── genai_log.md                       # Mandatory EL4033 GenAI usage log
│   └── MIKASA-VLA_Execution_Plan_Revised.pdf
├── mikasa_vla/
│   ├── assets/coop_transport.xml          # Canonical 2-UAV MuJoCo XML scene
│   ├── controllers/se3_controller.py      # 100 Hz Lee et al. SE(3) + integral controller
│   ├── data/                              # DART collector, LeRobot v3 exporter, verifier
│   ├── envs/coop_env.py                   # Gymnasium env (500/100/10 Hz) + M1–M9 metrics
│   ├── eval/                              # Rollout runner, Wilson/McNemar/bootstrap, suite
│   ├── guidance/phi_coop.py               # Test-time Phi_coop energy sampler & Delta-z LPF
│   ├── policies/                          # C-Priv, C-CV, SmolVLAPolicyWrapper
│   └── viz/                               # LaTeX/MD tables, F1–F3 Matplotlib plots, MP4 video
├── notebooks/colab_train_smolvla.ipynb    # Overnight L4/A100 Colab pipeline (Py3.13/MJ3.17)
├── results/
│   ├── csv/                               # Canonical verified eval CSVs (940 total rollouts)
│   ├── figures/                           # F1, F2, F3 (300 DPI PNG + vector PDF)
│   ├── tables/                            # Generated Markdown + IEEE LaTeX tables
│   ├── traces/                            # Paired 0.6 kg rollout time-series traces
│   └── videos/                            # 4 synchronized side-by-side MP4 rollout videos
├── scripts/                               # CLI entrypoints
└── tests/                                 # 24 automated unit + closed-loop MuJoCo tests
```
