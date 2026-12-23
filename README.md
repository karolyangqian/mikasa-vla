# MIKASA-VLA

**EL4033 Robotics · Institut Teknologi Bandung · Group 3**

Two quadrotors carry a suspended beam over a 25 cm hurdle to a pad selected by a language instruction. This MuJoCo 3.17.0 benchmark compares a classical geometric controller with SmolVLA and tests whether correcting predicted waypoints can compensate for payload weight.

- **Supplementary classical implementation** — [ROS 2, Gazebo and ArduPilot source and setup](https://github.com/ynht-edu/mikasa_classic_ws/tree/8ada9d9) · [Recordings and flight summaries](https://github.com/ynht-edu/mikasa_classic_ws/blob/8ada9d9/docs/experiments.md). The comparison below uses MuJoCo throughout. Gazebo has different tether mechanics, formation timing and landing criteria.
- **IEEEtran Report:** [`docs/EL4033-Project-Group3.pdf`](docs/EL4033-Project-Group3.pdf) ([LaTeX source](docs/EL4033-Project-Group3.tex))
- **Fine-tuned 20k Checkpoint, Raw Dataset (`mikasa_raw_v2.tar`), & Demo Videos (Google Drive):** <https://drive.google.com/drive/folders/1kLZ3z7NdjMTe42IvUxF2D2rJ_E_pzr38>
- **Colab Training & Evaluation Notebook:** <https://colab.research.google.com/drive/1ARUDngqf4c1qC7DKJASwGOjBCFG1Lc6b> ([`notebooks/colab_train_smolvla.ipynb`](notebooks/colab_train_smolvla.ipynb))
- **YouTube** — <https://youtu.be/lFjUK49C9_E>
- [GenAI usage log](docs/genai_log.md)

## Results

| Method | Tier A successes | Placement on successes | UAV droop | Compute time |
|---|---:|---:|---:|---:|
| C-Priv | 60/60 | 3.51 cm | 4.74 cm | 0.02 ms/call |
| C-CV | 60/60 | 3.66 cm | 4.75 cm | 0.05 ms/call |
| V-Naive | 19/60 (31.7%) | 4.09 cm | 15.81 cm | 385.13 ms/chunk |
| V-Guided | 57/60 (95.0%) | 3.95 cm | 13.59 cm | 383.75 ms/chunk |

The demonstration controller used integral compensation. Both main VLA variants ran with PD tracking. Guidance improved success by 63.3 percentage points (paired McNemar p < 0.001). On the 30-case ablation subset, restoring integral feedback gave 28/30 successes versus 29/30 for guidance. At 0.8 kg the integral variant achieved 8/10 and guidance 0/10.

The simulator pauses during inference. A chunk supplies ten executed commands at 10 Hz. The 5.24 ms guidance cost was timed inside the hook. These timings do not establish real-time flight performance.

[Saved tables](results/tables/results_tables.md) summarize 240 nominal, 200 stress, 320 ablation and 160 sensitivity rows. The ablation suite reuses 80 paired outcomes from the main experiments, leaving 840 distinct records across 920 rows. Carry statistics include failed carries. The evaluator's `placement_oob` category includes other post-release failures even with small horizontal error. The `hurdle_collision` label also covers prohibited ground contact during transport.

### Which version reproduces the results?

The original MuJoCo reset restored the nominal beam pose after sampling lateral offset and yaw. The logged offsets describe requests. Training demonstrations, Tier A and all original stress trials started at the nominal pose. Mass, target selection, sensor noise and training trajectory disturbances still varied.

For the original dataset and historical runs, use [revision f305e2b](https://github.com/karolyangqian/mikasa-vla/tree/f305e2b). Its [original Tier B CSV](https://github.com/karolyangqian/mikasa-vla/blob/f305e2b/results/csv/tier_b.csv) includes 40 invalid offset trials. The submitted Tier B CSV replaces those rows with 20 classical trials using the corrected reset. A dash in the offset row means the learned policy was not retested. No learned model was retrained.

Use step 4 below to regenerate the submitted tables. New runs on this branch apply the configured offsets, so a full rerun changes the initial conditions. To reproduce only the corrected trials in a fresh file, run

```bash
mkdir -p outputs
MUJOCO_GL=egl .venv/bin/python scripts/evaluate.py --method c_priv --tier B --condition B_ood_offset --out outputs/offset.csv
MUJOCO_GL=egl .venv/bin/python scripts/evaluate.py --method c_cv --tier B --condition B_ood_offset --out outputs/offset.csv --append
```

## Architecture Overview

- **Physics & Control (`mikasa_vla/assets/`, `mikasa_vla/controllers/`, `mikasa_vla/envs/`):**
  - `500 Hz` MuJoCo dynamics, `100 Hz` Lee et al. geometric $\mathrm{SE}(3)$ tracker with toggleable vertical integral compensator ($k_{I,z}=24.0$, linearized vertical gain limits $<126.0$ unloaded / $<77.54$ at $1.0\text{ kg}$ load), and `10 Hz` policy interface (`8-D` action: two 3-D waypoints + two Schmitt-hysteresis latch commands; `20-D` noisy proprioceptive state; two fixed oblique `256x256` RGB cameras).
  - Dual `0.80 kg` symmetric X-4 quadrotors (`48 N` collective thrust; `TWR=1.88` at `1.0 kg` payload), unilateral spatial tendon tethers (`L=0.45 m`, `k=700 N/m`, `b=18 N·s/m`), rigid `0.25 m` hurdle at `x=0`, and language-conditioned Blue/Red delivery pads.
- **Classical & Deep-Learning Policies (`mikasa_vla/policies/`, `mikasa_vla/guidance/`):**
  - `C-Priv` & `C-CV`: Shared 5-stage minimum-jerk virtual-structure planner + integral $\mathrm{SE}(3)$ fed by oracle state or `OpenCVPolicy` HSV centroids + oblique ray-plane projection. C-CV caches the initial scene and uses nominal workspace coordinates for missing masks.
  - `V-Naive` / `V-Naive+Int`: Fine-tuned `lerobot/smolvla_base` flow-matching policy (`PD-only` / with inner-loop integral).
  - `V-Guided`: `SmolVLA` + test-time $\Phi_{\text{coop}}$ velocity-hook guidance (`denoise_step`, clean-action estimate $\hat{A}=x_t - t v_\theta$) with oracle-free thrust-residual sag estimation, formation separation, beam leveling, and dual-latched/descent gating.
- **Dataset Pipeline (`mikasa_vla/data/`):**
  - Chunk-safe DART trajectory collector (`359` filtered episodes: `341` train / `18` val, `50` re-targeting sub-episodes, `51,259` frames, test seeds strictly disjoint) and LeRobot v3 exporter.
- **Evaluation & Publication Artifacts (`mikasa_vla/eval/`, `mikasa_vla/viz/`, `results/`):**
  - Resumable experiment suite (`scripts/run_experiment_suite.py`) producing CSVs (submitted copies in `results/csv/`), IEEE LaTeX/Markdown tables (`results/tables/`), and `300 DPI PNG` + vector `PDF` figures (`results/figures/`).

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

The [scenario configuration](configs/scenarios.yaml) specifies masses, initial offsets, noise and seeds. Shared seeds pair initial conditions. Learned sampling and wall-clock timings can vary. The suite resumes by method, condition and seed. Use a fresh output directory after changing a configuration.

To inspect the submitted results without training or model inference, use the saved tables and [videos](results/videos/) or follow step 4.

### 1. Reproduce Classical Baselines (`C-Priv` & `C-CV` on Tier A + Tier B)
```bash
MUJOCO_GL=egl .venv/bin/python scripts/run_experiment_suite.py \
  --classical_only \
  --out_dir outputs/classical_baselines \
  --skip_ablations --skip_sensitivity
```

### 2. Reproduce the Full Chunk-Safe DART Dataset (`359` Episodes)
```bash
MUJOCO_GL=egl .venv/bin/python scripts/generate_dataset.py --workers 10 --max_attempts 550 --num_episodes 360 --pack_tar data/mikasa_raw_v2.tar --out_dir data/mikasa_raw_v2
MUJOCO_GL=egl .venv/bin/python scripts/verify_dataset.py --raw_dir data/mikasa_raw_v2 --check_videos 10 --replay_count 5
```

The collection target was 360 episodes. The original run reached its 550-attempt limit with 359 accepted and 191 rejected. The manifest records a 0.20–0.60 kg sampling range, 341 training episodes and 18 reserved for validation.

### 3. Training and learned evaluation

The [Colab notebook](notebooks/colab_train_smolvla.ipynb) expects `MyDrive/MIKASA_VLA/` with `mikasa_raw_v2.tar` and `mikasa_vla_code.tar.gz` at its root. Build the code archive from the repository root and put it beside the raw archive in Drive.

```bash
mkdir -p outputs
tar -czf outputs/mikasa_vla_code.tar.gz mikasa_vla scripts configs pyproject.toml requirements-*.txt
```

Use a fresh Colab GPU runtime and run the cells in order. The reported run used an L4 with 24 GB and LeRobot 0.7.0. The notebook accepts a wider dependency range, so check the printed versions. For checkpoint reuse, put the extracted model directory `final_20k_pretrained_model/` and its matching `dataset_stats.json` in `checkpoints/smolvla_v2/` below the Drive root. An existing complete checkpoint skips training. Use a separate empty checkpoint location for a fresh run.

For local learned evaluation, use a CUDA-capable PyTorch environment with the project installed. Add the Colab dependencies and match the reported LeRobot version. Substitute your downloaded model and statistics paths below.

```bash
.venv/bin/python -m pip install -r requirements-colab.txt 'lerobot==0.7.0'
MUJOCO_GL=egl .venv/bin/python scripts/run_experiment_suite.py \
  --checkpoint /path/to/final_20k_pretrained_model \
  --stats /path/to/dataset_stats.json \
  --device cuda \
  --out_dir outputs/suite
```

### 4. Rebuild tables and figures from saved data

Run from the repository root. These commands write to `outputs/` so the submitted artifacts stay intact.

```bash
.venv/bin/python scripts/aggregate_tables.py \
  --tier_a results/csv/tier_a.csv \
  --tier_b results/csv/tier_b.csv \
  --ablations results/csv/ablations.csv \
  --out_dir outputs/tables

MUJOCO_GL=egl .venv/bin/python scripts/plot_results.py \
  --out_dir outputs/figures \
  --trace_baseline results/traces/V-Naive_A_m0.6_blue_s1000.csv \
  --trace_guided results/traces/V-Guided_A_m0.6_blue_s1000.csv \
  --sensitivity_csv results/csv/sensitivity.csv
```

### 5. Record a new comparison video

Video recording reruns policies and requires the learned evaluation environment. The full suite also generates the four demo scenarios by default. This example uses the actual nominal pose from the saved blue 0.6 kg case.

```bash
MUJOCO_GL=egl .venv/bin/python scripts/record_rollouts.py \
  --methods c_cv v_naive v_guided --mass_kg 0.6 --pad blue --seed 1000 \
  --offset_lat_m 0 --offset_yaw_deg 0 \
  --checkpoint /path/to/final_20k_pretrained_model \
  --stats /path/to/dataset_stats.json --out outputs/videos/comparison.mp4
```

### 6. Compile the report

Use pdfLaTeX with IEEEtran (journal class), the standard LaTeX extra packages and the tracked PDF figures. Check that `kpsewhich IEEEtran.cls` resolves the class before compiling.

```bash
cd docs && pdflatex EL4033-Project-Group3.tex && pdflatex EL4033-Project-Group3.tex
```

---

## Repository Structure

```text
mikasa-vla/
├── configs/scenarios.yaml                 # Fixed Tier A & Tier B scenario matrix & seeds
├── docs/
│   ├── EL4033-Project-Group3.tex          # IEEEtran journal source
│   ├── EL4033-Project-Group3.pdf          # Compiled report
│   └── genai_log.md                       # AI assistance and verification notes
├── mikasa_vla/
│   ├── assets/coop_transport.xml          # Canonical 2-UAV MuJoCo XML scene
│   ├── controllers/se3_controller.py      # 100 Hz Lee et al. SE(3) + integral controller
│   ├── data/                              # DART collector, LeRobot v3 exporter, verifier
│   ├── envs/coop_env.py                   # Gymnasium env (500/100/10 Hz) + M1–M9 metrics
│   ├── eval/                              # Rollout runner, Wilson/McNemar/bootstrap, suite
│   ├── guidance/phi_coop.py               # Test-time Phi_coop energy sampler & Delta-z LPF
│   ├── policies/                          # C-Priv, C-CV, SmolVLAPolicyWrapper
│   └── viz/                               # LaTeX/MD tables, F1–F3 Matplotlib plots, MP4 video
├── notebooks/colab_train_smolvla.ipynb    # Training and evaluation, Colab pipeline (Py3.13/MJ3.17)
├── results/
│   ├── csv/                               # Canonical verified eval CSVs (940 rows including 80 reused)
│   ├── figures/                           # F1, F2, F3 (300 DPI PNG + vector PDF)
│   ├── tables/                            # Generated Markdown + IEEE LaTeX tables
│   ├── traces/                            # Paired 0.6 kg rollout time-series traces
│   └── videos/                            # 4 synchronized side-by-side MP4 rollout videos
├── scripts/                               # CLI entrypoints
└── tests/                                 # 24 automated unit + closed-loop MuJoCo tests
```
