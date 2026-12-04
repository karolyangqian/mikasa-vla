# MIKASA-VLA

**Multi-UAV Imitation and Kinetic-Aware Sampling Architecture**  
EL4033 Robotics — Institut Teknologi Bandung (Group 3: Karol & Bennaya)

MIKASA-VLA benchmarks classical SE(3) cooperative control against a fine-tuned **SmolVLA (450M)** vision-language-action policy augmented with a training-free, test-time cooperative energy guidance sampler ($\Phi_{\text{coop}}$) for dual-quadrotor slung-beam transport in MuJoCo.

---

## Architecture Overview

- **Physics & Control (`mikasa_vla/assets/`, `mikasa_vla/controllers/`, `mikasa_vla/envs/`):**
  - 500 Hz MuJoCo dynamics, 100 Hz Lee et al. SE(3) geometric tracking controller with toggleable vertical integral compensator ($k_{I,z}=24.0$), and 10 Hz high-level policy interface (`8-D` action: two 3-D waypoints + two Schmitt-hysteresis latch commands; `20-D` noisy proprioceptive state; two fixed oblique `256x256` RGB cameras).
  - Dual `0.80 kg` symmetric X-4 quadrotors (`48 N` total thrust; TWR `1.88` at `1.0 kg` payload), unilateral spatial tendon tethers (`L=0.45 m`), rigid `0.25 m` hurdle at `x=0`, and language-conditioned Blue/Red delivery pads.
- **Baselines (`mikasa_vla/policies/`):**
  - `C-Priv`: Privileged-state cooperative planner + SE(3) with integral compensator (oracle reference).
  - `C-CV`: Vision-based OpenCV oblique-homography perception + SE(3) with integral compensator.
  - `V-Naive` / `V-Naive+Int`: Fine-tuned `lerobot/smolvla_base` flow-matching policy (PD-only / with inner-loop integral).
  - `V-Guided`: `SmolVLA` + test-time $\Phi_{\text{coop}}$ velocity-hook guidance (`denoise_step`) with oracle-free thrust-residual sag estimation, formation separation, beam leveling, and dual-latched phase gating.
- **Dataset Pipeline (`mikasa_vla/data/`):**
  - Chunk-safe DART trajectory collector (`359` filtered episodes: `341` train / `18` val, `50` re-targeting sub-episodes, disjoint test seeds) and LeRobot v3 exporter.
- **Evaluation & Publication Artifacts (`mikasa_vla/eval/`, `mikasa_vla/viz/`):**
  - Canonical Tier A (`n=60` paired rollouts/method), Tier B held-out stress (`0.8/1.0 kg`, OOD offset, mid-flight pad switch, camera noise L1/L2), Table `T3` ablations, and `4x4` sensitivity sweep (`F3`).
  - Crash-proof, per-row-resumable suite runner (`scripts/run_experiment_suite.py`) outputting IEEEtran LaTeX/Markdown tables (`T1`, `T1b`, `T2`, `T3`, `A1`), 300 DPI PNG/PDF figures (`F1`, `F2`, `F3`), and synchronized side-by-side MP4 rollout videos.

---

## Local Setup (CPU / Headless EGL)

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements-local.txt
pip install -e . --no-deps
```

Verify the full test suite (`23` unit + closed-loop MuJoCo tests):

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 MUJOCO_GL=egl .venv/bin/pytest -v
```

---

## Key Commands

### 1. Run Classical Baselines (`C-Priv` & `C-CV`, Tier A + Tier B)
```bash
MUJOCO_GL=egl .venv/bin/python scripts/run_experiment_suite.py \
  --classical_only \
  --out_dir outputs/classical_baselines \
  --skip_ablations --skip_sensitivity
```

### 2. Generate & Verify Chunk-Safe DART Dataset
```bash
MUJOCO_GL=egl .venv/bin/python scripts/generate_dataset.py --out_dir data/mikasa_raw_v2
MUJOCO_GL=egl .venv/bin/python scripts/verify_dataset.py --raw_dir data/mikasa_raw_v2 --check_videos 10 --replay_count 5
```

### 3. Overnight Colab L4 / A100 Training & Full Phase 4 Evaluation
Open [`notebooks/colab_train_smolvla.ipynb`](notebooks/colab_train_smolvla.ipynb) in Google Colab on an **L4 (24 GB)** or **A100 (40/80 GB)** GPU runtime and run **Runtime -> Run all**:
- Auto-tunes batch size (`32` on L4 / `64` on A100), AMP, TF32, and PyAV decoding on local `/content/` SSD.
- Runs a 1,000-step smoke train + live closed-loop `SmolVLAPolicyWrapper` and $\Phi_{\text{coop}}$ hook gate before launching the 20,000-step fine-tune.
- Resumes automatically from Google Drive checkpoints and executes the full Phase 4 VLA evaluation suite (reusing pre-computed local Classical baselines), mirroring all CSVs, LaTeX tables, figures, and side-by-side MP4 videos to `MyDrive/MIKASA_VLA/artifacts/`.

### 4. Standalone Artifact Regeneration
```bash
# Regenerate Markdown + IEEEtran LaTeX tables from CSVs
.venv/bin/python scripts/aggregate_tables.py \
  --tier_a outputs/suite/tier_a.csv \
  --tier_b outputs/suite/tier_b.csv \
  --ablations outputs/suite/ablations.csv \
  --out_dir outputs/suite/tables

# Regenerate F1/F2/F3 figures (300 DPI PNG + vector PDF)
MUJOCO_GL=egl .venv/bin/python scripts/plot_results.py \
  --out_dir outputs/suite/figures \
  --trace_naive outputs/suite/traces/V-Naive_A_m0.6_blue_s1000.csv \
  --trace_guided outputs/suite/traces/V-Guided_A_m0.6_blue_s1000.csv \
  --sensitivity_csv outputs/suite/sensitivity.csv
```

---

## Repository Structure

```text
mikasa-vla/
├── configs/scenarios.yaml                # Deterministic Tier A & Tier B scenario matrix
├── docs/
│   ├── MIKASA-VLA_Execution_Plan_Revised.pdf
│   ├── experiment-metrics-and-tables.md  # Canonical CSV schema & statistical definitions
│   └── genai_log.md                      # EL4033 GenAI usage disclosure log
├── mikasa_vla/
│   ├── assets/coop_transport.xml         # Canonical dual-UAV MuJoCo XML model
│   ├── controllers/se3_controller.py     # 100 Hz Lee et al. SE(3) + toggleable integral
│   ├── envs/coop_env.py                  # Gymnasium wrapper (500/100/10 Hz)
│   ├── policies/                         # C-Priv, C-CV, SmolVLA wrapper (V-Naive / V-Guided)
│   ├── guidance/phi_coop.py              # Test-time Phi_coop energy sampler
│   ├── data/                             # DART collector, LeRobot v3 exporter, verifier
│   ├── eval/                             # Rollout metrics, Wilson/McNemar/bootstrap stats, suite
│   └── viz/                              # IEEE LaTeX/MD tables, F1/F2/F3 plots, MP4 video recorder
├── notebooks/colab_train_smolvla.ipynb   # End-to-end unattended L4/A100 Colab pipeline
├── scripts/                              # Thin CLI entrypoints
└── tests/                                # 23 unit + closed-loop MuJoCo tests
```
