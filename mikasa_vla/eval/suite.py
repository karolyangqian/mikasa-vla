"""Crash-proof, per-row-resumable Experiment Suite Orchestrator for MIKASA-VLA (Phase 4).

Designed for unattended overnight Colab L4/A100 execution:
- Resumes cleanly at `(method, condition, seed)` granularity from existing CSVs (never duplicates work).
- Flushes CSV atomically every 5 rollouts and mirrors artifacts to Google Drive after every stage.
- Isolates unexpected per-rollout exceptions into `errors.log` instead of crashing the overnight run.
- Reuses pre-computed local Classical baselines (`C-Priv`, `C-CV`) and reuses Tier A/B rows inside T3.
"""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
import shutil
import time
import traceback
from typing import Any

import numpy as np
import pandas as pd

from mikasa_vla.envs.coop_env import (
    DEFAULT_SCENARIOS_PATH,
    CoopEnvConfig,
    CoopTransportEnv,
    ScenarioSpec,
    load_scenario_matrix,
)
from mikasa_vla.eval.metrics import run_single_rollout, write_rollout_csv
from mikasa_vla.guidance.phi_coop import PhiCoopConfig
from mikasa_vla.policies.base import BasePolicy
from mikasa_vla.policies.opencv_policy import OpenCVPolicy
from mikasa_vla.policies.privileged_expert import PrivilegedExpertPolicy
from mikasa_vla.policies.smolvla_policy import SmolVLAPolicyWrapper, SmolVLAWrapperConfig
from mikasa_vla.viz.plots import (
    plot_f1_scene_overview,
    plot_f2_rollout_timeseries,
    plot_f3_sensitivity_heatmap,
)
from mikasa_vla.viz.tables import generate_all_tables
from mikasa_vla.viz.video import record_side_by_side_video


@dataclass
class SuiteConfig:
    out_dir: str = "outputs/suite"
    drive_sync_dir: str | None = None
    scenarios_yaml: str = str(DEFAULT_SCENARIOS_PATH)

    # VLA checkpoint & stats
    checkpoint_path: str = ""
    stats_path: str = ""
    device: str = "cuda"
    n_exec: int = 10

    # Calibrated default Phi_coop hyperparameters
    lambda_z: float = 6.0
    lambda_sep: float = 2.0
    lambda_lev: float = 2.0
    eta: float = 0.10

    # Stage toggles
    run_classical: bool = True
    run_vla: bool = True
    run_tier_a: bool = True
    run_tier_b: bool = True
    run_ablations: bool = True
    run_sensitivity: bool = True
    run_artifacts: bool = True  # tables, F1/F2/F3 figures, side-by-side MP4 videos

    # Sensitivity grid (4x4 on 0.6 kg blue, 10 seeds = 160 rollouts)
    sens_lambda_sep_grid: tuple[float, ...] = (0.5, 1.5, 3.0, 6.0)
    sens_eta_grid: tuple[float, ...] = (0.03, 0.08, 0.15, 0.25)
    sens_condition: str = "A_m0.6_blue"

    # Optional pre-seeded Classical CSVs (skips re-running Classical on Colab!)
    seed_classical_tier_a_csv: str | None = None
    seed_classical_tier_b_csv: str | None = None


def _load_completed_keys(csv_path: Path) -> set[tuple[str, str, int]]:
    if not csv_path.exists() or csv_path.stat().st_size == 0:
        return set()
    df = pd.read_csv(csv_path)
    return {(str(r["method"]), str(r["condition"]), int(r["seed"])) for _, r in df.iterrows()}


def _sync_to_drive(local_dir: Path, drive_dir: Path | None) -> None:
    if drive_dir is None:
        return
    drive_dir.mkdir(parents=True, exist_ok=True)
    for item in local_dir.rglob("*"):
        rel = item.relative_to(local_dir)
        dst = drive_dir / rel
        if item.is_dir():
            dst.mkdir(parents=True, exist_ok=True)
        else:
            dst.parent.mkdir(parents=True, exist_ok=True)
            if (not dst.exists()) or (item.stat().st_mtime > dst.stat().st_mtime + 0.5):
                shutil.copy2(item, dst)


def _seed_csv_if_needed(target_csv: Path, seed_csv: str | None) -> None:
    if seed_csv is None:
        return
    src = Path(seed_csv)
    if not src.exists():
        return
    if not target_csv.exists():
        target_csv.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, target_csv)
        return
    df_dst = pd.read_csv(target_csv)
    df_src = pd.read_csv(src)
    existing = _load_completed_keys(target_csv)
    new_rows = [
        row.to_dict()
        for _, row in df_src.iterrows()
        if (str(row["method"]), str(row["condition"]), int(row["seed"])) not in existing
    ]
    if new_rows:
        write_rollout_csv(new_rows, target_csv, append=True)


def _eval_method_resumable(
    label: str,
    policy: BasePolicy,
    scenarios: list[ScenarioSpec],
    out_csv: Path,
    render_images: bool,
    meta_overrides: dict[str, Any] | None,
    error_log: Path,
    trace_dir: Path | None = None,
    trace_condition: str | None = None,
    trace_seeds: tuple[int, ...] = (1000,),
    flush_every: int = 5,
) -> int:
    """Run all uncompleted `(label, condition, seed)` scenarios safely with periodic CSV flushes."""
    completed = _load_completed_keys(out_csv)
    pending = [sc for sc in scenarios if (label, sc.condition, int(sc.seed)) not in completed]
    if not pending:
        print(f"[suite] {label}: already complete ({len(scenarios)}/{len(scenarios)}) in {out_csv.name}")
        return 0

    print(f"[suite] {label}: running {len(pending)}/{len(scenarios)} pending rollouts -> {out_csv.name}")
    env = CoopTransportEnv(
        CoopEnvConfig(
            render_images=render_images,
            enable_proprio_noise=True,
            use_integral_compensator=bool(policy.uses_integral_compensator),
        )
    )

    buffer: list[dict[str, Any]] = []
    t0 = time.perf_counter()
    done_count = 0
    try:
        for sc in pending:
            trace_path = None
            if (
                trace_dir is not None
                and sc.seed in trace_seeds
                and (trace_condition is None or sc.condition == trace_condition)
            ):
                safe_lbl = label.replace(" ", "_").replace("+", "plus").replace("/", "_")
                trace_path = trace_dir / f"{safe_lbl}_{sc.condition}_s{sc.seed}.csv"

            try:
                row = run_single_rollout(
                    env=env,
                    policy=policy,
                    scenario=sc,
                    method_label=label,
                    meta_overrides=meta_overrides,
                    save_trace_csv=trace_path,
                )
            except Exception:
                with open(error_log, "a", encoding="utf-8") as ef:
                    ef.write(f"\n=== ERROR {label} | {sc.condition} | seed={sc.seed} ===\n")
                    traceback.print_exc(file=ef)
                print(f"  [WARN] {label} | {sc.condition} | seed={sc.seed} failed (logged to {error_log.name})")
                try:
                    import torch
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                except Exception:
                    pass
                continue

            buffer.append(row)
            done_count += 1
            if len(buffer) >= flush_every:
                write_rollout_csv(buffer, out_csv, append=True)
                buffer.clear()
                print(
                    f"  [{label}] {done_count}/{len(pending)} done | "
                    f"elapsed={(time.perf_counter() - t0)/60:.1f} min"
                )
        if buffer:
            write_rollout_csv(buffer, out_csv, append=True)
            buffer.clear()
    finally:
        env.close()

    return done_count


def _build_vla(cfg: SuiteConfig, variant: str, phi_cfg: PhiCoopConfig | None = None) -> SmolVLAPolicyWrapper:
    return SmolVLAPolicyWrapper(
        SmolVLAWrapperConfig(
            checkpoint_path=cfg.checkpoint_path,
            stats_path=cfg.stats_path,
            device=cfg.device,
            variant=variant,
            n_exec=cfg.n_exec,
            phi_cfg=phi_cfg or PhiCoopConfig(
                lambda_z=cfg.lambda_z,
                lambda_sep=cfg.lambda_sep,
                lambda_lev=cfg.lambda_lev,
                eta=cfg.eta,
            ),
        )
    )


def _get_cam_mats() -> dict[str, np.ndarray]:
    env = CoopTransportEnv(CoopEnvConfig(render_images=False))
    try:
        env.reset()
        return env.get_camera_matrices("cam_top_oblique")
    finally:
        env.close()


def run_experiment_suite(cfg: SuiteConfig) -> dict[str, Any]:
    """Execute the full resumable MIKASA-VLA Phase 4 evaluation and artifact generation suite."""
    os.environ.setdefault("MUJOCO_GL", "egl")
    out_dir = Path(cfg.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    drive_dir = Path(cfg.drive_sync_dir) if cfg.drive_sync_dir else None
    trace_dir = out_dir / "traces"
    error_log = out_dir / "errors.log"

    tier_a_csv = out_dir / "tier_a.csv"
    tier_b_csv = out_dir / "tier_b.csv"
    ablations_csv = out_dir / "ablations.csv"
    sensitivity_csv = out_dir / "sensitivity.csv"

    # Pull any pre-computed local Classical baselines (avoids wasting GPU time on Colab)
    _seed_csv_if_needed(tier_a_csv, cfg.seed_classical_tier_a_csv)
    _seed_csv_if_needed(tier_b_csv, cfg.seed_classical_tier_b_csv)
    # Also restore existing progress from Google Drive if resuming after a Colab disconnect
    if drive_dir is not None:
        for fname in ("tier_a.csv", "tier_b.csv", "ablations.csv", "sensitivity.csv"):
            dfile = drive_dir / fname
            if dfile.exists():
                _seed_csv_if_needed(out_dir / fname, str(dfile))

    cam_mats = _get_cam_mats()
    tier_a_all = load_scenario_matrix(cfg.scenarios_yaml, tier="A")
    tier_a_abl = load_scenario_matrix(cfg.scenarios_yaml, tier="A", ablation_subset=True)
    tier_b_all = load_scenario_matrix(cfg.scenarios_yaml, tier="B")
    tier_b_no_noise = [s for s in tier_b_all if s.cam_noise_sigma == 0.0]
    tier_b_08 = [s for s in tier_b_all if s.condition == "B_mass_0.8kg"]

    # Single GPU-resident SmolVLA wrapper reused across all variants/ablations/grid cells (zero VRAM leaks!)
    shared_vla: SmolVLAPolicyWrapper | None = None

    def get_vla(variant: str, pcfg: PhiCoopConfig | None = None) -> SmolVLAPolicyWrapper:
        nonlocal shared_vla
        eff_phi = pcfg or PhiCoopConfig(
            lambda_z=cfg.lambda_z,
            lambda_sep=cfg.lambda_sep,
            lambda_lev=cfg.lambda_lev,
            eta=cfg.eta,
        )
        if shared_vla is None:
            shared_vla = _build_vla(cfg, variant, eff_phi)
        else:
            shared_vla.reconfigure(variant=variant, phi_cfg=eff_phi, n_exec=cfg.n_exec)
        return shared_vla

    vla_meta_base = {
        "lambda_z": cfg.lambda_z,
        "lambda_sep": cfg.lambda_sep,
        "lambda_lev": cfg.lambda_lev,
        "eta": cfg.eta,
    }

    # --- STAGE 1: Tier A (60 paired rollouts per method) ---
    if cfg.run_tier_a:
        if cfg.run_classical:
            _eval_method_resumable(
                "C-Priv", PrivilegedExpertPolicy(), tier_a_all, tier_a_csv, False,
                None, error_log, trace_dir=trace_dir, trace_condition="A_m0.6_blue",
            )
            _sync_to_drive(out_dir, drive_dir)
            _eval_method_resumable(
                "C-CV", OpenCVPolicy(cam_mats), tier_a_all, tier_a_csv, True,
                None, error_log, trace_dir=trace_dir, trace_condition="A_m0.6_blue",
            )
            _sync_to_drive(out_dir, drive_dir)
        if cfg.run_vla:
            _eval_method_resumable(
                "V-Naive", get_vla("v_naive"), tier_a_all, tier_a_csv, True,
                None, error_log, trace_dir=trace_dir, trace_condition="A_m0.6_blue",
            )
            _sync_to_drive(out_dir, drive_dir)
            _eval_method_resumable(
                "V-Guided", get_vla("v_guided"), tier_a_all, tier_a_csv, True,
                vla_meta_base, error_log, trace_dir=trace_dir, trace_condition="A_m0.6_blue",
            )
            _sync_to_drive(out_dir, drive_dir)

    # --- STAGE 2: Tier B Held-Out Stress (6 conditions x 10 seeds) ---
    if cfg.run_tier_b:
        if cfg.run_classical:
            _eval_method_resumable(
                "C-Priv", PrivilegedExpertPolicy(), tier_b_no_noise, tier_b_csv, False, None, error_log
            )
            _sync_to_drive(out_dir, drive_dir)
            _eval_method_resumable(
                "C-CV", OpenCVPolicy(cam_mats), tier_b_all, tier_b_csv, True, None, error_log
            )
            _sync_to_drive(out_dir, drive_dir)
        if cfg.run_vla:
            _eval_method_resumable(
                "V-Naive", get_vla("v_naive"), tier_b_all, tier_b_csv, True, None, error_log
            )
            _sync_to_drive(out_dir, drive_dir)
            _eval_method_resumable(
                "V-Guided", get_vla("v_guided"), tier_b_all, tier_b_csv, True, vla_meta_base, error_log
            )
            _sync_to_drive(out_dir, drive_dir)

    # --- STAGE 3: Table T3 Ablations (30 Tier A + 10 Tier B 0.8 kg, incl. V-Naive+Int) ---
    if cfg.run_ablations and cfg.run_vla:
        abl_scenarios = tier_a_abl + tier_b_08
        # Reuse existing V-Naive & V-Guided rows into ablations.csv to save 80 GPU rollouts!
        for src_csv in (tier_a_csv, tier_b_csv):
            if src_csv.exists():
                df_src = pd.read_csv(src_csv)
                done_abl = _load_completed_keys(ablations_csv)
                valid_set = {(s.condition, int(s.seed)) for s in abl_scenarios}
                copied = []
                for _, r in df_src.iterrows():
                    m_name = str(r["method"])
                    mapped = "Full Phi_coop" if m_name == "V-Guided" else ("V-Naive" if m_name == "V-Naive" else None)
                    if mapped and (str(r["condition"]), int(r["seed"])) in valid_set:
                        if (mapped, str(r["condition"]), int(r["seed"])) not in done_abl:
                            d = r.to_dict()
                            d["method"] = mapped
                            copied.append(d)
                if copied:
                    write_rollout_csv(copied, ablations_csv, append=True)

        ablation_specs: list[tuple[str, str, PhiCoopConfig | None]] = [
            ("V-Naive", "v_naive", None),
            ("V-Naive+Int", "v_naive_int", None),
            (
                "Full Phi_coop",
                "v_guided",
                PhiCoopConfig(lambda_z=cfg.lambda_z, lambda_sep=cfg.lambda_sep, lambda_lev=cfg.lambda_lev, eta=cfg.eta),
            ),
            (
                "w/o sag",
                "v_guided",
                PhiCoopConfig(lambda_z=0.0, lambda_sep=cfg.lambda_sep, lambda_lev=cfg.lambda_lev, eta=cfg.eta),
            ),
            (
                "w/o separation",
                "v_guided",
                PhiCoopConfig(lambda_z=cfg.lambda_z, lambda_sep=0.0, lambda_lev=cfg.lambda_lev, eta=cfg.eta),
            ),
            (
                "w/o level",
                "v_guided",
                PhiCoopConfig(lambda_z=cfg.lambda_z, lambda_sep=cfg.lambda_sep, lambda_lev=0.0, eta=cfg.eta),
            ),
            (
                "w/o phase gating",
                "v_guided",
                PhiCoopConfig(
                    lambda_z=cfg.lambda_z, lambda_sep=cfg.lambda_sep, lambda_lev=cfg.lambda_lev,
                    eta=cfg.eta, phase_gating=False,
                ),
            ),
            (
                "Fixed Delta-z",
                "v_guided",
                PhiCoopConfig(
                    lambda_z=cfg.lambda_z, lambda_sep=cfg.lambda_sep, lambda_lev=cfg.lambda_lev,
                    eta=cfg.eta, delta_z_mode="fixed", fixed_delta_z_m=0.14,
                ),
            ),
        ]
        for abl_label, variant, pcfg in ablation_specs:
            meta = (
                {"lambda_z": pcfg.lambda_z, "lambda_sep": pcfg.lambda_sep, "lambda_lev": pcfg.lambda_lev, "eta": pcfg.eta}
                if pcfg is not None
                else None
            )
            _eval_method_resumable(
                abl_label, get_vla(variant, pcfg), abl_scenarios, ablations_csv, True, meta, error_log
            )
            _sync_to_drive(out_dir, drive_dir)

    # --- STAGE 4: Fig. F3 Sensitivity Sweep (4x4 grid on A_m0.6_blue, 10 seeds) ---
    if cfg.run_sensitivity and cfg.run_vla:
        sens_scenarios = [s for s in tier_a_all if s.condition == cfg.sens_condition]
        for l_sep in cfg.sens_lambda_sep_grid:
            for eta_v in cfg.sens_eta_grid:
                lbl = f"sens_ls{l_sep:g}_e{eta_v:g}"
                pcfg = PhiCoopConfig(
                    lambda_z=cfg.lambda_z, lambda_sep=l_sep, lambda_lev=cfg.lambda_lev, eta=eta_v
                )
                meta = {"lambda_z": cfg.lambda_z, "lambda_sep": l_sep, "lambda_lev": cfg.lambda_lev, "eta": eta_v}
                _eval_method_resumable(
                    lbl, get_vla("v_guided", pcfg), sens_scenarios, sensitivity_csv, True, meta, error_log
                )
            _sync_to_drive(out_dir, drive_dir)

    # --- STAGE 5: Publication Tables, Figures & Side-by-Side MP4 Demo Videos ---
    artifact_report: dict[str, Any] = {}
    if cfg.run_artifacts:
        def _safe_stage5(tag: str, fn) -> Any:
            try:
                return fn()
            except Exception:
                with open(error_log, "a", encoding="utf-8") as ef:
                    ef.write(f"\n=== ARTIFACT ERROR: {tag} ===\n")
                    traceback.print_exc(file=ef)
                print(f"  [WARN] Artifact '{tag}' failed (logged to {error_log.name})")
                return None

        tables_out = _safe_stage5(
            "tables",
            lambda: generate_all_tables(
                tier_a_csv=tier_a_csv if tier_a_csv.exists() else None,
                tier_b_csv=tier_b_csv if tier_b_csv.exists() else None,
                ablations_csv=ablations_csv if ablations_csv.exists() else None,
                out_dir=out_dir / "tables",
            ),
        )
        if tables_out:
            artifact_report["tables"] = tables_out

        fig_dir = out_dir / "figures"
        f1 = _safe_stage5("F1_scene_overview", lambda: plot_f1_scene_overview(fig_dir / "F1_scene_overview"))
        if f1:
            artifact_report["F1"] = str(f1[0])

        t_naive = trace_dir / "V-Naive_A_m0.6_blue_s1000.csv"
        t_guided = trace_dir / "V-Guided_A_m0.6_blue_s1000.csv"
        if t_naive.exists() and t_guided.exists():
            f2 = _safe_stage5(
                "F2_rollout_timeseries",
                lambda: plot_f2_rollout_timeseries(t_naive, t_guided, fig_dir / "F2_rollout_timeseries"),
            )
            if f2:
                artifact_report["F2"] = str(f2[0])

        if sensitivity_csv.exists():
            f3 = _safe_stage5(
                "F3_sensitivity_heatmap",
                lambda: plot_f3_sensitivity_heatmap(sensitivity_csv, fig_dir / "F3_sensitivity_heatmap"),
            )
            if f3:
                artifact_report["F3"] = str(f3[0])

        # Synchronized side-by-side videos (C-CV | V-Naive | V-Guided) when VLA is enabled
        vid_dir = out_dir / "videos"
        if cfg.run_vla and cfg.checkpoint_path:
            demo_scenarios = [
                ("demo_tierA_0.6kg_blue_s1000.mp4", next(s for s in tier_a_all if s.condition == "A_m0.6_blue" and s.seed == 1000)),
                ("demo_tierB_0.8kg_ood_s2000.mp4", next(s for s in tier_b_all if s.condition == "B_mass_0.8kg" and s.seed == 2000)),
                ("demo_tierB_pad_switch_s2000.mp4", next(s for s in tier_b_all if s.condition == "B_mid_flight_switch" and s.seed == 2000)),
            ]
            # Automatically include 1 representative V-Naive or V-Guided failure case (EL4033 video requirement)
            if tier_a_csv.exists():
                df_a = pd.read_csv(tier_a_csv)
                fails = df_a[(df_a["method"] == "V-Naive") & (df_a["success"] == 0)]
                if len(fails) > 0:
                    frow = fails.iloc[0]
                    match = [s for s in tier_a_all if s.condition == str(frow["condition"]) and s.seed == int(frow["seed"])]
                    if match:
                        demo_scenarios.append((f"demo_failure_{match[0].condition}_s{match[0].seed}.mp4", match[0]))

            class _ReconfigProxy(BasePolicy):
                def __init__(self, variant_name: str):
                    self._v = variant_name
                    self.name = variant_name
                    self.uses_integral_compensator = False
                    self.uses_privileged_info = False

                def reset(self, scenario_info=None):
                    get_vla(self._v).reset(scenario_info)

                def act(self, obs, info=None):
                    assert shared_vla is not None
                    return shared_vla.act(obs, info)

            vid_paths = []
            for vname, vsc in demo_scenarios:
                vpath = vid_dir / vname
                if not vpath.exists():
                    pols: list[tuple[str, BasePolicy]] = [
                        ("C-CV (OpenCV)", OpenCVPolicy(cam_mats)),
                        ("V-Naive", _ReconfigProxy("v_naive")),
                        ("V-Guided (Phi)", _ReconfigProxy("v_guided")),
                    ]
                    res = _safe_stage5(f"video:{vname}", lambda p=pols, s=vsc, vp=vpath: record_side_by_side_video(p, s, vp))
                    if res is None:
                        continue
                vid_paths.append(str(vpath))
            artifact_report["videos"] = vid_paths

        _sync_to_drive(out_dir, drive_dir)

    return artifact_report
