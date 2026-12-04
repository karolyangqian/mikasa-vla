"""Phase 4 automated tests for IEEE tables, publication plots, side-by-side video, and suite resume."""

from pathlib import Path
import numpy as np
import pandas as pd

from mikasa_vla.envs.coop_env import CoopEnvConfig, CoopTransportEnv, ScenarioSpec
from mikasa_vla.eval.suite import _load_completed_keys, _seed_csv_if_needed
from mikasa_vla.policies.privileged_expert import PrivilegedExpertPolicy
from mikasa_vla.viz.plots import (
    plot_f1_scene_overview,
    plot_f2_rollout_timeseries,
    plot_f3_sensitivity_heatmap,
)
from mikasa_vla.viz.tables import generate_all_tables
from mikasa_vla.viz.video import record_side_by_side_video


def test_tables_and_f3_heatmap_generation(tmp_path: Path):
    # Synthetic Tier A, Tier B, Ablation, and Sensitivity CSVs
    tier_a_rows = []
    for method, sr_prob, sag, sep, tilt in [
        ("C-Priv", 1.0, 4.0, 0.0, 0.1),
        ("C-CV", 0.95, 4.2, 0.2, 0.2),
        ("V-Naive", 0.40, 21.0, 7.5, 9.0),
        ("V-Guided", 0.85, 5.1, 2.2, 2.8),
    ]:
        for idx, seed in enumerate(range(1000, 1010)):
            ok = int((idx / 10.0) < sr_prob)
            tier_a_rows.append(
                {
                    "method": method, "tier": "A", "condition": "A_m0.6_blue", "mass_kg": 0.6,
                    "pad": "blue", "offset_lat_m": 0.05, "offset_yaw_deg": 4.0, "pad_switch_t_s": 0.0,
                    "cam_noise_sigma": 0.0, "delay_steps": 0, "use_integral": int("C-" in method),
                    "lambda_z": 6.0 if method == "V-Guided" else 0.0, "lambda_sep": 2.0, "lambda_lev": 2.0,
                    "eta": 0.10, "seed": seed, "dual_latched": 1, "success": ok,
                    "failure_mode": "none" if ok else "hurdle_collision",
                    "placement_err_cm": 4.0 if ok else 95.0, "sep_err_rms_cm": sep, "tilt_max_deg": tilt,
                    "tension_imb_pct": 5.0, "sag_rms_cm": sag, "completion_time_s": 15.0 if ok else np.nan,
                    "compute_ms_mean": 45.0 if "V-" in method else 0.05, "compute_ms_std": 1.0,
                    "guidance_ms_mean": 0.4 if method == "V-Guided" else 0.0, "n_decisions": 16,
                }
            )
    tier_a_csv = tmp_path / "tier_a.csv"
    pd.DataFrame(tier_a_rows).to_csv(tier_a_csv, index=False)

    # Also test resumable CSV key seeding (zero duplicates)
    merged_csv = tmp_path / "merged.csv"
    _seed_csv_if_needed(merged_csv, str(tier_a_csv))
    _seed_csv_if_needed(merged_csv, str(tier_a_csv))
    assert len(_load_completed_keys(merged_csv)) == len(tier_a_rows)
    assert len(pd.read_csv(merged_csv)) == len(tier_a_rows)

    tables = generate_all_tables(tier_a_csv, None, None, tmp_path / "tables")
    assert Path(tables["T1_tier_a"]).exists()
    assert Path(tables["T1b_paired"]).exists()
    assert Path(tables["markdown"]).exists()
    tex_txt = Path(tables["T1_tier_a"]).read_text(encoding="utf-8")
    assert r"\toprule" in tex_txt and "V-Guided" in tex_txt

    # Synthetic sensitivity grid -> F3 heatmap
    sens_rows = []
    for ls in (0.5, 1.5, 3.0, 6.0):
        for eta in (0.03, 0.08, 0.15, 0.25):
            sr = 1 if (eta <= 0.15 and ls >= 1.5) else 0
            sens_rows.append(
                {
                    "lambda_sep": ls, "eta": eta, "success": sr, "dual_latched": 1,
                    "sep_err_rms_cm": 2.0 + abs(eta - 0.10) * 30.0, "sag_rms_cm": 4.5,
                }
            )
    sens_csv = tmp_path / "sens.csv"
    pd.DataFrame(sens_rows).to_csv(sens_csv, index=False)
    png3, pdf3 = plot_f3_sensitivity_heatmap(sens_csv, tmp_path / "F3_heatmap")
    assert png3.exists() and pdf3.exists() and png3.stat().st_size > 10_000


def test_f1_f2_and_side_by_side_video_render(tmp_path: Path):
    png1, pdf1 = plot_f1_scene_overview(tmp_path / "F1_scene")
    assert png1.exists() and pdf1.exists() and png1.stat().st_size > 10_000

    # Generate 2 short traces (Integral ON vs PD-only) and verify F2 time-series plot
    sc = ScenarioSpec(mass_kg=0.6, target_pad="blue", seed=1000, offset_lat_m=0.05, offset_yaw_deg=-5.0)
    traces = {}
    for label, use_int in [("int", True), ("pd", False)]:
        env = CoopTransportEnv(CoopEnvConfig(render_images=False, use_integral_compensator=use_int))
        pol = PrivilegedExpertPolicy()
        obs, info = env.reset(options={"scenario": sc})
        pol.reset()
        done = False
        while not done:
            obs, _, term, trunc, info = env.step(pol.act(obs, info))
            done = term or trunc
        tp = tmp_path / f"trace_{label}.csv"
        pd.DataFrame(env.step_trace).to_csv(tp, index=False)
        traces[label] = tp
        env.close()

    png2, pdf2 = plot_f2_rollout_timeseries(
        traces["pd"], traces["int"], tmp_path / "F2_ts",
        label_baseline="PD-Only (No Int)", label_guided="Integral SE(3)",
    )
    assert png2.exists() and pdf2.exists() and png2.stat().st_size > 10_000

    # Record synchronized side-by-side MP4 video (2 panels)
    pol_pd = PrivilegedExpertPolicy()
    pol_pd.uses_integral_compensator = False
    vid_res = record_side_by_side_video(
        [("PD-Only", pol_pd), ("C-Priv (Integral)", PrivilegedExpertPolicy())],
        sc,
        tmp_path / "sbs.mp4",
    )
    assert Path(vid_res["out_mp4"]).exists()
    assert Path(vid_res["out_mp4"]).stat().st_size > 20_000
