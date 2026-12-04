"""Canonical per-rollout CSV schema and rollout execution helper (EL4033 Same-Scenario Protocol)."""

from __future__ import annotations

import csv
from pathlib import Path
import time
from typing import Any

import numpy as np

from mikasa_vla.envs.coop_env import CoopTransportEnv, ScenarioSpec
from mikasa_vla.policies.base import BasePolicy

CSV_COLUMNS = [
    "method",
    "tier",
    "condition",
    "mass_kg",
    "pad",
    "offset_lat_m",
    "offset_yaw_deg",
    "pad_switch_t_s",
    "cam_noise_sigma",
    "delay_steps",
    "use_integral",
    "lambda_z",
    "lambda_sep",
    "lambda_lev",
    "eta",
    "seed",
    "dual_latched",
    "success",
    "failure_mode",
    "placement_err_cm",
    "sep_err_rms_cm",
    "tilt_max_deg",
    "tension_imb_pct",
    "sag_rms_cm",
    "completion_time_s",
    "compute_ms_mean",
    "compute_ms_std",
    "guidance_ms_mean",
    "n_decisions",
]


def run_single_rollout(
    env: CoopTransportEnv,
    policy: BasePolicy,
    scenario: ScenarioSpec,
    method_label: str | None = None,
    meta_overrides: dict[str, Any] | None = None,
    save_trace_csv: Path | None = None,
) -> dict[str, Any]:
    """Run one deterministic lockstep rollout and return a canonical CSV row dict."""
    env.set_integral_compensator(bool(policy.uses_integral_compensator))
    obs, info = env.reset(options={"scenario": scenario})
    policy.reset(scenario_info={"scenario": scenario})

    step_times_ms: list[float] = []
    done = False
    while not done:
        t0 = time.perf_counter()
        pass_info = info if policy.uses_privileged_info else None
        action = policy.act(obs, pass_info)
        step_times_ms.append((time.perf_counter() - t0) * 1000.0)
        obs, _, term, trunc, info = env.step(action)
        done = term or trunc

    m = info["episode_metrics"]

    # Prefer internal inference-call timing if policy tracks per-chunk GPU inference separately
    if hasattr(policy, "decision_times_ms") and len(policy.decision_times_ms) > 0:
        comp_mean = float(np.mean(policy.decision_times_ms))
        comp_std = float(np.std(policy.decision_times_ms))
        n_dec = len(policy.decision_times_ms)
    else:
        comp_mean = float(np.mean(step_times_ms)) if step_times_ms else 0.0
        comp_std = float(np.std(step_times_ms)) if step_times_ms else 0.0
        n_dec = len(step_times_ms)

    guid_mean = (
        float(np.mean(policy.guidance_times_ms))
        if (hasattr(policy, "guidance_times_ms") and len(policy.guidance_times_ms) > 0)
        else 0.0
    )

    row: dict[str, Any] = {
        "method": method_label or policy.name,
        "tier": scenario.tier,
        "condition": scenario.condition,
        "mass_kg": scenario.mass_kg,
        "pad": scenario.target_pad,
        "offset_lat_m": round(scenario.offset_lat_m, 4),
        "offset_yaw_deg": round(scenario.offset_yaw_deg, 2),
        "pad_switch_t_s": round(scenario.pad_switch_post_latch_s, 3) if scenario.pad_switch else 0.0,
        "cam_noise_sigma": scenario.cam_noise_sigma,
        "delay_steps": 0,
        "use_integral": int(policy.uses_integral_compensator),
        "lambda_z": 0.0,
        "lambda_sep": 0.0,
        "lambda_lev": 0.0,
        "eta": 0.0,
        "seed": scenario.seed,
        "dual_latched": m["dual_latched"],
        "success": m["success"],
        "failure_mode": m["failure_mode"],
        "placement_err_cm": round(m["placement_err_cm"], 3),
        "sep_err_rms_cm": round(m["sep_err_rms_cm"], 3) if np.isfinite(m["sep_err_rms_cm"]) else np.nan,
        "tilt_max_deg": round(m["tilt_max_deg"], 3) if np.isfinite(m["tilt_max_deg"]) else np.nan,
        "tension_imb_pct": round(m["tension_imb_pct"], 3) if np.isfinite(m["tension_imb_pct"]) else np.nan,
        "sag_rms_cm": round(m["sag_rms_cm"], 3) if np.isfinite(m["sag_rms_cm"]) else np.nan,
        "completion_time_s": round(m["completion_time_s"], 3) if np.isfinite(m["completion_time_s"]) else np.nan,
        "compute_ms_mean": round(comp_mean, 3),
        "compute_ms_std": round(comp_std, 3),
        "guidance_ms_mean": round(guid_mean, 3),
        "n_decisions": n_dec,
    }
    if meta_overrides:
        row.update(meta_overrides)

    if save_trace_csv is not None and env.step_trace:
        save_trace_csv.parent.mkdir(parents=True, exist_ok=True)
        fieldnames = list(env.step_trace[0].keys())
        with open(save_trace_csv, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(env.step_trace)

    return row


def write_rollout_csv(rows: list[dict[str, Any]], out_csv: Path, append: bool = False) -> None:
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    file_exists = out_csv.exists() and out_csv.stat().st_size > 0
    mode = "a" if (append and file_exists) else "w"
    with open(out_csv, mode, newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
        if mode == "w":
            writer.writeheader()
        writer.writerows(rows)
