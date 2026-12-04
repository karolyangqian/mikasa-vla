#!/usr/bin/env python3
"""Unified Same-Scenario Evaluation Harness for MIKASA-VLA (C-Priv, C-CV, V-Naive, V-Naive+Int, V-Guided).

Examples:
    # Run Classical-Privileged on full Tier A (60 paired rollouts)
    MUJOCO_GL=egl .venv/bin/python scripts/evaluate.py \
        --method c_priv --tier A --out outputs/eval_tier_a.csv

    # Run Classical-OpenCV on full Tier A (appending to same CSV for paired comparison)
    MUJOCO_GL=egl .venv/bin/python scripts/evaluate.py \
        --method c_cv --tier A --out outputs/eval_tier_a.csv --append

    # Run SmolVLA + Phi_coop on Colab A100
    MUJOCO_GL=egl python scripts/evaluate.py \
        --method v_guided --tier A --checkpoint /content/ckpt/pretrained_model \
        --stats /content/ckpt/dataset_stats.json --out outputs/eval_tier_a.csv --append
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import time

import pandas as pd

from mikasa_vla.envs.coop_env import (
    DEFAULT_SCENARIOS_PATH,
    CoopEnvConfig,
    CoopTransportEnv,
    load_scenario_matrix,
)
from mikasa_vla.eval.metrics import run_single_rollout, write_rollout_csv
from mikasa_vla.eval.stats import summarize_method_df
from mikasa_vla.guidance.phi_coop import PhiCoopConfig
from mikasa_vla.policies.opencv_policy import OpenCVPolicy
from mikasa_vla.policies.privileged_expert import PrivilegedExpertPolicy
from mikasa_vla.policies.smolvla_policy import SmolVLAPolicyWrapper, SmolVLAWrapperConfig


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run MIKASA-VLA unified same-scenario evaluation.")
    p.add_argument(
        "--method",
        type=str,
        required=True,
        choices=["c_priv", "c_cv", "v_naive", "v_naive_int", "v_guided"],
    )
    p.add_argument("--method_label", type=str, default=None, help="Optional custom label (e.g. for T5 ablations)")
    p.add_argument("--tier", type=str, default="A", choices=["A", "B"])
    p.add_argument("--condition", type=str, default=None, help="Filter to a single condition name (e.g. B_mass_0.8kg)")
    p.add_argument("--ablation_subset", action="store_true", help="Use Tier A 30-rollout ablation subset")
    p.add_argument("--max_scenarios", type=int, default=None, help="Optional cap for quick smoke tests")
    p.add_argument("--scenarios", type=str, default=str(DEFAULT_SCENARIOS_PATH))
    p.add_argument("--out", type=str, required=True, help="Output canonical rollout CSV path")
    p.add_argument("--append", action="store_true", help="Append rows to existing CSV")
    p.add_argument("--trace_dir", type=str, default=None, help="Optional directory to dump per-step CSV traces (for Fig F2)")
    p.add_argument("--trace_seeds", type=int, nargs="*", default=[1000], help="Seeds to dump per-step traces for")

    # VLA & Phi_coop options
    p.add_argument("--checkpoint", type=str, default="", help="SmolVLA pretrained_model path")
    p.add_argument("--stats", type=str, default="", help="Path to dataset_stats.json or manifest.json")
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--n_exec", type=int, default=10)
    p.add_argument("--delay_steps", type=int, default=0)
    p.add_argument("--lambda_z", type=float, default=6.0)
    p.add_argument("--lambda_sep", type=float, default=2.0)
    p.add_argument("--lambda_lev", type=float, default=2.0)
    p.add_argument("--eta", type=float, default=0.10)
    p.add_argument("--no_phase_gating", action="store_true")
    p.add_argument("--delta_z_mode", type=str, default="thrust_residual", choices=["thrust_residual", "droop_lpf", "fixed"])
    p.add_argument("--fixed_delta_z", type=float, default=0.14)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    os.environ.setdefault("MUJOCO_GL", "egl")

    scenarios = load_scenario_matrix(
        yaml_path=args.scenarios,
        tier=args.tier,
        ablation_subset=args.ablation_subset,
    )
    if args.condition:
        scenarios = [s for s in scenarios if s.condition == args.condition]
    if args.max_scenarios is not None:
        scenarios = scenarios[: args.max_scenarios]
    if not scenarios:
        raise SystemExit("No matching scenarios found.")

    need_images = args.method != "c_priv"
    env = CoopTransportEnv(
        CoopEnvConfig(
            render_images=need_images,
            enable_proprio_noise=True,
            use_integral_compensator=args.method in ("c_priv", "c_cv", "v_naive_int"),
        )
    )

    meta_overrides = {
        "delay_steps": int(args.delay_steps),
        "lambda_z": float(args.lambda_z) if args.method == "v_guided" else 0.0,
        "lambda_sep": float(args.lambda_sep) if args.method == "v_guided" else 0.0,
        "lambda_lev": float(args.lambda_lev) if args.method == "v_guided" else 0.0,
        "eta": float(args.eta) if args.method == "v_guided" else 0.0,
    }

    if args.method == "c_priv":
        policy = PrivilegedExpertPolicy()
    elif args.method == "c_cv":
        env.reset()
        policy = OpenCVPolicy(env.get_camera_matrices("cam_top_oblique"))
    else:
        phi_cfg = PhiCoopConfig(
            lambda_z=args.lambda_z,
            lambda_sep=args.lambda_sep,
            lambda_lev=args.lambda_lev,
            eta=args.eta,
            phase_gating=not args.no_phase_gating,
            delta_z_mode=args.delta_z_mode,
            fixed_delta_z_m=args.fixed_delta_z,
        )
        policy = SmolVLAPolicyWrapper(
            SmolVLAWrapperConfig(
                checkpoint_path=args.checkpoint,
                stats_path=args.stats,
                device=args.device,
                variant=args.method,
                n_exec=args.n_exec,
                delay_steps=args.delay_steps,
                phi_cfg=phi_cfg,
            )
        )

    label = args.method_label or policy.name
    t_start = time.perf_counter()
    rows = []
    try:
        for i, sc in enumerate(scenarios):
            trace_path = None
            if args.trace_dir and sc.seed in args.trace_seeds:
                safe_lbl = label.replace(" ", "_").replace("+", "plus").replace("/", "_")
                trace_path = Path(args.trace_dir) / f"{safe_lbl}_{sc.condition}_s{sc.seed}.csv"
            row = run_single_rollout(
                env=env,
                policy=policy,
                scenario=sc,
                method_label=label,
                meta_overrides=meta_overrides,
                save_trace_csv=trace_path,
            )
            rows.append(row)
            if (i + 1) % 10 == 0 or (i + 1) == len(scenarios):
                sr_so_far = 100.0 * sum(r["success"] for r in rows) / len(rows)
                print(
                    f"[{label} | Tier {args.tier}] {i + 1}/{len(scenarios)} done | "
                    f"SR={sr_so_far:.1f}% | elapsed={time.perf_counter() - t_start:.1f}s"
                )
    finally:
        env.close()

    out_path = Path(args.out)
    write_rollout_csv(rows, out_path, append=args.append)

    summary = summarize_method_df(pd.DataFrame(rows))
    print(f"[evaluate] Saved {len(rows)} rows -> {out_path}")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
