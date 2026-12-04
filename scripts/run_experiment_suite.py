#!/usr/bin/env python3
"""CLI entrypoint for the crash-proof, resumable MIKASA-VLA Phase 4 evaluation suite."""

from __future__ import annotations

import argparse
import json
import os

from mikasa_vla.eval.suite import SuiteConfig, run_experiment_suite


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run MIKASA-VLA resumable evaluation & artifact suite.")
    p.add_argument("--out_dir", type=str, default="outputs/suite")
    p.add_argument("--drive_sync_dir", type=str, default=None, help="Optional Google Drive mirror directory")
    p.add_argument("--checkpoint", type=str, default="", help="SmolVLA pretrained_model path")
    p.add_argument("--stats", type=str, default="", help="Dataset stats.json path")
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--n_exec", type=int, default=10)
    p.add_argument("--lambda_z", type=float, default=6.0)
    p.add_argument("--lambda_sep", type=float, default=2.0)
    p.add_argument("--lambda_lev", type=float, default=2.0)
    p.add_argument("--eta", type=float, default=0.10)
    p.add_argument("--classical_only", action="store_true", help="Run only C-Priv & C-CV baselines (CPU)")
    p.add_argument("--vla_only", action="store_true", help="Run only VLA stages (reusing seeded Classical CSVs)")
    p.add_argument("--seed_classical_tier_a", type=str, default=None)
    p.add_argument("--seed_classical_tier_b", type=str, default=None)
    p.add_argument("--skip_sensitivity", action="store_true")
    p.add_argument("--skip_ablations", action="store_true")
    p.add_argument("--skip_artifacts", action="store_true")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    os.environ.setdefault("MUJOCO_GL", "egl")

    cfg = SuiteConfig(
        out_dir=args.out_dir,
        drive_sync_dir=args.drive_sync_dir,
        checkpoint_path=args.checkpoint,
        stats_path=args.stats,
        device=args.device,
        n_exec=args.n_exec,
        lambda_z=args.lambda_z,
        lambda_sep=args.lambda_sep,
        lambda_lev=args.lambda_lev,
        eta=args.eta,
        run_classical=not args.vla_only,
        run_vla=not args.classical_only,
        run_ablations=not args.skip_ablations,
        run_sensitivity=not args.skip_sensitivity,
        run_artifacts=not args.skip_artifacts,
        seed_classical_tier_a_csv=args.seed_classical_tier_a,
        seed_classical_tier_b_csv=args.seed_classical_tier_b,
    )
    report = run_experiment_suite(cfg)
    print("[run_experiment_suite] COMPLETE:")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
