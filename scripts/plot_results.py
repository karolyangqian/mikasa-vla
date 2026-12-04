#!/usr/bin/env python3
"""Generate publication-grade IEEEtran figures (F1 Scene, F2 Time-Series, F3 Heatmap)."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

from mikasa_vla.viz.plots import (
    plot_f1_scene_overview,
    plot_f2_rollout_timeseries,
    plot_f3_sensitivity_heatmap,
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Generate F1, F2, F3 figures (300 DPI PNG + vector PDF).")
    p.add_argument("--out_dir", type=str, default="outputs/figures", help="Output figures directory")
    p.add_argument("--skip_f1", action="store_true", help="Skip MuJoCo F1 scene overview render")
    p.add_argument("--trace_baseline", type=str, default=None, help="Baseline per-step trace CSV for F2")
    p.add_argument("--trace_guided", type=str, default=None, help="Guided per-step trace CSV for F2")
    p.add_argument("--label_baseline", type=str, default="V-Naive (PD-only)")
    p.add_argument("--label_guided", type=str, default=r"V-Guided ($\Phi_{\mathrm{coop}}$)")
    p.add_argument("--sensitivity_csv", type=str, default=None, help="Sensitivity sweep CSV for F3 heatmap")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    os.environ.setdefault("MUJOCO_GL", "egl")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if not args.skip_f1:
        p1 = plot_f1_scene_overview(out_dir / "F1_scene_overview")
        print("[plot_results] F1:", p1[0])

    if args.trace_baseline and args.trace_guided:
        tb, tg = Path(args.trace_baseline), Path(args.trace_guided)
        if tb.exists() and tg.exists():
            p2 = plot_f2_rollout_timeseries(
                tb, tg, out_dir / "F2_rollout_timeseries",
                label_baseline=args.label_baseline,
                label_guided=args.label_guided,
            )
            print("[plot_results] F2:", p2[0])

    if args.sensitivity_csv and Path(args.sensitivity_csv).exists():
        p3 = plot_f3_sensitivity_heatmap(Path(args.sensitivity_csv), out_dir / "F3_sensitivity_heatmap")
        print("[plot_results] F3:", p3[0])


if __name__ == "__main__":
    main()
