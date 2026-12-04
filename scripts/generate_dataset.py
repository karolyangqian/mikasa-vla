#!/usr/bin/env python3
"""Generate chunk-safe DART demonstrations for MIKASA-VLA SmolVLA fine-tuning.

Examples:
    # Fast 20-episode smoke dataset
    MUJOCO_GL=egl .venv/bin/python scripts/generate_dataset.py \
        --num_episodes 20 --workers 4 --out_dir data/mikasa_smoke --overwrite

    # Full 360-episode production dataset + compact tar archive for Google Drive / Colab
    MUJOCO_GL=egl .venv/bin/python scripts/generate_dataset.py \
        --num_episodes 360 --workers 8 --out_dir data/mikasa_raw_v2 \
        --pack_tar data/mikasa_raw_v2.tar --overwrite
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from mikasa_vla.data.dart_collector import DARTCollectorConfig, generate_raw_dataset


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Collect chunk-safe DART demos for MIKASA-VLA.")
    p.add_argument("--num_episodes", type=int, default=360, help="Target filtered episodes (default: 360)")
    p.add_argument("--retarget_fraction", type=float, default=0.15, help="Fraction of chunk-safe re-target episodes")
    p.add_argument("--val_fraction", type=float, default=0.05, help="Validation split fraction (default: 0.05 -> 95/5)")
    p.add_argument("--seed_start", type=int, default=0, help="Starting training seed (must be disjoint from 1000..1009, 2000..2009)")
    p.add_argument("--max_attempts", type=int, default=550, help="Max candidate seeds to attempt")
    p.add_argument("--workers", type=int, default=8, help="Number of spawn worker processes (1 EGL renderer/worker)")
    p.add_argument("--no_dart", action="store_true", help="Disable DART perturbations (clean expert demos only)")
    p.add_argument("--out_dir", type=str, default="data/mikasa_raw_v2", help="Output dataset directory")
    p.add_argument("--pack_tar", type=str, default=None, help="Optional output .tar archive path for Colab Drive upload")
    p.add_argument("--overwrite", action="store_true", help="Overwrite existing output directory")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    os.environ.setdefault("MUJOCO_GL", "egl")

    cfg = DARTCollectorConfig(
        target_episodes=args.num_episodes,
        retarget_fraction=args.retarget_fraction,
        val_fraction=args.val_fraction,
        seed_start=args.seed_start,
        max_attempts=max(args.max_attempts, args.num_episodes + 80),
        enable_dart=not args.no_dart,
        num_workers=args.workers,
    )

    print(
        f"[generate_dataset] Collecting {cfg.target_episodes} filtered episodes "
        f"(retarget={cfg.retarget_fraction:.0%}, dart={cfg.enable_dart}, workers={cfg.num_workers}) -> {args.out_dir}"
    )
    manifest = generate_raw_dataset(
        out_dir=Path(args.out_dir),
        cfg=cfg,
        pack_tar_path=args.pack_tar,
        overwrite=args.overwrite,
    )
    print(json.dumps(manifest["summary"], indent=2))
    if "tar_path" in manifest:
        print(f"[generate_dataset] Packed archive: {manifest['tar_path']} ({manifest['tar_size_mb']} MB)")


if __name__ == "__main__":
    main()
