#!/usr/bin/env python3
"""CLI wrapper verifying MIKASA-VLA raw and/or LeRobot v3 datasets."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from mikasa_vla.data.verify import verify_lerobot_dataset, verify_raw_dataset


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Verify MIKASA-VLA raw and/or LeRobot v3 dataset.")
    p.add_argument("--raw_dir", type=str, default=None, help="Raw dataset directory containing manifest.json")
    p.add_argument("--lerobot_dir", type=str, default=None, help="Optional converted LeRobot v3 directory")
    p.add_argument("--repo_id", type=str, default="mikasa/coop_transport_v2")
    p.add_argument("--check_videos", type=int, default=10, help="Number of episodes to decode-check MP4s")
    p.add_argument("--replay_count", type=int, default=3, help="Number of episodes to open-loop replay in MuJoCo")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    os.environ.setdefault("MUJOCO_GL", "egl")
    if args.raw_dir is None and args.lerobot_dir is None:
        raise SystemExit("Provide at least one of --raw_dir or --lerobot_dir.")

    if args.raw_dir is not None:
        report = verify_raw_dataset(
            Path(args.raw_dir),
            check_videos_count=args.check_videos,
            replay_count=args.replay_count,
        )
        print("[verify_dataset] RAW DATASET OK:")
        print(json.dumps(report, indent=2))

    if args.lerobot_dir is not None:
        lr_report = verify_lerobot_dataset(Path(args.lerobot_dir), repo_id=args.repo_id)
        print("[verify_dataset] LEROBOT V3 DATASET OK:")
        print(json.dumps(lr_report, indent=2))


if __name__ == "__main__":
    main()
