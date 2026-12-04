#!/usr/bin/env python3
"""CLI wrapper converting raw MIKASA-VLA episodes into official LeRobot v3 format."""

from __future__ import annotations

import argparse
from pathlib import Path

from mikasa_vla.data.lerobot_export import convert_raw_to_lerobot


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Convert raw MIKASA-VLA episodes to LeRobot v3 format.")
    p.add_argument("--raw_dir", type=str, required=True, help="Input raw dataset directory containing manifest.json")
    p.add_argument("--out_root", type=str, required=True, help="Output LeRobot dataset root directory")
    p.add_argument("--repo_id", type=str, default="mikasa/coop_transport_v2", help="LeRobot repo_id metadata")
    p.add_argument("--split", type=str, default="train", choices=["train", "val", "all"])
    p.add_argument("--no_videos", action="store_true", help="Store raw images instead of MP4 videos")
    p.add_argument("--threads", type=int, default=4, help="Image writer threads")
    p.add_argument("--overwrite", action="store_true", help="Overwrite existing output root")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    convert_raw_to_lerobot(
        raw_dir=Path(args.raw_dir),
        out_root=Path(args.out_root),
        repo_id=args.repo_id,
        split=args.split,
        use_videos=not args.no_videos,
        image_writer_threads=args.threads,
        overwrite=args.overwrite,
    )


if __name__ == "__main__":
    main()
