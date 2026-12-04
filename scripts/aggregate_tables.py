#!/usr/bin/env python3
"""Aggregate canonical MIKASA-VLA eval CSVs into Markdown + IEEEtran LaTeX tables."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from mikasa_vla.viz.tables import generate_all_tables


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Generate IEEEtran LaTeX & Markdown tables from eval CSVs.")
    p.add_argument("--tier_a", type=str, default=None, help="Tier A canonical CSV path")
    p.add_argument("--tier_b", type=str, default=None, help="Tier B canonical CSV path")
    p.add_argument("--ablations", type=str, default=None, help="Ablations canonical CSV path")
    p.add_argument("--out_dir", type=str, default="outputs/tables", help="Output directory")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    out = generate_all_tables(
        tier_a_csv=Path(args.tier_a) if args.tier_a else None,
        tier_b_csv=Path(args.tier_b) if args.tier_b else None,
        ablations_csv=Path(args.ablations) if args.ablations else None,
        out_dir=Path(args.out_dir),
    )
    print("[aggregate_tables] Generated:")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
