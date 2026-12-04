"""Phase 2 automated tests for chunk-safe DART collection, LeRobot feature schema, and replay."""

from pathlib import Path
import numpy as np
import pytest

from mikasa_vla.data.dart_collector import (
    DARTCollectorConfig,
    collect_single_episode,
    generate_raw_dataset,
)
from mikasa_vla.data.lerobot_export import build_lerobot_features
from mikasa_vla.data.verify import verify_raw_dataset


def test_forbidden_test_seed_rejected(tmp_path: Path):
    cfg = DARTCollectorConfig(target_episodes=1, num_workers=1)
    with pytest.raises(ValueError, match="reserved evaluation test seeds"):
        collect_single_episode(seed=1000, is_retarget=False, out_root=tmp_path, cfg=cfg)
    with pytest.raises(ValueError, match="reserved evaluation test seeds"):
        collect_single_episode(seed=2005, is_retarget=True, out_root=tmp_path, cfg=cfg)


def test_lerobot_feature_schema_matches_smolvla_base():
    feats = build_lerobot_features(use_videos=True)
    assert set(feats.keys()) == {
        "observation.images.camera1",
        "observation.images.camera2",
        "observation.state",
        "action",
    }
    assert feats["observation.images.camera1"]["dtype"] == "video"
    assert feats["observation.images.camera1"]["shape"] == (256, 256, 3)
    assert feats["observation.state"]["shape"] == (20,)
    assert feats["action"]["shape"] == (8,)


def test_chunk_safe_dart_generation_and_open_loop_replay(tmp_path: Path):
    """End-to-end test: generate 6 episodes (incl. 1 retarget), pack tar, verify & replay."""
    raw_dir = tmp_path / "mini_raw"
    tar_path = tmp_path / "mini_raw.tar"
    cfg = DARTCollectorConfig(
        target_episodes=6,
        retarget_fraction=0.20,
        val_fraction=0.15,
        seed_start=0,
        max_attempts=15,
        enable_dart=True,
        num_workers=2,
    )
    manifest = generate_raw_dataset(out_dir=raw_dir, cfg=cfg, pack_tar_path=tar_path, overwrite=True)

    assert manifest["summary"]["num_episodes"] == 6
    assert manifest["summary"]["num_retarget_episodes"] >= 1
    assert tar_path.exists() and tar_path.stat().st_size > 100_000

    # Full verifier: seed disjointness, zero cross-switch chunks, MP4 decode, open-loop replay
    report = verify_raw_dataset(raw_dir, check_videos_count=6, replay_count=2)
    assert report["chunk_safe"] is True
    assert report["seeds_disjoint"] is True
    assert report["replay_passed"] == "2/2"
    assert report["action_std_min"] > 1e-4
