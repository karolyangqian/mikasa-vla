"""Dataset integrity verification (chunk safety, seed disjointness, stats & MuJoCo replay)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import imageio.v2 as imageio
import numpy as np

from mikasa_vla.data.dart_collector import FORBIDDEN_TEST_SEEDS
from mikasa_vla.envs.coop_env import PROMPTS, CoopEnvConfig, CoopTransportEnv, ScenarioSpec


def verify_raw_dataset(
    raw_dir: Path,
    check_videos_count: int = 10,
    replay_count: int = 3,
) -> dict[str, Any]:
    manifest_path = raw_dir / "manifest.json"
    assert manifest_path.exists(), f"Missing {manifest_path}"

    with open(manifest_path, "r", encoding="utf-8") as f:
        manifest = json.load(f)

    episodes = manifest["episodes"]
    assert len(episodes) > 0, "Dataset has 0 episodes!"

    seeds = [int(e["seed"]) for e in episodes]
    assert len(seeds) == len(set(seeds)), "Duplicate episode seeds found!"
    overlap = set(seeds) & FORBIDDEN_TEST_SEEDS
    assert not overlap, f"Dataset seeds collide with reserved test seeds: {overlap}"

    act_mean = np.asarray(manifest["stats"]["action"]["mean"], dtype=np.float64)
    act_std = np.asarray(manifest["stats"]["action"]["std"], dtype=np.float64)
    st_mean = np.asarray(manifest["stats"]["observation.state"]["mean"], dtype=np.float64)
    st_std = np.asarray(manifest["stats"]["observation.state"]["std"], dtype=np.float64)
    assert act_mean.shape == (8,) and act_std.shape == (8,)
    assert st_mean.shape == (20,) and st_std.shape == (20,)
    assert np.all(np.isfinite(act_mean)) and np.all(np.isfinite(act_std))
    assert np.all(np.isfinite(st_mean)) and np.all(np.isfinite(st_std))
    assert np.all(act_std > 1e-4), f"Near-zero action std would blow up MEAN_STD norm: {act_std}"

    valid_prompts = set(PROMPTS.values())
    total_frames = 0
    for idx, ep in enumerate(episodes):
        ep_dir = raw_dir / ep["episode_dir"]
        assert (ep_dir / "meta.json").exists(), f"Missing meta.json in {ep_dir}"
        assert (ep_dir / "data.npz").exists(), f"Missing data.npz in {ep_dir}"
        assert (ep_dir / "camera1.mp4").exists(), f"Missing camera1.mp4 in {ep_dir}"
        assert (ep_dir / "camera2.mp4").exists(), f"Missing camera2.mp4 in {ep_dir}"

        with open(ep_dir / "meta.json", "r", encoding="utf-8") as f:
            meta = json.load(f)
        assert meta["unique_prompts_count"] == 1, f"Chunk corruption risk in {ep_dir}: multiple prompts!"
        assert meta["task"] in valid_prompts, f"Unexpected task string: {meta['task']!r}"

        d = np.load(ep_dir / "data.npz")
        T = int(meta["num_frames"])
        assert d["state"].shape == (T, 20), f"Bad state shape in {ep_dir}: {d['state'].shape}"
        assert d["action"].shape == (T, 8), f"Bad action shape in {ep_dir}: {d['action'].shape}"
        assert np.all(np.isfinite(d["state"])) and np.all(np.isfinite(d["action"]))
        total_frames += T

        if idx < check_videos_count or idx == len(episodes) - 1:
            for cam in ("camera1.mp4", "camera2.mp4"):
                reader = imageio.get_reader(str(ep_dir / cam))
                try:
                    frames = [np.asarray(fr, dtype=np.uint8) for fr in reader]
                finally:
                    reader.close()
                assert len(frames) == T, f"{ep_dir}/{cam} frame count {len(frames)} != {T}"
                assert frames[0].shape == (256, 256, 3), f"Bad frame shape: {frames[0].shape}"

    assert total_frames == manifest["summary"]["total_frames"]

    non_retarget = [e for e in episodes if not e["is_retarget"]]
    replay_passed = 0
    replay_tested = 0
    if replay_count > 0 and non_retarget:
        env = CoopTransportEnv(
            CoopEnvConfig(render_images=False, enable_proprio_noise=False, use_integral_compensator=True)
        )
        try:
            step_stride = max(1, len(non_retarget) // replay_count)
            for ep in non_retarget[::step_stride][:replay_count]:
                ep_dir = raw_dir / ep["episode_dir"]
                with open(ep_dir / "meta.json", "r", encoding="utf-8") as f:
                    meta = json.load(f)
                actions = np.load(ep_dir / "data.npz")["action"]
                sc = ScenarioSpec(
                    mass_kg=float(meta["mass_kg"]),
                    target_pad=str(meta["target_pad"]),
                    seed=int(meta["seed"]),
                    offset_lat_m=float(meta["offset_lat_m"]),
                    offset_yaw_deg=float(meta["offset_yaw_deg"]),
                )
                env.reset(options={"scenario": sc})
                info = {}
                for t in range(len(actions)):
                    _, _, term, trunc, info = env.step(actions[t])
                    if term or trunc:
                        break
                for _ in range(6):
                    if "episode_metrics" in info:
                        break
                    _, _, term, trunc, info = env.step(actions[-1])
                    if term or trunc:
                        break
                replay_tested += 1
                if info.get("episode_metrics", {}).get("success") == 1:
                    replay_passed += 1
        finally:
            env.close()
        assert replay_passed == replay_tested, (
            f"Open-loop replay failed: {replay_passed}/{replay_tested} succeeded!"
        )

    return {
        "raw_dir": str(raw_dir),
        "num_episodes": len(episodes),
        "total_frames": total_frames,
        "train_episodes": manifest["summary"]["num_train_episodes"],
        "val_episodes": manifest["summary"]["num_val_episodes"],
        "retarget_episodes": manifest["summary"]["num_retarget_episodes"],
        "replay_passed": f"{replay_passed}/{replay_tested}",
        "action_std_min": float(np.min(act_std)),
        "action_std_max": float(np.max(act_std)),
        "chunk_safe": True,
        "seeds_disjoint": True,
    }


def verify_lerobot_dataset(lerobot_dir: Path, repo_id: str) -> dict[str, Any]:
    """Verify converted LeRobot v3 dataset directory & sample loading."""
    info_path = lerobot_dir / "meta" / "info.json"
    assert info_path.exists(), f"Missing {info_path}"
    with open(info_path, "r", encoding="utf-8") as f:
        info = json.load(f)

    features = info.get("features", {})
    for key in ("observation.images.camera1", "observation.images.camera2", "observation.state", "action"):
        assert key in features, f"Missing required SmolVLA key {key!r} in LeRobot info.json!"

    try:
        from lerobot.datasets.lerobot_dataset import LeRobotDataset
    except ImportError:
        from lerobot.common.datasets.lerobot_dataset import LeRobotDataset

    import inspect

    init_sig = inspect.signature(LeRobotDataset.__init__)
    ds_kwargs: dict[str, Any] = {"repo_id": repo_id, "root": lerobot_dir}
    if "video_backend" in init_sig.parameters:
        ds_kwargs["video_backend"] = "pyav"
    ds = LeRobotDataset(**ds_kwargs)
    sample = ds[0]
    assert sample["observation.state"].shape[-1] == 20
    assert sample["action"].shape[-1] == 8
    return {
        "lerobot_dir": str(lerobot_dir),
        "num_episodes": int(ds.num_episodes),
        "num_frames": int(len(ds)),
        "fps": int(ds.fps),
        "sample_keys": sorted(list(sample.keys())),
    }
