"""Official Hugging Face LeRobot v3 export utilities for MIKASA-VLA."""

from __future__ import annotations

import inspect
import json
from pathlib import Path
import shutil

import imageio.v2 as imageio
import numpy as np

STATE_NAMES = [
    "uav1_x", "uav1_y", "uav1_z",
    "uav1_vx", "uav1_vy", "uav1_vz",
    "uav1_roll", "uav1_pitch", "uav1_yaw",
    "uav2_x", "uav2_y", "uav2_z",
    "uav2_vx", "uav2_vy", "uav2_vz",
    "uav2_roll", "uav2_pitch", "uav2_yaw",
    "latch1", "latch2",
]

ACTION_NAMES = [
    "uav1_x_des", "uav1_y_des", "uav1_z_des",
    "uav2_x_des", "uav2_y_des", "uav2_z_des",
    "latch1_cmd", "latch2_cmd",
]


def _read_mp4_frames(path: Path) -> list[np.ndarray]:
    reader = imageio.get_reader(str(path))
    try:
        frames = [np.asarray(fr, dtype=np.uint8) for fr in reader]
    finally:
        reader.close()
    return frames


def build_lerobot_features(use_videos: bool = True) -> dict:
    """Return LeRobot v3 feature schema matching `lerobot/smolvla_base` camera1/camera2."""
    vis_dtype = "video" if use_videos else "image"
    return {
        "observation.images.camera1": {
            "dtype": vis_dtype,
            "shape": (256, 256, 3),
            "names": ["height", "width", "channel"],
        },
        "observation.images.camera2": {
            "dtype": vis_dtype,
            "shape": (256, 256, 3),
            "names": ["height", "width", "channel"],
        },
        "observation.state": {
            "dtype": "float32",
            "shape": (20,),
            "names": STATE_NAMES,
        },
        "action": {
            "dtype": "float32",
            "shape": (8,),
            "names": ACTION_NAMES,
        },
    }


def convert_raw_to_lerobot(
    raw_dir: Path,
    out_root: Path,
    repo_id: str,
    split: str = "train",
    use_videos: bool = True,
    image_writer_threads: int = 4,
    overwrite: bool = False,
) -> Path:
    """Convert raw MIKASA-VLA episodes into official LeRobot v3 format via LeRobotDataset."""
    try:
        from lerobot.datasets.lerobot_dataset import LeRobotDataset
    except ImportError:
        try:
            from lerobot.common.datasets.lerobot_dataset import LeRobotDataset
        except ImportError as exc:
            raise RuntimeError(
                "LeRobot is not installed in this environment. Run `pip install 'lerobot[smolvla]'` "
                "(e.g., on Colab A100) before invoking convert_to_lerobot.py."
            ) from exc

    manifest_path = raw_dir / "manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"Missing manifest.json in {raw_dir}")

    with open(manifest_path, "r", encoding="utf-8") as f:
        manifest = json.load(f)

    episodes = manifest["episodes"]
    if split != "all":
        episodes = [e for e in episodes if e["split"] == split]
    if not episodes:
        raise ValueError(f"No episodes found for split={split!r} in {raw_dir}")

    if overwrite and out_root.exists():
        shutil.rmtree(out_root)

    features = build_lerobot_features(use_videos=use_videos)
    create_kwargs = dict(
        repo_id=repo_id,
        fps=int(manifest["fps"]),
        root=out_root,
        robot_type="mikasa_2uav",
        features=features,
        use_videos=use_videos,
        image_writer_threads=image_writer_threads,
    )
    sig = inspect.signature(LeRobotDataset.create)
    filtered_kwargs = {k: v for k, v in create_kwargs.items() if k in sig.parameters}
    dataset = LeRobotDataset.create(**filtered_kwargs)

    add_sig = inspect.signature(dataset.add_frame)
    task_in_add_kwargs = "task" in add_sig.parameters

    print(
        f"[convert_to_lerobot] Converting {len(episodes)} episodes (split={split}) "
        f"from {raw_dir} -> {out_root} (use_videos={use_videos})"
    )

    for i, ep in enumerate(episodes):
        ep_dir = raw_dir / ep["episode_dir"]
        data = np.load(ep_dir / "data.npz")
        states = data["state"].astype(np.float32)
        actions = data["action"].astype(np.float32)
        cam1_frames = _read_mp4_frames(ep_dir / "camera1.mp4")
        cam2_frames = _read_mp4_frames(ep_dir / "camera2.mp4")

        n_frames = len(states)
        assert len(cam1_frames) == n_frames and len(cam2_frames) == n_frames, (
            f"Frame mismatch in {ep_dir}: npz={n_frames}, cam1={len(cam1_frames)}, cam2={len(cam2_frames)}"
        )

        task_str = str(ep["task"])
        for t in range(n_frames):
            frame = {
                "observation.images.camera1": cam1_frames[t],
                "observation.images.camera2": cam2_frames[t],
                "observation.state": states[t],
                "action": actions[t],
            }
            if task_in_add_kwargs:
                dataset.add_frame(frame, task=task_str)
            else:
                frame["task"] = task_str
                dataset.add_frame(frame)

        dataset.save_episode()
        if (i + 1) % 25 == 0 or (i + 1) == len(episodes):
            print(f"  Converted {i + 1}/{len(episodes)} episodes...")

    if hasattr(dataset, "finalize"):
        dataset.finalize()

    print(f"[convert_to_lerobot] DONE -> {out_root}")
    return out_root
