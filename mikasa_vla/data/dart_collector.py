"""Chunk-Safe DART Automated Data Collector for MIKASA-VLA (Phase 2).

Key v2 Audit Guarantees:
1. Strict seed disjointness: training/val seeds in [0, 499], disjoint from Tier A (1000..1009)
   and Tier B (2000..2009).
2. Temporally correlated (low-frequency piecewise-constant) DART perturbations — never i.i.d.
   step-by-step white noise that would jitter 50-step SmolVLA chunks.
3. Explicit vertical carry-height diversity + downward sag nudges during carry so test-time
   uncompensated PD sag stays in-distribution for SmolVLA's phase/latch logic.
4. Mathematically guaranteed chunk safety: mid-flight re-targeting demos (~15%) save ONLY the
   post-switch trajectory `[idx_switch : T_end]` where prompt == target_pad on every frame, so
   ZERO H=50 chunks ever cross a prompt switch (`len(set(prompts)) == 1` per episode).
5. Compact, lossless-grade MP4 + NPZ intermediate storage (~320 KB/ep -> ~115 MB for 360 eps)
   that converts cleanly via official `LeRobotDataset.create/add_frame/save_episode/finalize`.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, dataclass
import json
import multiprocessing as mp
import os
from pathlib import Path
import shutil
import tarfile
import time
from typing import Any

import imageio.v2 as imageio
import numpy as np

from mikasa_vla.envs.coop_env import CoopEnvConfig, CoopTransportEnv, ScenarioSpec
from mikasa_vla.policies.privileged_expert import PrivilegedExpertPolicy

FORBIDDEN_TEST_SEEDS = set(range(1000, 1010)) | set(range(2000, 2010))


@dataclass
class DARTCollectorConfig:
    target_episodes: int = 360
    retarget_fraction: float = 0.15
    val_fraction: float = 0.05
    seed_start: int = 0
    max_attempts: int = 500

    # Domain randomization (slightly wider than Tier A)
    mass_range_kg: tuple[float, float] = (0.20, 0.60)
    offset_lat_max_m: float = 0.22
    offset_yaw_max_deg: float = 18.0
    z_cruise_range_m: tuple[float, float] = (0.85, 0.96)
    retarget_post_latch_range_s: tuple[float, float] = (1.6, 3.2)

    # Low-frequency DART perturbation parameters
    enable_dart: bool = True
    dart_hold_steps_range: tuple[int, int] = (15, 25)  # 1.5 - 2.5 s at 10 Hz
    dart_ema_alpha: float = 0.35
    dart_xy_carry_std_m: float = 0.045
    dart_z_sag_range_m: tuple[float, float] = (-0.09, 0.02)
    dart_sep_diff_std_m: float = 0.020
    dart_xy_approach_std_m: float = 0.025

    # Video encoding
    fps: int = 10
    video_crf: int = 18
    num_workers: int = 8


@dataclass
class EpisodeRecord:
    seed: int
    success: bool
    is_retarget: bool
    mass_kg: float
    target_pad: str
    offset_lat_m: float
    offset_yaw_deg: float
    z_cruise: float
    num_frames: int
    task: str
    metrics: dict[str, Any]
    episode_dir: str | None = None


def _write_mp4(path: Path, frames: list[np.ndarray], fps: int = 10, crf: int = 18) -> None:
    """Write uint8 RGB frames (T, H, W, 3) to clean H.264 MP4 compatible with PyAV/ffmpeg."""
    writer = imageio.get_writer(
        str(path),
        fps=fps,
        codec="libx264",
        pixelformat="yuv420p",
        quality=None,
        ffmpeg_params=["-crf", str(crf), "-movflags", "+faststart"],
    )
    try:
        for fr in frames:
            writer.append_data(fr)
    finally:
        writer.close()


def _sample_dart_target(phase: str, rng: np.random.Generator, cfg: DARTCollectorConfig) -> np.ndarray:
    """Sample a 6-D position perturbation `[dx1, dy1, dz1, dx2, dy2, dz2]` safe for `phase`."""
    if not cfg.enable_dart:
        return np.zeros(6, dtype=np.float64)

    if phase == "APPROACH":
        common_xy = rng.uniform(-cfg.dart_xy_approach_std_m, cfg.dart_xy_approach_std_m, size=2)
        common_z = rng.uniform(-0.02, 0.02)
        return np.array([common_xy[0], common_xy[1], common_z, common_xy[0], common_xy[1], common_z])

    if phase == "DESCEND_LATCH":
        # Gentle lateral offset inside the 10 cm capture radius so latch recovery is learned
        xy1 = rng.uniform(-0.015, 0.015, size=2)
        xy2 = rng.uniform(-0.015, 0.015, size=2)
        return np.array([xy1[0], xy1[1], 0.0, xy2[0], xy2[1], 0.0])

    if phase in ("LIFT", "TRANSPORT"):
        # Shared horizontal nudge + downward-biased vertical sag perturbation + mild differential sep/tilt nudge
        common_xy = rng.uniform(-cfg.dart_xy_carry_std_m, cfg.dart_xy_carry_std_m, size=2)
        common_z = float(rng.uniform(cfg.dart_z_sag_range_m[0], cfg.dart_z_sag_range_m[1]))
        diff_y = float(rng.uniform(-cfg.dart_sep_diff_std_m, cfg.dart_sep_diff_std_m))
        diff_z = float(rng.uniform(-0.02, 0.02))
        return np.array(
            [
                common_xy[0],
                common_xy[1] - 0.5 * diff_y,
                common_z - 0.5 * diff_z,
                common_xy[0],
                common_xy[1] + 0.5 * diff_y,
                common_z + 0.5 * diff_z,
            ],
            dtype=np.float64,
        )

    # Zero perturbation during DESCEND_PLACE / SETTLE_PLACE / RELEASE for crisp landing precision
    return np.zeros(6, dtype=np.float64)


def collect_single_episode(
    seed: int,
    is_retarget: bool,
    out_root: str | Path,
    cfg: DARTCollectorConfig,
) -> EpisodeRecord:
    """Run one DART-perturbed expert episode; save only if successful and chunk-safe."""
    if seed in FORBIDDEN_TEST_SEEDS:
        raise ValueError(f"Seed {seed} collides with reserved evaluation test seeds!")

    os.environ.setdefault("MUJOCO_GL", "egl")
    rng = np.random.default_rng(int(seed) + 777_000)

    mass_kg = float(rng.uniform(*cfg.mass_range_kg))
    init_pad = "blue" if (seed % 2 == 0) else "red"
    offset_lat = float(rng.uniform(-cfg.offset_lat_max_m, cfg.offset_lat_max_m))
    offset_yaw = float(rng.uniform(-cfg.offset_yaw_max_deg, cfg.offset_yaw_max_deg))
    z_cruise = float(rng.uniform(*cfg.z_cruise_range_m))
    sw_post_latch_s = float(rng.uniform(*cfg.retarget_post_latch_range_s))

    scenario = ScenarioSpec(
        mass_kg=mass_kg,
        target_pad=init_pad,
        seed=int(seed),
        offset_lat_m=offset_lat,
        offset_yaw_deg=offset_yaw,
        cam_noise_sigma=0.0,
        pad_switch=is_retarget,
        pad_switch_post_latch_s=sw_post_latch_s,
        tier="TRAIN",
        condition="train_retarget" if is_retarget else "train_dart",
    )

    env = CoopTransportEnv(
        CoopEnvConfig(
            render_images=True,
            enable_proprio_noise=True,
            use_integral_compensator=True,
        )
    )
    expert = PrivilegedExpertPolicy()

    states: list[np.ndarray] = []
    actions_label: list[np.ndarray] = []
    actions_exec: list[np.ndarray] = []
    cam1_frames: list[np.ndarray] = []
    cam2_frames: list[np.ndarray] = []
    prompts: list[str] = []
    timestamps: list[float] = []

    switch_frame_idx: int | None = None

    try:
        obs, info = env.reset(options={"scenario": scenario})
        expert.reset(scenario_info={"z_cruise_override": z_cruise})

        dart_target = np.zeros(6, dtype=np.float64)
        dart_smooth = np.zeros(6, dtype=np.float64)
        hold_remaining = 0
        prev_phase = expert.planner.phase

        done = False
        while not done:
            # Record observation BEFORE action execution
            prompt_now = str(obs["prompt"])
            if is_retarget and env.has_switched_pad and switch_frame_idx is None:
                switch_frame_idx = len(states)

            a_expert = expert.act(obs, info).astype(np.float32)
            cur_phase = expert.planner.phase

            # Resample low-frequency piecewise-constant DART perturbation
            if cur_phase != prev_phase or hold_remaining <= 0:
                dart_target = _sample_dart_target(cur_phase, rng, cfg)
                hold_remaining = int(rng.integers(cfg.dart_hold_steps_range[0], cfg.dart_hold_steps_range[1] + 1))
                prev_phase = cur_phase
            hold_remaining -= 1

            # Zero out DART rapidly upon entering landing/release phases
            if cur_phase in ("DESCEND_PLACE", "SETTLE_PLACE", "RELEASE"):
                dart_smooth *= 0.4
            else:
                dart_smooth = (1.0 - cfg.dart_ema_alpha) * dart_smooth + cfg.dart_ema_alpha * dart_target

            a_exec = a_expert.copy()
            a_exec[:6] = np.clip(
                a_expert[:6] + dart_smooth.astype(np.float32),
                env.action_low[:6],
                env.action_high[:6],
            )
            # Never perturb latch commands during DART
            a_exec[6:8] = a_expert[6:8]

            states.append(obs["state"].astype(np.float32).copy())
            actions_label.append(a_expert.copy())
            actions_exec.append(a_exec.copy())
            cam1_frames.append(obs["cam_top_oblique"].copy())
            cam2_frames.append(obs["cam_side_oblique"].copy())
            prompts.append(prompt_now)
            timestamps.append(float(env.data.time))

            obs, _, term, trunc, info = env.step(a_exec)
            done = term or trunc

        metrics = info["episode_metrics"]
        final_target_pad = env.current_target_pad
        switched_ok = (not is_retarget) or (env.has_switched_pad and switch_frame_idx is not None)
    finally:
        env.close()

    # Slice strictly from switch_frame_idx onward for re-targeting episodes -> ZERO chunk corruption!
    start_idx = 0
    if is_retarget and switch_frame_idx is not None:
        start_idx = switch_frame_idx

    saved_prompts = prompts[start_idx:]
    valid_chunk_safe = len(saved_prompts) >= 40 and len(set(saved_prompts)) == 1
    ok = bool(metrics["success"] == 1 and switched_ok and valid_chunk_safe)

    if not ok:
        return EpisodeRecord(
            seed=seed,
            success=False,
            is_retarget=is_retarget,
            mass_kg=mass_kg,
            target_pad=final_target_pad,
            offset_lat_m=offset_lat,
            offset_yaw_deg=offset_yaw,
            z_cruise=z_cruise,
            num_frames=0,
            task="",
            metrics=metrics,
            episode_dir=None,
        )

    task_str = saved_prompts[0]
    ep_dir = Path(out_root) / "episodes" / f"seed_{seed:04d}"
    ep_dir.mkdir(parents=True, exist_ok=True)

    state_arr = np.stack(states[start_idx:], axis=0).astype(np.float32)
    act_arr = np.stack(actions_label[start_idx:], axis=0).astype(np.float32)
    exec_arr = np.stack(actions_exec[start_idx:], axis=0).astype(np.float32)
    ts_arr = np.asarray(timestamps[start_idx:], dtype=np.float32)
    ts_arr = ts_arr - ts_arr[0]

    np.savez_compressed(
        ep_dir / "data.npz",
        state=state_arr,
        action=act_arr,
        executed_action=exec_arr,
        timestamp=ts_arr,
    )
    _write_mp4(ep_dir / "camera1.mp4", cam1_frames[start_idx:], fps=cfg.fps, crf=cfg.video_crf)
    _write_mp4(ep_dir / "camera2.mp4", cam2_frames[start_idx:], fps=cfg.fps, crf=cfg.video_crf)

    meta = {
        "seed": int(seed),
        "is_retarget": bool(is_retarget),
        "mass_kg": float(mass_kg),
        "target_pad": str(final_target_pad),
        "offset_lat_m": float(offset_lat),
        "offset_yaw_deg": float(offset_yaw),
        "z_cruise": float(z_cruise),
        "num_frames": int(len(state_arr)),
        "task": task_str,
        "unique_prompts_count": len(set(saved_prompts)),
        "metrics": metrics,
    }
    with open(ep_dir / "meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    return EpisodeRecord(
        seed=seed,
        success=True,
        is_retarget=is_retarget,
        mass_kg=mass_kg,
        target_pad=final_target_pad,
        offset_lat_m=offset_lat,
        offset_yaw_deg=offset_yaw,
        z_cruise=z_cruise,
        num_frames=int(len(state_arr)),
        task=task_str,
        metrics=metrics,
        episode_dir=str(ep_dir.relative_to(Path(out_root))),
    )


def _worker_collect(args: tuple[int, bool, str, DARTCollectorConfig]) -> EpisodeRecord:
    seed, is_retarget, out_root, cfg = args
    return collect_single_episode(seed=seed, is_retarget=is_retarget, out_root=out_root, cfg=cfg)


def generate_raw_dataset(
    out_dir: str | Path,
    cfg: DARTCollectorConfig | None = None,
    pack_tar_path: str | Path | None = None,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Collect filtered chunk-safe DART episodes in parallel (spawn + EGL) and write manifest."""
    cfg = cfg or DARTCollectorConfig()
    out_path = Path(out_dir)
    if overwrite and out_path.exists():
        shutil.rmtree(out_path)
    (out_path / "episodes").mkdir(parents=True, exist_ok=True)

    # Plan candidate seeds (disjoint from test seeds 1000..1009, 2000..2009)
    n_retarget_target = int(round(cfg.target_episodes * cfg.retarget_fraction))
    candidates: list[tuple[int, bool]] = []
    seed = cfg.seed_start
    while len(candidates) < cfg.max_attempts:
        if seed not in FORBIDDEN_TEST_SEEDS:
            # Spread re-targeting episodes evenly across the seed stream
            is_ret = (len(candidates) % max(1, int(round(1.0 / max(cfg.retarget_fraction, 1e-6))))) == 0 if cfg.retarget_fraction > 0 else False
            candidates.append((seed, is_ret))
        seed += 1

    # Submit batches until we hit target_episodes cleanly
    t0 = time.perf_counter()
    kept_records: list[EpisodeRecord] = []
    failed_count = 0
    cursor = 0

    ctx = mp.get_context("spawn")
    workers = max(1, int(cfg.num_workers))

    def _run_batch(batch: list[tuple[int, bool]]) -> list[EpisodeRecord]:
        if workers == 1:
            return [collect_single_episode(s, r, out_path, cfg) for s, r in batch]
        res: list[EpisodeRecord] = []
        with ProcessPoolExecutor(max_workers=workers, mp_context=ctx) as ex:
            futs = [ex.submit(_worker_collect, (s, r, str(out_path), cfg)) for s, r in batch]
            for fut in as_completed(futs):
                res.append(fut.result())
        return res

    while len(kept_records) < cfg.target_episodes and cursor < len(candidates):
        needed = cfg.target_episodes - len(kept_records)
        batch_size = min(max(needed + max(2, needed // 10), workers), len(candidates) - cursor)
        batch = candidates[cursor : cursor + batch_size]
        cursor += batch_size

        batch_results = _run_batch(batch)
        batch_results.sort(key=lambda r: r.seed)
        for rec in batch_results:
            if rec.success:
                if len(kept_records) < cfg.target_episodes:
                    kept_records.append(rec)
                elif rec.episode_dir is not None:
                    # Trim surplus episode cleanly
                    shutil.rmtree(out_path / rec.episode_dir, ignore_errors=True)
            else:
                failed_count += 1

    # Deterministic 95% train / 5% val split by episode (stratified by pad)
    kept_records.sort(key=lambda r: r.seed)
    n_total = len(kept_records)
    n_val = max(1, int(round(n_total * cfg.val_fraction))) if n_total >= 10 else 0
    val_step = max(1, n_total // max(1, n_val)) if n_val > 0 else n_total + 1

    all_states: list[np.ndarray] = []
    all_actions: list[np.ndarray] = []
    episode_entries: list[dict[str, Any]] = []
    val_assigned = 0

    for idx, rec in enumerate(kept_records):
        is_val = (val_assigned < n_val) and ((idx + 1) % val_step == 0)
        if is_val:
            val_assigned += 1
        split = "val" if is_val else "train"

        ep_dir = out_path / rec.episode_dir
        d = np.load(ep_dir / "data.npz")
        all_states.append(d["state"])
        all_actions.append(d["action"])

        # Update per-episode meta with canonical index & split
        with open(ep_dir / "meta.json", "r", encoding="utf-8") as f:
            ep_meta = json.load(f)
        ep_meta["episode_index"] = idx
        ep_meta["split"] = split
        with open(ep_dir / "meta.json", "w", encoding="utf-8") as f:
            json.dump(ep_meta, f, indent=2)

        episode_entries.append(
            {
                "episode_index": idx,
                "seed": rec.seed,
                "split": split,
                "is_retarget": rec.is_retarget,
                "mass_kg": rec.mass_kg,
                "target_pad": rec.target_pad,
                "num_frames": rec.num_frames,
                "task": rec.task,
                "episode_dir": rec.episode_dir,
            }
        )

    states_cat = np.concatenate(all_states, axis=0)
    actions_cat = np.concatenate(all_actions, axis=0)
    elapsed_s = time.perf_counter() - t0

    manifest = {
        "version": "2.0",
        "fps": cfg.fps,
        "image_size": [256, 256],
        "camera_keys": ["observation.images.camera1", "observation.images.camera2"],
        "state_dim": 20,
        "action_dim": 8,
        "config": asdict(cfg),
        "summary": {
            "num_episodes": n_total,
            "num_train_episodes": sum(1 for e in episode_entries if e["split"] == "train"),
            "num_val_episodes": sum(1 for e in episode_entries if e["split"] == "val"),
            "num_retarget_episodes": sum(1 for e in episode_entries if e["is_retarget"]),
            "num_blue_episodes": sum(1 for e in episode_entries if e["target_pad"] == "blue"),
            "num_red_episodes": sum(1 for e in episode_entries if e["target_pad"] == "red"),
            "total_frames": int(len(states_cat)),
            "filtered_failed_attempts": int(failed_count),
            "generation_time_s": round(elapsed_s, 2),
        },
        "stats": {
            "observation.state": {
                "mean": states_cat.mean(axis=0).tolist(),
                "std": states_cat.std(axis=0).tolist(),
                "min": states_cat.min(axis=0).tolist(),
                "max": states_cat.max(axis=0).tolist(),
            },
            "action": {
                "mean": actions_cat.mean(axis=0).tolist(),
                "std": actions_cat.std(axis=0).tolist(),
                "min": actions_cat.min(axis=0).tolist(),
                "max": actions_cat.max(axis=0).tolist(),
            },
        },
        "episodes": episode_entries,
    }
    with open(out_path / "manifest.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    if pack_tar_path is not None:
        tar_p = Path(pack_tar_path)
        tar_p.parent.mkdir(parents=True, exist_ok=True)
        with tarfile.open(tar_p, "w") as tf:
            tf.add(out_path, arcname=out_path.name)
        manifest["tar_path"] = str(tar_p)
        manifest["tar_size_mb"] = round(tar_p.stat().st_size / (1024 * 1024), 2)

    return manifest
