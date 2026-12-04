"""Synchronized Side-by-Side MuJoCo Rollout Video Recorder for EL4033 YouTube Demo."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import imageio.v2 as imageio
import numpy as np

from mikasa_vla.envs.coop_env import CoopEnvConfig, CoopTransportEnv, ScenarioSpec
from mikasa_vla.policies.base import BasePolicy


def _draw_panel(
    top_rgb: np.ndarray,
    side_rgb: np.ndarray,
    title: str,
    sim_t: float,
    sag_cm: float,
    sep_cm: float,
    tilt_deg: float,
    dual_latched: bool,
    outcome_banner: str | None = None,
) -> np.ndarray:
    """Compose one method's vertical panel (header + cam_top_oblique + cam_side_oblique + footer)."""
    w = top_rgb.shape[1]
    header_h = 34
    footer_h = 26

    header = np.full((header_h, w, 3), (22, 27, 34), dtype=np.uint8)
    cv2.putText(
        header, title, (8, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (245, 247, 250), 1, cv2.LINE_AA
    )
    phase_txt = "CARRY" if dual_latched else "FREE"
    phase_col = (80, 210, 150) if dual_latched else (160, 175, 195)
    cv2.putText(
        header, f"t={sim_t:4.1f}s | {phase_txt}", (8, 29),
        cv2.FONT_HERSHEY_SIMPLEX, 0.36, phase_col, 1, cv2.LINE_AA,
    )

    footer = np.full((footer_h, w, 3), (22, 27, 34), dtype=np.uint8)
    stat_txt = f"Sag:{sag_cm:4.1f}cm Sep:{sep_cm:3.1f}cm Tilt:{tilt_deg:3.1f}d"
    cv2.putText(
        footer, stat_txt, (6, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.33, (220, 226, 234), 1, cv2.LINE_AA
    )

    panel = np.concatenate([header, top_rgb, side_rgb, footer], axis=0)

    if outcome_banner is not None:
        is_ok = outcome_banner.startswith("PASS")
        bg = (22, 130, 75) if is_ok else (185, 42, 42)
        y0 = header_h + 6
        cv2.rectangle(panel, (12, y0), (w - 12, y0 + 24), bg, thickness=-1)
        cv2.putText(
            panel, outcome_banner, (18, y0 + 17),
            cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1, cv2.LINE_AA,
        )

    return panel


def _rollout_frames(policy: BasePolicy, title: str, scenario: ScenarioSpec) -> tuple[list[np.ndarray], dict[str, Any]]:
    env = CoopTransportEnv(
        CoopEnvConfig(
            render_images=True,
            enable_proprio_noise=True,
            use_integral_compensator=bool(policy.uses_integral_compensator),
        )
    )
    frames: list[np.ndarray] = []
    try:
        obs, info = env.reset(options={"scenario": scenario})
        policy.reset(scenario_info={"scenario": scenario})
        done = False
        while not done:
            pass_info = info if policy.uses_privileged_info else None
            act = policy.act(obs, pass_info)
            obs, _, term, trunc, info = env.step(act)
            done = term or trunc

            banner = None
            if done:
                m = info["episode_metrics"]
                banner = "PASS" if m["success"] == 1 else f"FAIL: {m['failure_mode']}"

            panel = _draw_panel(
                top_rgb=obs["cam_top_oblique"],
                side_rgb=obs["cam_side_oblique"],
                title=title,
                sim_t=float(env.data.time),
                sag_cm=float(info["sag_cm"]),
                sep_cm=float(info["sep_err_cm"]),
                tilt_deg=float(info["tilt_deg"]),
                dual_latched=bool(env.latched[0] and env.latched[1]),
                outcome_banner=banner,
            )
            frames.append(panel)

        # Hold final frame 1.0 s (10 frames at 10 fps) so viewers can read the outcome clearly
        for _ in range(10):
            frames.append(frames[-1].copy())
        return frames, info["episode_metrics"]
    finally:
        env.close()


def record_side_by_side_video(
    policies: list[tuple[str, BasePolicy]],
    scenario: ScenarioSpec,
    out_mp4: Path,
    fps: int = 10,
) -> dict[str, Any]:
    """Record synchronized side-by-side MP4 comparing multiple policies on one identical scenario."""
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    all_tracks: list[list[np.ndarray]] = []
    outcomes: dict[str, Any] = {}

    for title, pol in policies:
        frames, metrics = _rollout_frames(pol, title, scenario)
        all_tracks.append(frames)
        outcomes[title] = metrics

    max_len = max(len(t) for t in all_tracks)
    h = all_tracks[0][0].shape[0]
    sep_col = np.full((h, 4, 3), (45, 52, 64), dtype=np.uint8)
    total_w = sum(t[0].shape[1] for t in all_tracks) + 4 * (len(all_tracks) - 1)

    # Full-width scenario context banner
    top_bar = np.full((24, total_w, 3), (15, 20, 28), dtype=np.uint8)
    sw_txt = " | PAD-SWITCH" if scenario.pad_switch else ""
    ns_txt = f" | noise={scenario.cam_noise_sigma:.2f}" if scenario.cam_noise_sigma > 0 else ""
    bar_txt = (
        f"MIKASA-VLA  |  {scenario.condition}  |  m={scenario.mass_kg:.1f}kg  |  "
        f"pad={scenario.target_pad.upper()}  |  seed={scenario.seed}{sw_txt}{ns_txt}"
    )
    cv2.putText(
        top_bar, bar_txt, (10, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (235, 240, 248), 1, cv2.LINE_AA
    )

    writer = imageio.get_writer(
        str(out_mp4),
        fps=fps,
        codec="libx264",
        pixelformat="yuv420p",
        quality=None,
        ffmpeg_params=["-crf", "19", "-movflags", "+faststart"],
    )
    try:
        for i in range(max_len):
            cols = []
            for idx, track in enumerate(all_tracks):
                fr = track[min(i, len(track) - 1)]
                if idx > 0:
                    cols.append(sep_col)
                cols.append(fr)
            body = np.concatenate(cols, axis=1)
            composite = np.concatenate([top_bar, body], axis=0)
            # Pad cleanly to multiple of 16 for zero libx264 macroblock resize warnings
            ch, cw = composite.shape[:2]
            pad_h = (16 - (ch % 16)) % 16
            pad_w = (16 - (cw % 16)) % 16
            if pad_h or pad_w:
                composite = np.pad(
                    composite,
                    ((0, pad_h), (0, pad_w), (0, 0)),
                    mode="constant",
                    constant_values=22,
                )
            writer.append_data(composite)
    finally:
        writer.close()

    return {"out_mp4": str(out_mp4), "num_frames": max_len, "outcomes": outcomes}
