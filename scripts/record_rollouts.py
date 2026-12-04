#!/usr/bin/env python3
"""Record synchronized side-by-side MuJoCo rollout MP4 videos for EL4033 YouTube demo."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from mikasa_vla.envs.coop_env import CoopEnvConfig, CoopTransportEnv, ScenarioSpec
from mikasa_vla.guidance.phi_coop import PhiCoopConfig
from mikasa_vla.policies.opencv_policy import OpenCVPolicy
from mikasa_vla.policies.privileged_expert import PrivilegedExpertPolicy
from mikasa_vla.policies.smolvla_policy import SmolVLAPolicyWrapper, SmolVLAWrapperConfig
from mikasa_vla.viz.video import record_side_by_side_video


def _build_policy(method: str, args: argparse.Namespace, cam_mats: dict):
    if method == "c_priv":
        return "C-Priv (Oracle)", PrivilegedExpertPolicy()
    if method == "c_cv":
        return "C-CV (OpenCV)", OpenCVPolicy(cam_mats)
    if method == "pd_only":
        pol = PrivilegedExpertPolicy()
        pol.uses_integral_compensator = False
        return "PD-Only (No Int)", pol
    if method in ("v_naive", "v_naive_int", "v_guided"):
        phi_cfg = PhiCoopConfig(
            lambda_z=args.lambda_z,
            lambda_sep=args.lambda_sep,
            lambda_lev=args.lambda_lev,
            eta=args.eta,
        )
        pol = SmolVLAPolicyWrapper(
            SmolVLAWrapperConfig(
                checkpoint_path=args.checkpoint,
                stats_path=args.stats,
                device=args.device,
                variant=method,
                n_exec=args.n_exec,
                phi_cfg=phi_cfg,
            )
        )
        label = {"v_naive": "V-Naive", "v_naive_int": "V-Naive+Int", "v_guided": "V-Guided (Phi)"}[method]
        return label, pol
    raise ValueError(f"Unknown method: {method!r}")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Record side-by-side MuJoCo comparison videos.")
    p.add_argument("--methods", type=str, nargs="+", default=["c_cv", "v_naive", "v_guided"])
    p.add_argument("--mass_kg", type=float, default=0.6)
    p.add_argument("--pad", type=str, default="blue", choices=["blue", "red"])
    p.add_argument("--seed", type=int, default=1000)
    p.add_argument("--offset_lat_m", type=float, default=0.10)
    p.add_argument("--offset_yaw_deg", type=float, default=-8.0)
    p.add_argument("--pad_switch", action="store_true")
    p.add_argument("--cam_noise_sigma", type=float, default=0.0)
    p.add_argument("--checkpoint", type=str, default="")
    p.add_argument("--stats", type=str, default="")
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--n_exec", type=int, default=10)
    p.add_argument("--lambda_z", type=float, default=6.0)
    p.add_argument("--lambda_sep", type=float, default=2.0)
    p.add_argument("--lambda_lev", type=float, default=2.0)
    p.add_argument("--eta", type=float, default=0.10)
    p.add_argument("--out", type=str, default="outputs/videos/comparison.mp4")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    os.environ.setdefault("MUJOCO_GL", "egl")

    tmp_env = CoopTransportEnv(CoopEnvConfig(render_images=False))
    try:
        tmp_env.reset()
        cam_mats = tmp_env.get_camera_matrices("cam_top_oblique")
    finally:
        tmp_env.close()

    scenario = ScenarioSpec(
        mass_kg=args.mass_kg,
        target_pad=args.pad,
        seed=args.seed,
        offset_lat_m=args.offset_lat_m,
        offset_yaw_deg=args.offset_yaw_deg,
        pad_switch=args.pad_switch,
        pad_switch_post_latch_s=2.5,
        cam_noise_sigma=args.cam_noise_sigma,
    )
    policies = [_build_policy(m, args, cam_mats) for m in args.methods]
    res = record_side_by_side_video(policies, scenario, Path(args.out))
    print(json.dumps(res, indent=2, default=str))


if __name__ == "__main__":
    main()
