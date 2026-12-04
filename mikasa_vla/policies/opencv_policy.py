"""Classical OpenCV Vision Baseline (`C-CV` — Owned by Dimas).

Estimates beam latch endpoints (green = End 1, magenta = End 2) and target pad
centers (blue, red) purely from `obs["cam_top_oblique"]` (same camera stream &
Tier B Gaussian noise as SmolVLA) via HSV color segmentation + analytical oblique
ray-plane homography, feeding the exact same `VirtualStructureMinJerkPlanner` as
`C-Priv` so perception error is cleanly isolated from control error.
"""

from __future__ import annotations

from typing import Any
import cv2
import numpy as np

from mikasa_vla.policies.base import BasePolicy
from mikasa_vla.policies.privileged_expert import (
    PlannerConfig,
    VirtualStructureMinJerkPlanner,
    parse_target_pad,
)


def pixel_to_world_plane(
    u: float,
    v: float,
    z_plane: float,
    K: np.ndarray,
    cam_pos: np.ndarray,
    R_c2w_cv: np.ndarray,
) -> np.ndarray:
    """Intersect camera pixel ray (u, v) with horizontal plane z = z_plane."""
    ray_cam = np.linalg.solve(K, np.array([u, v, 1.0], dtype=np.float64))
    ray_world = R_c2w_cv @ ray_cam
    if abs(ray_world[2]) < 1e-6:
        raise ValueError("Camera ray is parallel to target plane.")
    s = (z_plane - float(cam_pos[2])) / float(ray_world[2])
    return cam_pos + s * ray_world


def detect_hsv_centroid(
    rgb_img: np.ndarray,
    hsv_ranges: list[tuple[tuple[int, int, int], tuple[int, int, int]]],
    min_pixels: int = 8,
) -> tuple[float, float] | None:
    """Detect weighted centroid (u, v) of pixels matching one or more HSV ranges."""
    # Mild median blur improves robustness under Tier B Gaussian camera noise
    filtered = cv2.medianBlur(rgb_img, 3)
    hsv = cv2.cvtColor(filtered, cv2.COLOR_RGB2HSV)

    mask = np.zeros(hsv.shape[:2], dtype=np.uint8)
    for lo, hi in hsv_ranges:
        mask = cv2.bitwise_or(mask, cv2.inRange(hsv, np.array(lo, dtype=np.uint8), np.array(hi, dtype=np.uint8)))

    kernel = np.ones((3, 3), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)

    ys, xs = np.nonzero(mask)
    if len(xs) < min_pixels:
        return None
    return float(np.mean(xs)), float(np.mean(ys))


# OpenCV HSV ranges (H in [0, 179], S,V in [0, 255]) matched to coop_transport.xml
HSV_COLOR_BANDS: dict[str, list[tuple[tuple[int, int, int], tuple[int, int, int]]]] = {
    "green": [((45, 110, 90), (80, 255, 255))],
    "magenta": [((138, 110, 90), (168, 255, 255))],
    "blue": [((105, 120, 80), (132, 255, 255))],
    "red": [((0, 130, 90), (8, 255, 255)), ((172, 130, 90), (179, 255, 255))],
}


class OpenCVPolicy(BasePolicy):
    """Official Classical Vision Baseline (`C-CV`) using oblique ray-plane projection."""

    name = "C-CV"
    uses_integral_compensator = True
    uses_privileged_info = False

    def __init__(
        self,
        cam_matrices: dict[str, np.ndarray],
        planner_cfg: PlannerConfig | None = None,
        z_marker_plane: float = 0.045,
        z_pad_plane: float = 0.008,
    ):
        self.K = np.asarray(cam_matrices["K"], dtype=np.float64)
        self.cam_pos = np.asarray(cam_matrices["cam_pos"], dtype=np.float64)
        self.R_c2w_cv = np.asarray(cam_matrices["R_c2w_cv"], dtype=np.float64)
        self.z_marker_plane = float(z_marker_plane)
        self.z_pad_plane = float(z_pad_plane)

        self.planner = VirtualStructureMinJerkPlanner(planner_cfg)
        self.est_eyelet1_xy: np.ndarray | None = None
        self.est_eyelet2_xy: np.ndarray | None = None
        self.est_pad_blue_xy: np.ndarray | None = None
        self.est_pad_red_xy: np.ndarray | None = None

    def reset(self, scenario_info: dict[str, Any] | None = None) -> None:
        self.planner.reset()
        self.est_eyelet1_xy = None
        self.est_eyelet2_xy = None
        self.est_pad_blue_xy = None
        self.est_pad_red_xy = None

    def estimate_scene_from_rgb(self, rgb: np.ndarray) -> dict[str, np.ndarray | None]:
        """Run HSV centroid detection + oblique ray-plane projection on cam_top_oblique."""
        out: dict[str, np.ndarray | None] = {}
        plane_map = {
            "green": self.z_marker_plane,
            "magenta": self.z_marker_plane,
            "blue": self.z_pad_plane,
            "red": self.z_pad_plane,
        }
        for color, z_p in plane_map.items():
            uv = detect_hsv_centroid(rgb, HSV_COLOR_BANDS[color])
            if uv is None:
                out[color] = None
            else:
                p_w = pixel_to_world_plane(uv[0], uv[1], z_p, self.K, self.cam_pos, self.R_c2w_cv)
                out[color] = p_w[:2]
        return out

    def act(self, obs: dict[str, Any], info: dict[str, Any] | None = None) -> np.ndarray:
        state = obs["state"]
        rgb = obs["cam_top_oblique"]
        latched1 = bool(state[18] > 0.5)
        latched2 = bool(state[19] > 0.5)

        # Estimate initial beam & pad coordinates before UAVs fly near the beam
        if self.est_eyelet1_xy is None:
            det = self.estimate_scene_from_rgb(rgb)
            # Fall back to workspace priors only if extreme camera noise wipes out a mask
            self.est_eyelet1_xy = det["green"] if det["green"] is not None else np.array([-0.80, -0.45])
            self.est_eyelet2_xy = det["magenta"] if det["magenta"] is not None else np.array([-0.80, 0.45])
            self.est_pad_blue_xy = det["blue"] if det["blue"] is not None else np.array([0.85, -0.55])
            self.est_pad_red_xy = det["red"] if det["red"] is not None else np.array([0.85, 0.55])

        uav1_pos = np.asarray(state[0:3], dtype=np.float64)
        uav2_pos = np.asarray(state[9:12], dtype=np.float64)
        target_pad = parse_target_pad(obs["prompt"])

        return self.planner.step(
            uav1_pos=uav1_pos,
            uav2_pos=uav2_pos,
            latched1=latched1,
            latched2=latched2,
            eyelet1_xy=self.est_eyelet1_xy,
            eyelet2_xy=self.est_eyelet2_xy,
            pad_blue_xy=self.est_pad_blue_xy,
            pad_red_xy=self.est_pad_red_xy,
            target_pad=target_pad,
        )
