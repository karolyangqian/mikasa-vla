"""Lockstep MuJoCo Environment for MIKASA-VLA.

Rates:
- MuJoCo physics: 500 Hz (dt = 2 ms)
- Geometric SE(3) inner loop: 100 Hz (dt = 10 ms)
- Observations & policy decisions: 10 Hz (dt = 100 ms)

Action space (8-D): [x1, y1, z1, x2, y2, z2, l1, l2] (yaw locked to 0)
Proprioceptive state (20-D): [p1(3), v1(3), rpy1(3), p2(3), v2(3), rpy2(3), latch1, latch2]
Visual streams: 2x fixed oblique 256x256 RGB cameras (`cam_top_oblique`, `cam_side_oblique`)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import gymnasium as gym
from gymnasium import spaces
import mujoco
import numpy as np
import yaml

from mikasa_vla.controllers.se3_controller import GRAVITY, SE3ControllerConfig, SE3GeometricController

DEFAULT_XML_PATH = Path(__file__).resolve().parent.parent / "assets" / "coop_transport.xml"
DEFAULT_SCENARIOS_PATH = Path(__file__).resolve().parent.parent.parent / "configs" / "scenarios.yaml"

PROMPTS = {
    "blue": "Pick up the beam and place it on the blue pad",
    "red": "Pick up the beam and place it on the red pad",
}


def rotmat_to_rpy(R: np.ndarray) -> np.ndarray:
    """Convert 3x3 rotation matrix to [roll, pitch, yaw] (XYZ intrinsic / ZYX extrinsic)."""
    sy = float(np.sqrt(R[0, 0] * R[0, 0] + R[1, 0] * R[1, 0]))
    if sy > 1e-6:
        roll = float(np.arctan2(R[2, 1], R[2, 2]))
        pitch = float(np.arctan2(-R[2, 0], sy))
        yaw = float(np.arctan2(R[1, 0], R[0, 0]))
    else:
        roll = float(np.arctan2(-R[1, 2], R[1, 1]))
        pitch = float(np.arctan2(-R[2, 0], sy))
        yaw = 0.0
    return np.array([roll, pitch, yaw], dtype=np.float64)


@dataclass
class ScenarioSpec:
    mass_kg: float = 0.40
    target_pad: str = "blue"
    seed: int = 1000
    offset_lat_m: float = 0.0
    offset_yaw_deg: float = 0.0
    cam_noise_sigma: float = 0.0
    pad_switch: bool = False
    pad_switch_post_latch_s: float = 3.0
    tier: str = "A"
    condition: str = "A_m0.4_blue"


@dataclass
class CoopEnvConfig:
    xml_path: str = str(DEFAULT_XML_PATH)
    physics_hz: int = 500
    control_hz: int = 100
    policy_hz: int = 10
    max_episode_time_s: float = 25.0

    # Cable & latching
    cable_length_m: float = 0.45
    cable_stiffness: float = 700.0
    cable_damping: float = 18.0
    beam_length_m: float = 0.90
    latch_capture_radius_m: float = 0.10
    latch_engage_thresh: float = 0.70
    latch_release_thresh: float = 0.30
    latch_release_consecutive_steps: int = 2

    # Workspace & success thresholds
    pickup_center_xy: tuple[float, float] = (-0.80, 0.0)
    pad_blue_xy: tuple[float, float] = (0.85, -0.55)
    pad_red_xy: tuple[float, float] = (0.85, 0.55)
    hurdle_x_m: float = 0.0
    hurdle_height_m: float = 0.25
    placement_err_max_cm: float = 12.0
    final_tilt_max_deg: float = 10.0
    tension_min_frac: float = 0.20

    # Sensing & noise
    image_size: tuple[int, int] = (256, 256)
    render_images: bool = True
    proprio_noise_pos_m: float = 0.005
    proprio_noise_vel_mps: float = 0.010
    proprio_noise_rpy_rad: float = 0.005
    enable_proprio_noise: bool = True

    # Controller
    use_integral_compensator: bool = False
    se3_cfg: SE3ControllerConfig = field(default_factory=SE3ControllerConfig)


def load_scenario_matrix(
    yaml_path: str | Path = DEFAULT_SCENARIOS_PATH,
    tier: str = "A",
    ablation_subset: bool = False,
) -> list[ScenarioSpec]:
    """Deterministically materialize Tier A or Tier B ScenarioSpecs from configs/scenarios.yaml."""
    with open(yaml_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    scenarios: list[ScenarioSpec] = []
    if tier.upper() == "A":
        ta = cfg["tier_a"]
        seeds = cfg["tier_a_ablation_seeds"] if ablation_subset else ta["seeds"]
        for mass in ta["masses_kg"]:
            for pad in ta["pads"]:
                for seed in seeds:
                    rng = np.random.default_rng(int(seed))
                    lat = float(rng.uniform(-ta["offset_lat_max_m"], ta["offset_lat_max_m"]))
                    yaw = float(rng.uniform(-ta["offset_yaw_max_deg"], ta["offset_yaw_max_deg"]))
                    scenarios.append(
                        ScenarioSpec(
                            mass_kg=float(mass),
                            target_pad=str(pad),
                            seed=int(seed),
                            offset_lat_m=lat,
                            offset_yaw_deg=yaw,
                            cam_noise_sigma=float(ta.get("cam_noise_sigma", 0.0)),
                            pad_switch=bool(ta.get("pad_switch", False)),
                            tier="A",
                            condition=f"A_m{mass:.1f}_{pad}",
                        )
                    )
    elif tier.upper() == "B":
        tb = cfg["tier_b"]
        seeds = tb["seeds"]
        for cond_name, c in tb["conditions"].items():
            for idx, seed in enumerate(seeds):
                rng = np.random.default_rng(int(seed) + 10_000 * (1 + len(cond_name)))
                pad = ("blue" if idx % 2 == 0 else "red") if c["pad"] == "alternate" else str(c["pad"])
                lat = float(rng.uniform(-c["offset_lat_max_m"], c["offset_lat_max_m"]))
                yaw = float(rng.uniform(-c["offset_yaw_max_deg"], c["offset_yaw_max_deg"]))
                sw_lo, sw_hi = c.get("pad_switch_post_latch_range_s", [2.0, 4.0])
                sw_t = float(rng.uniform(sw_lo, sw_hi))
                scenarios.append(
                    ScenarioSpec(
                        mass_kg=float(c["mass_kg"]),
                        target_pad=pad,
                        seed=int(seed),
                        offset_lat_m=lat,
                        offset_yaw_deg=yaw,
                        cam_noise_sigma=float(c.get("cam_noise_sigma", 0.0)),
                        pad_switch=bool(c.get("pad_switch", False)),
                        pad_switch_post_latch_s=sw_t,
                        tier="B",
                        condition=f"B_{cond_name}",
                    )
                )
    else:
        raise ValueError(f"Unknown tier: {tier!r}. Expected 'A' or 'B'.")

    return scenarios


class CoopTransportEnv(gym.Env):
    """Lockstep 2-UAV cooperative cable-suspended beam transport environment."""

    metadata = {"render_modes": ["rgb_array"], "render_fps": 10}

    def __init__(self, cfg: CoopEnvConfig | None = None):
        super().__init__()
        self.cfg = cfg or CoopEnvConfig()

        self.model = mujoco.MjModel.from_xml_path(self.cfg.xml_path)
        self.data = mujoco.MjData(self.model)

        self.dt_sim = 1.0 / self.cfg.physics_hz
        self.dt_ctrl = 1.0 / self.cfg.control_hz
        self.dt_policy = 1.0 / self.cfg.policy_hz
        self.phys_per_ctrl = self.cfg.physics_hz // self.cfg.control_hz
        self.ctrl_per_policy = self.cfg.control_hz // self.cfg.policy_hz
        assert self.phys_per_ctrl * self.cfg.control_hz == self.cfg.physics_hz
        assert self.ctrl_per_policy * self.cfg.policy_hz == self.cfg.control_hz
        self.model.opt.timestep = self.dt_sim
        self.max_policy_steps = int(round(self.cfg.max_episode_time_s * self.cfg.policy_hz))

        # Lookup MuJoCo IDs
        self.uav1_body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "uav1")
        self.uav2_body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "uav2")
        self.beam_body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "beam")

        self.uav1_jnt_qpos = int(self.model.jnt_qposadr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "uav1_root")])
        self.uav2_jnt_qpos = int(self.model.jnt_qposadr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "uav2_root")])
        self.beam_jnt_qpos = int(self.model.jnt_qposadr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "beam_root")])

        self.uav1_jnt_qvel = int(self.model.jnt_dofadr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "uav1_root")])
        self.uav2_jnt_qvel = int(self.model.jnt_dofadr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "uav2_root")])
        self.beam_jnt_qvel = int(self.model.jnt_dofadr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "beam_root")])

        self.site_hook1 = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "uav1_hook_tip")
        self.site_hook2 = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "uav2_hook_tip")
        self.site_eyelet1 = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "beam_eyelet1")
        self.site_eyelet2 = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "beam_eyelet2")
        self.site_beam_center = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "beam_center")
        self.site_pad_blue = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "pad_blue_center")
        self.site_pad_red = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "pad_red_center")

        self.tendon_ids = [
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_TENDON, "cable1"),
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_TENDON, "cable2"),
        ]
        self.drop_vis_geoms = [
            [
                mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "uav1_drop_tether"),
                mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "uav1_hook_vis"),
            ],
            [
                mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "uav2_drop_tether"),
                mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "uav2_hook_vis"),
            ],
        ]

        # Contact geom sets for collision auditing
        self.geom_ground = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "ground")
        self.geom_hurdle = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "hurdle_bar")
        self.geom_beam = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "beam_rod")
        self.uav1_geoms = {
            i for i in range(self.model.ngeom) if self.model.geom_bodyid[i] == self.uav1_body_id
        }
        self.uav2_geoms = {
            i for i in range(self.model.ngeom) if self.model.geom_bodyid[i] == self.uav2_body_id
        }

        # Cache nominal beam mass & inertia for exact scaling on reset
        self.base_beam_mass = float(self.model.body_mass[self.beam_body_id])
        self.base_beam_inertia = self.model.body_inertia[self.beam_body_id].copy()

        # Build two independent SE(3) controllers synchronized with compiled model mass/inertia
        se3_cfg_1 = SE3ControllerConfig(**vars(self.cfg.se3_cfg))
        se3_cfg_2 = SE3ControllerConfig(**vars(self.cfg.se3_cfg))
        se3_cfg_1.use_integral_compensator = self.cfg.use_integral_compensator
        se3_cfg_2.use_integral_compensator = self.cfg.use_integral_compensator
        se3_cfg_1.mass_kg = float(self.model.body_mass[self.uav1_body_id])
        se3_cfg_2.mass_kg = float(self.model.body_mass[self.uav2_body_id])
        self.ctrl1 = SE3GeometricController(se3_cfg_1)
        self.ctrl2 = SE3GeometricController(se3_cfg_2)
        self.ctrl1.set_inertia(self.model.body_inertia[self.uav1_body_id])
        self.ctrl2.set_inertia(self.model.body_inertia[self.uav2_body_id])

        # Gymnasium spaces
        self.action_low = np.array([-1.6, -1.5, 0.30, -1.6, -1.5, 0.30, 0.0, 0.0], dtype=np.float32)
        self.action_high = np.array([1.6, 1.5, 1.60, 1.6, 1.5, 1.60, 1.0, 1.0], dtype=np.float32)
        self.action_space = spaces.Box(low=self.action_low, high=self.action_high, dtype=np.float32)

        h, w = self.cfg.image_size
        self.observation_space = spaces.Dict(
            {
                "state": spaces.Box(low=-np.inf, high=np.inf, shape=(20,), dtype=np.float32),
                "cam_top_oblique": spaces.Box(low=0, high=255, shape=(h, w, 3), dtype=np.uint8),
                "cam_side_oblique": spaces.Box(low=0, high=255, shape=(h, w, 3), dtype=np.uint8),
            }
        )

        # Lazy offscreen renderer (MUJOCO_GL=egl)
        self._renderer: mujoco.Renderer | None = None

        # Runtime episode state
        self.scenario: ScenarioSpec = ScenarioSpec()
        self.rng: np.random.Generator = np.random.default_rng(0)
        self.step_count: int = 0
        self.latched: list[bool] = [False, False]
        self.release_counter: list[int] = [0, 0]
        self.ever_dual_latched: bool = False
        self.t_both_latched: float | None = None
        self.has_switched_pad: bool = False
        self.current_target_pad: str = "blue"
        self.beam_airborne_reached: bool = False
        self.post_release_settle_steps: int = 0
        self.released_after_carry: bool = False
        self.t_release_s: float | None = None

        # Collision & failure flags
        self.hurdle_collision: bool = False
        self.carry_ground_contact: bool = False
        self.uav_collision: bool = False

        # Telemetry accumulators
        self._sep_sq_errors: list[float] = []
        self._tilt_degs: list[float] = []
        self._tension_imbs: list[float] = []
        self._sag_sq_errors: list[float] = []
        self._prev_uav_vel: np.ndarray = np.zeros((2, 3), dtype=np.float64)
        self._uav_acc_z_est: np.ndarray = np.zeros(2, dtype=np.float64)
        self._last_cmd_pos: np.ndarray = np.array([[-1.15, -0.45, 0.85], [-1.15, 0.45, 0.85]], dtype=np.float64)
        self.step_trace: list[dict[str, Any]] = []

    def set_integral_compensator(self, enabled: bool) -> None:
        """Toggle inner-loop vertical integral payload compensator between methods."""
        self.cfg.use_integral_compensator = enabled
        self.ctrl1.cfg.use_integral_compensator = enabled
        self.ctrl2.cfg.use_integral_compensator = enabled

    def _ensure_renderer(self) -> mujoco.Renderer:
        if self._renderer is None:
            h, w = self.cfg.image_size
            self._renderer = mujoco.Renderer(self.model, height=h, width=w)
        return self._renderer

    def get_camera_matrices(self, cam_name: str) -> dict[str, np.ndarray]:
        """Return exact MuJoCo camera intrinsics K, world pos, and world-to-cam rotation."""
        cam_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_CAMERA, cam_name)
        h, w = self.cfg.image_size
        fovy_rad = np.deg2rad(float(self.model.cam_fovy[cam_id]))
        fy = 0.5 * h / np.tan(0.5 * fovy_rad)
        fx = fy
        cx = 0.5 * (w - 1)
        cy = 0.5 * (h - 1)
        K = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float64)
        cam_pos = self.data.cam_xpos[cam_id].copy()
        # MuJoCo camera axes: X right, Y up, -Z forward; OpenCV: X right, Y down, +Z forward
        R_c2w_mj = self.data.cam_xmat[cam_id].reshape(3, 3).copy()
        R_cv_to_mj = np.diag([1.0, -1.0, -1.0])
        R_c2w_cv = R_c2w_mj @ R_cv_to_mj
        return {"K": K, "cam_pos": cam_pos, "R_c2w_cv": R_c2w_cv, "R_c2w_mj": R_c2w_mj}

    def _set_tendon_active(self, idx: int, active: bool) -> None:
        tid = self.tendon_ids[idx]
        if active:
            self.model.tendon_stiffness[tid] = self.cfg.cable_stiffness
            self.model.tendon_damping[tid] = self.cfg.cable_damping
            self.model.tendon_rgba[tid, 3] = 1.0
            for gid in self.drop_vis_geoms[idx]:
                self.model.geom_rgba[gid, 3] = 0.0
        else:
            self.model.tendon_stiffness[tid] = 0.0
            self.model.tendon_damping[tid] = 0.0
            self.model.tendon_rgba[tid, 3] = 0.0
            for gid in self.drop_vis_geoms[idx]:
                self.model.geom_rgba[gid, 3] = 0.85

    def _compute_cable_tensions(self) -> tuple[float, float]:
        """Analytical unilateral cable tension T_i (N) from MuJoCo ten_length & ten_velocity."""
        tensions = []
        for idx, tid in enumerate(self.tendon_ids):
            if not self.latched[idx]:
                tensions.append(0.0)
                continue
            length = float(self.data.ten_length[tid])
            vel = float(self.data.ten_velocity[tid])
            stretch = length - self.cfg.cable_length_m
            if stretch > 0.0:
                t_val = max(0.0, self.cfg.cable_stiffness * stretch + self.cfg.cable_damping * vel)
            else:
                t_val = 0.0
            tensions.append(t_val)
        return tensions[0], tensions[1]

    def _beam_tilt_deg(self) -> float:
        p1 = self.data.site_xpos[self.site_eyelet1]
        p2 = self.data.site_xpos[self.site_eyelet2]
        vec = p2 - p1
        norm = float(np.linalg.norm(vec))
        if norm < 1e-6:
            return 0.0
        sin_angle = float(np.clip(abs(vec[2]) / norm, 0.0, 1.0))
        return float(np.rad2deg(np.arcsin(sin_angle)))

    def _check_contacts(self) -> None:
        beam_z = float(self.data.site_xpos[self.site_beam_center][2])
        beam_x = float(self.data.site_xpos[self.site_beam_center][0])
        if self.latched[0] and self.latched[1] and beam_z > 0.22:
            self.beam_airborne_reached = True

        for i in range(int(self.data.ncon)):
            c = self.data.contact[i]
            g1, g2 = int(c.geom1), int(c.geom2)
            pair = {g1, g2}
            # Beam vs hurdle collision
            if self.geom_beam in pair and self.geom_hurdle in pair:
                self.hurdle_collision = True
            # Beam dragging on ground mid-carry (after lift-off, before arrival near pad)
            if (
                self.beam_airborne_reached
                and (self.latched[0] or self.latched[1])
                and beam_x < 0.50
                and self.geom_beam in pair
                and self.geom_ground in pair
            ):
                self.carry_ground_contact = True
            # UAV collisions (UAV-UAV, UAV-ground, UAV-hurdle)
            g1_u1, g2_u1 = g1 in self.uav1_geoms, g2 in self.uav1_geoms
            g1_u2, g2_u2 = g1 in self.uav2_geoms, g2 in self.uav2_geoms
            if (g1_u1 and g2_u2) or (g1_u2 and g2_u1):
                self.uav_collision = True
            if (g1_u1 or g1_u2) and (g2 in (self.geom_ground, self.geom_hurdle)):
                self.uav_collision = True
            if (g2_u1 or g2_u2) and (g1 in (self.geom_ground, self.geom_hurdle)):
                self.uav_collision = True

    def _get_uav_kinematics(self, uav_idx: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        if uav_idx == 0:
            bid, qva = self.uav1_body_id, self.uav1_jnt_qvel
        else:
            bid, qva = self.uav2_body_id, self.uav2_jnt_qvel
        pos = self.data.xpos[bid].copy()
        vel = self.data.qvel[qva : qva + 3].copy()
        R = self.data.xmat[bid].reshape(3, 3).copy()
        omega = self.data.qvel[qva + 3 : qva + 6].copy()
        return pos, vel, R, omega

    def _get_obs(self) -> dict[str, Any]:
        p1, v1, R1, _ = self._get_uav_kinematics(0)
        p2, v2, R2, _ = self._get_uav_kinematics(1)
        rpy1 = rotmat_to_rpy(R1)
        rpy2 = rotmat_to_rpy(R2)

        if self.cfg.enable_proprio_noise:
            p1 = p1 + self.rng.normal(0.0, self.cfg.proprio_noise_pos_m, 3)
            p2 = p2 + self.rng.normal(0.0, self.cfg.proprio_noise_pos_m, 3)
            v1 = v1 + self.rng.normal(0.0, self.cfg.proprio_noise_vel_mps, 3)
            v2 = v2 + self.rng.normal(0.0, self.cfg.proprio_noise_vel_mps, 3)
            rpy1 = rpy1 + self.rng.normal(0.0, self.cfg.proprio_noise_rpy_rad, 3)
            rpy2 = rpy2 + self.rng.normal(0.0, self.cfg.proprio_noise_rpy_rad, 3)

        state = np.concatenate(
            [
                p1,
                v1,
                rpy1,
                p2,
                v2,
                rpy2,
                np.array([float(self.latched[0]), float(self.latched[1])], dtype=np.float64),
            ]
        ).astype(np.float32)

        if self.cfg.render_images:
            renderer = self._ensure_renderer()
            imgs = {}
            for cam_name in ("cam_top_oblique", "cam_side_oblique"):
                renderer.update_scene(self.data, camera=cam_name)
                img = renderer.render()
                if self.scenario.cam_noise_sigma > 0.0:
                    img_f = img.astype(np.float32) / 255.0
                    img_f = img_f + self.rng.normal(0.0, self.scenario.cam_noise_sigma, img_f.shape).astype(np.float32)
                    img = np.clip(img_f * 255.0, 0.0, 255.0).astype(np.uint8)
                imgs[cam_name] = img
        else:
            h, w = self.cfg.image_size
            imgs = {
                "cam_top_oblique": np.zeros((h, w, 3), dtype=np.uint8),
                "cam_side_oblique": np.zeros((h, w, 3), dtype=np.uint8),
            }

        return {
            "state": state,
            "cam_top_oblique": imgs["cam_top_oblique"],
            "cam_side_oblique": imgs["cam_side_oblique"],
            "prompt": PROMPTS[self.current_target_pad],
            "telemetry": {
                "thrust_z_n": np.array(
                    [self.ctrl1.last_force_world[2], self.ctrl2.last_force_world[2]], dtype=np.float32
                ),
                "acc_z_mps2": self._uav_acc_z_est.astype(np.float32).copy(),
                "last_cmd_z": self._last_cmd_pos[:, 2].astype(np.float32).copy(),
            },
        }

    def _get_privileged_info(self) -> dict[str, Any]:
        return {
            "beam_center": self.data.site_xpos[self.site_beam_center].copy(),
            "beam_eyelet1": self.data.site_xpos[self.site_eyelet1].copy(),
            "beam_eyelet2": self.data.site_xpos[self.site_eyelet2].copy(),
            "uav1_pos": self.data.xpos[self.uav1_body_id].copy(),
            "uav2_pos": self.data.xpos[self.uav2_body_id].copy(),
            "uav1_hook": self.data.site_xpos[self.site_hook1].copy(),
            "uav2_hook": self.data.site_xpos[self.site_hook2].copy(),
            "pad_blue": self.data.site_xpos[self.site_pad_blue].copy(),
            "pad_red": self.data.site_xpos[self.site_pad_red].copy(),
            "target_pad": self.current_target_pad,
            "latched": tuple(self.latched),
            "sim_time_s": float(self.data.time),
            "mass_kg": float(self.scenario.mass_kg),
        }

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        super().reset(seed=seed)

        if options and "scenario" in options:
            self.scenario = options["scenario"]
        else:
            s_seed = 1000 if seed is None else int(seed)
            self.scenario = ScenarioSpec(seed=s_seed)

        effective_seed = int(self.scenario.seed if seed is None else seed)
        self.rng = np.random.default_rng(effective_seed)

        mujoco.mj_resetData(self.model, self.data)

        # Reset tendons & visual markers before anything else
        self.latched = [False, False]
        self.release_counter = [0, 0]
        self._set_tendon_active(0, False)
        self._set_tendon_active(1, False)

        # Update beam mass & inertia proportionally
        mass_ratio = float(self.scenario.mass_kg) / self.base_beam_mass
        self.model.body_mass[self.beam_body_id] = float(self.scenario.mass_kg)
        self.model.body_inertia[self.beam_body_id] = self.base_beam_inertia * mass_ratio

        # mj_setConst restores qpos0, so refresh mass properties before setting poses.
        mujoco.mj_setConst(self.model, self.data)

        # Place beam with scenario offset & yaw on ground (z = 0.030)
        bx = self.cfg.pickup_center_xy[0]
        by = self.cfg.pickup_center_xy[1] + float(self.scenario.offset_lat_m)
        yaw_rad = np.deg2rad(float(self.scenario.offset_yaw_deg))
        self.data.qpos[self.beam_jnt_qpos : self.beam_jnt_qpos + 3] = [bx, by, 0.030]
        self.data.qpos[self.beam_jnt_qpos + 3 : self.beam_jnt_qpos + 7] = [
            np.cos(0.5 * yaw_rad),
            0.0,
            0.0,
            np.sin(0.5 * yaw_rad),
        ]

        # Park UAVs cleanly behind pickup zone (unobstructed initial cameras)
        self.data.qpos[self.uav1_jnt_qpos : self.uav1_jnt_qpos + 3] = [-1.15, -0.45, 0.85]
        self.data.qpos[self.uav1_jnt_qpos + 3 : self.uav1_jnt_qpos + 7] = [1.0, 0.0, 0.0, 0.0]
        self.data.qpos[self.uav2_jnt_qpos : self.uav2_jnt_qpos + 3] = [-1.15, 0.45, 0.85]
        self.data.qpos[self.uav2_jnt_qpos + 3 : self.uav2_jnt_qpos + 7] = [1.0, 0.0, 0.0, 0.0]
        self.data.qvel[:] = 0.0

        mujoco.mj_forward(self.model, self.data)

        # Reset SE(3) controllers
        self.ctrl1.reset()
        self.ctrl2.reset()
        self.ctrl1.set_inertia(self.model.body_inertia[self.uav1_body_id])
        self.ctrl2.set_inertia(self.model.body_inertia[self.uav2_body_id])

        # Reset episode flags & metrics
        self.step_count = 0
        self.ever_dual_latched = False
        self.t_both_latched = None
        self.has_switched_pad = False
        self.current_target_pad = str(self.scenario.target_pad)
        self.beam_airborne_reached = False
        self.post_release_settle_steps = 0
        self.released_after_carry = False
        self.t_release_s = None
        self.hurdle_collision = False
        self.carry_ground_contact = False
        self.uav_collision = False

        self._sep_sq_errors.clear()
        self._tilt_degs.clear()
        self._tension_imbs.clear()
        self._sag_sq_errors.clear()
        self._prev_uav_vel = np.zeros((2, 3), dtype=np.float64)
        self._uav_acc_z_est = np.zeros(2, dtype=np.float64)
        self._last_cmd_pos = np.array([[-1.15, -0.45, 0.85], [-1.15, 0.45, 0.85]], dtype=np.float64)
        self.step_trace = []

        obs = self._get_obs()
        info = {"privileged": self._get_privileged_info(), "scenario": self.scenario}
        return obs, info

    def _update_latches(self, l1_cmd: float, l2_cmd: float) -> None:
        hook_sites = (self.site_hook1, self.site_hook2)
        eyelet_sites = (self.site_eyelet1, self.site_eyelet2)
        cmds = (l1_cmd, l2_cmd)

        for idx in range(2):
            if not self.latched[idx]:
                if cmds[idx] > self.cfg.latch_engage_thresh:
                    dist = float(
                        np.linalg.norm(
                            self.data.site_xpos[hook_sites[idx]] - self.data.site_xpos[eyelet_sites[idx]]
                        )
                    )
                    if dist <= self.cfg.latch_capture_radius_m:
                        self.latched[idx] = True
                        self.release_counter[idx] = 0
                        self._set_tendon_active(idx, True)
            else:
                if cmds[idx] < self.cfg.latch_release_thresh:
                    self.release_counter[idx] += 1
                    if self.release_counter[idx] >= self.cfg.latch_release_consecutive_steps:
                        self.latched[idx] = False
                        self.release_counter[idx] = 0
                        self._set_tendon_active(idx, False)
                else:
                    self.release_counter[idx] = 0

        if self.latched[0] and self.latched[1]:
            if not self.ever_dual_latched:
                self.ever_dual_latched = True
                self.t_both_latched = float(self.data.time)
        elif self.ever_dual_latched and (not self.latched[0]) and (not self.latched[1]):
            if not self.released_after_carry:
                self.released_after_carry = True
                self.t_release_s = float(self.data.time)

    def _evaluate_episode_outcome(self, timed_out: bool) -> dict[str, Any]:
        beam_pos = self.data.site_xpos[self.site_beam_center].copy()
        target_xy = np.array(
            self.cfg.pad_blue_xy if self.current_target_pad == "blue" else self.cfg.pad_red_xy,
            dtype=np.float64,
        )
        other_xy = np.array(
            self.cfg.pad_red_xy if self.current_target_pad == "blue" else self.cfg.pad_blue_xy,
            dtype=np.float64,
        )
        placement_err_cm = float(100.0 * np.linalg.norm(beam_pos[:2] - target_xy))
        other_pad_err_cm = float(100.0 * np.linalg.norm(beam_pos[:2] - other_xy))
        final_tilt_deg = self._beam_tilt_deg()
        clean_unlatch = self.released_after_carry and (not self.latched[0]) and (not self.latched[1])
        resting_on_pad = beam_pos[2] < 0.12

        success = (
            self.ever_dual_latched
            and clean_unlatch
            and resting_on_pad
            and (placement_err_cm < self.cfg.placement_err_max_cm)
            and (final_tilt_deg < self.cfg.final_tilt_max_deg)
            and (not self.hurdle_collision)
            and (not self.carry_ground_contact)
            and (not self.uav_collision)
        )

        # Exclusive failure mode taxonomy (M9)
        if success:
            failure_mode = "none"
        elif self.uav_collision:
            failure_mode = "uav_collision"
        elif self.hurdle_collision or self.carry_ground_contact:
            failure_mode = "hurdle_collision"
        elif not self.ever_dual_latched:
            failure_mode = "missed_latch"
        elif self.released_after_carry and other_pad_err_cm < self.cfg.placement_err_max_cm:
            failure_mode = "wrong_pad"
        elif self.released_after_carry and beam_pos[0] < 0.35:
            failure_mode = "drop_unlatch"
        elif self.released_after_carry:
            failure_mode = "placement_oob"
        elif timed_out:
            failure_mode = "timeout"
        else:
            failure_mode = "drop_unlatch"

        sep_err_rms_cm = float(100.0 * np.sqrt(np.mean(self._sep_sq_errors))) if self._sep_sq_errors else float("nan")
        tilt_max_deg = float(np.max(self._tilt_degs)) if self._tilt_degs else float("nan")
        tension_imb_pct = float(100.0 * np.mean(self._tension_imbs)) if self._tension_imbs else float("nan")
        sag_rms_cm = float(100.0 * np.sqrt(np.mean(self._sag_sq_errors))) if self._sag_sq_errors else float("nan")
        completion_time_s = float(self.t_release_s) if (success and self.t_release_s is not None) else float("nan")

        return {
            "dual_latched": int(self.ever_dual_latched),
            "success": int(success),
            "failure_mode": failure_mode,
            "placement_err_cm": placement_err_cm,
            "sep_err_rms_cm": sep_err_rms_cm,
            "tilt_max_deg": tilt_max_deg,
            "tension_imb_pct": tension_imb_pct,
            "sag_rms_cm": sag_rms_cm,
            "completion_time_s": completion_time_s,
            "hurdle_collision": bool(self.hurdle_collision),
            "carry_ground_contact": bool(self.carry_ground_contact),
            "uav_collision": bool(self.uav_collision),
            "final_tilt_deg": final_tilt_deg,
        }

    def step(self, action: np.ndarray) -> tuple[dict[str, Any], float, bool, bool, dict[str, Any]]:
        act = np.clip(np.asarray(action, dtype=np.float64), self.action_low, self.action_high)
        p1_des = act[0:3]
        p2_des = act[3:6]
        l1_cmd, l2_cmd = float(act[6]), float(act[7])
        self._last_cmd_pos[0] = p1_des
        self._last_cmd_pos[1] = p2_des

        # Update latch states at 10 Hz policy step
        self._update_latches(l1_cmd, l2_cmd)

        # Trigger Tier B mid-flight pad switch post-latch
        if (
            self.scenario.pad_switch
            and (not self.has_switched_pad)
            and self.t_both_latched is not None
            and float(self.data.time) >= self.t_both_latched + self.scenario.pad_switch_post_latch_s
        ):
            self.current_target_pad = "red" if self.current_target_pad == "blue" else "blue"
            self.has_switched_pad = True

        # Run 100 Hz SE(3) control loop & 500 Hz MuJoCo physics substeps
        dual_latched_now = self.latched[0] and self.latched[1]
        for _ in range(self.ctrl_per_policy):
            p1, v1, R1, w1 = self._get_uav_kinematics(0)
            p2, v2, R2, w2 = self._get_uav_kinematics(1)

            # Estimate vertical acceleration for IMU residual Delta-z
            self._uav_acc_z_est[0] = (v1[2] - self._prev_uav_vel[0, 2]) / self.dt_ctrl
            self._uav_acc_z_est[1] = (v2[2] - self._prev_uav_vel[1, 2]) / self.dt_ctrl
            self._prev_uav_vel[0] = v1
            self._prev_uav_vel[1] = v2

            f1 = self.ctrl1.compute_motor_forces(
                pos=p1,
                vel=v1,
                rot_mat=R1,
                ang_vel_body=w1,
                pos_des=p1_des,
                yaw_des=0.0,
                dt=self.dt_ctrl,
                integral_active=dual_latched_now,
            )
            f2 = self.ctrl2.compute_motor_forces(
                pos=p2,
                vel=v2,
                rot_mat=R2,
                ang_vel_body=w2,
                pos_des=p2_des,
                yaw_des=0.0,
                dt=self.dt_ctrl,
                integral_active=dual_latched_now,
            )
            self.data.ctrl[0:4] = f1
            self.data.ctrl[4:8] = f2

            for _ in range(self.phys_per_ctrl):
                mujoco.mj_step(self.model, self.data)
                self._check_contacts()

        self.step_count += 1

        # Log carry-phase continuous metrics (all dual-latched episodes -> no survivor bias)
        p1_now, _, _, _ = self._get_uav_kinematics(0)
        p2_now, _, _, _ = self._get_uav_kinematics(1)
        t1, t2 = self._compute_cable_tensions()
        tilt_deg = self._beam_tilt_deg()
        sep_err = abs(float(np.linalg.norm(p1_now - p2_now)) - self.cfg.beam_length_m)
        sag_m = 0.5 * (max(0.0, float(p1_des[2] - p1_now[2])) + max(0.0, float(p2_des[2] - p2_now[2])))

        if self.latched[0] and self.latched[1]:
            self._sep_sq_errors.append(sep_err * sep_err)
            self._tilt_degs.append(tilt_deg)
            self._sag_sq_errors.append(sag_m * sag_m)
            min_taut = self.cfg.tension_min_frac * self.scenario.mass_kg * GRAVITY
            if (t1 + t2) > min_taut:
                self._tension_imbs.append(abs(t1 - t2) / (t1 + t2))

        self.step_trace.append(
            {
                "t": float(self.data.time),
                "latched1": int(self.latched[0]),
                "latched2": int(self.latched[1]),
                "uav1_z": float(p1_now[2]),
                "uav2_z": float(p2_now[2]),
                "cmd_z_mean": float(0.5 * (p1_des[2] + p2_des[2])),
                "beam_x": float(self.data.site_xpos[self.site_beam_center][0]),
                "beam_y": float(self.data.site_xpos[self.site_beam_center][1]),
                "beam_z": float(self.data.site_xpos[self.site_beam_center][2]),
                "sep_err_cm": float(100.0 * sep_err),
                "tilt_deg": float(tilt_deg),
                "sag_cm": float(100.0 * sag_m),
                "T1_n": float(t1),
                "T2_n": float(t2),
            }
        )

        # Termination checks
        terminated = False
        if self.uav_collision:
            terminated = True
        elif self.released_after_carry:
            self.post_release_settle_steps += 1
            if self.post_release_settle_steps >= 5:
                terminated = True

        truncated = (not terminated) and (self.step_count >= self.max_policy_steps)
        obs = self._get_obs()
        info: dict[str, Any] = {
            "privileged": self._get_privileged_info(),
            "tensions": (t1, t2),
            "tilt_deg": tilt_deg,
            "sep_err_cm": 100.0 * sep_err,
            "sag_cm": 100.0 * sag_m,
        }

        reward = 0.0
        if terminated or truncated:
            metrics = self._evaluate_episode_outcome(timed_out=truncated)
            info["episode_metrics"] = metrics
            reward = 1.0 if metrics["success"] else 0.0

        return obs, reward, terminated, truncated, info

    def close(self) -> None:
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None
