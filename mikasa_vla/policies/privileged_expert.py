"""Shared Virtual-Structure Minimum-Jerk Planner and Privileged Expert (`C-Priv`).

Implements:
- `VirtualStructureMinJerkPlanner`: Conservative 5th-order minimum-jerk trajectory planner
  with virtual-structure formation (`||p2 - p1|| = d_nom`), hurdle clearance, and seamless
  mid-flight target-pad replanning when `obs["prompt"]` changes.
- `PrivilegedExpertPolicy`: Ground-truth oracle (`C-Priv`) and automated DART dataset expert.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any
import numpy as np

from mikasa_vla.policies.base import BasePolicy


def min_jerk_alpha(tau: float) -> float:
    """5th-order minimum-jerk scalar profile s(tau) in [0, 1] for tau in [0, 1]."""
    t = float(np.clip(tau, 0.0, 1.0))
    return 10.0 * t**3 - 15.0 * t**4 + 6.0 * t**5


def parse_target_pad(prompt: str) -> str:
    p = prompt.lower()
    if "red" in p:
        return "red"
    return "blue"


@dataclass
class PlannerConfig:
    d_nom: float = 0.90
    cable_length_m: float = 0.45
    z_approach: float = 0.72
    z_latch: float = 0.495      # hook tip at z_uav - 0.45 = 0.045 m (eyelet at 0.055 m -> 1 cm offset!)
    z_cruise: float = 0.90      # nominal beam bottom = 0.42 m -> 17 cm hurdle clearance (h=0.25 m)
    z_place: float = 0.495      # gentle touchdown onto pad before unlatching
    z_retract: float = 0.68
    dt_policy: float = 0.10

    # Conservative phase durations (s) to avoid exciting cable-pendulum swing modes
    t_approach_s: float = 2.0
    t_descend_latch_s: float = 1.6
    t_lift_s: float = 2.2
    t_transport_s: float = 5.5
    t_descend_place_s: float = 2.4
    t_settle_before_release_s: float = 0.8
    t_replan_s: float = 4.0


class VirtualStructureMinJerkPlanner:
    """Shared minimum-jerk formation state machine used by both C-Priv and C-CV."""

    def __init__(self, cfg: PlannerConfig | None = None):
        self.cfg = cfg or PlannerConfig()
        self.reset()

    def reset(self, z_cruise_override: float | None = None) -> None:
        self.phase: str = "APPROACH"
        self.phase_t: float = 0.0
        self.z_cruise: float = self.cfg.z_cruise if z_cruise_override is None else float(z_cruise_override)

        self.start_p1: np.ndarray | None = None
        self.start_p2: np.ndarray | None = None
        self.goal_p1: np.ndarray | None = None
        self.goal_p2: np.ndarray | None = None
        self.segment_dur: float = 2.0

        self.current_cmd_p1: np.ndarray | None = None
        self.current_cmd_p2: np.ndarray | None = None
        self.active_pad: str | None = None

    def _begin_segment(
        self,
        phase: str,
        p1_start: np.ndarray,
        p2_start: np.ndarray,
        p1_goal: np.ndarray,
        p2_goal: np.ndarray,
        duration_s: float,
    ) -> None:
        self.phase = phase
        self.phase_t = 0.0
        self.start_p1 = p1_start.copy()
        self.start_p2 = p2_start.copy()
        self.goal_p1 = p1_goal.copy()
        self.goal_p2 = p2_goal.copy()
        self.segment_dur = max(float(duration_s), 0.2)

    def _pad_formation_goals(self, pad_xy: np.ndarray, z: float) -> tuple[np.ndarray, np.ndarray]:
        half = 0.5 * self.cfg.d_nom
        p1 = np.array([pad_xy[0], pad_xy[1] - half, z], dtype=np.float64)
        p2 = np.array([pad_xy[0], pad_xy[1] + half, z], dtype=np.float64)
        return p1, p2

    def step(
        self,
        uav1_pos: np.ndarray,
        uav2_pos: np.ndarray,
        latched1: bool,
        latched2: bool,
        eyelet1_xy: np.ndarray,
        eyelet2_xy: np.ndarray,
        pad_blue_xy: np.ndarray,
        pad_red_xy: np.ndarray,
        target_pad: str,
    ) -> np.ndarray:
        """Compute next 8-D setpoint action `[x1, y1, z1, x2, y2, z2, l1, l2]`."""
        pad_xy = pad_blue_xy if target_pad == "blue" else pad_red_xy

        # Initialize first segment on step 0
        if self.start_p1 is None:
            g1 = np.array([eyelet1_xy[0], eyelet1_xy[1], self.cfg.z_approach], dtype=np.float64)
            g2 = np.array([eyelet2_xy[0], eyelet2_xy[1], self.cfg.z_approach], dtype=np.float64)
            self._begin_segment("APPROACH", uav1_pos, uav2_pos, g1, g2, self.cfg.t_approach_s)
            self.active_pad = target_pad

        # Handle dynamic Tier B mid-flight target-pad switch during carry
        if (
            self.active_pad is not None
            and target_pad != self.active_pad
            and self.phase in ("TRANSPORT", "DESCEND_PLACE", "SETTLE_PLACE")
            and latched1
            and latched2
        ):
            self.active_pad = target_pad
            cur1 = self.current_cmd_p1 if self.current_cmd_p1 is not None else uav1_pos
            cur2 = self.current_cmd_p2 if self.current_cmd_p2 is not None else uav2_pos
            g1, g2 = self._pad_formation_goals(pad_xy, self.z_cruise)
            self._begin_segment("TRANSPORT", cur1, cur2, g1, g2, self.cfg.t_replan_s)
        else:
            self.active_pad = target_pad

        # Evaluate current minimum-jerk segment
        self.phase_t += self.cfg.dt_policy
        alpha = min_jerk_alpha(self.phase_t / self.segment_dur)
        cmd_p1 = (1.0 - alpha) * self.start_p1 + alpha * self.goal_p1
        cmd_p2 = (1.0 - alpha) * self.start_p2 + alpha * self.goal_p2
        self.current_cmd_p1 = cmd_p1
        self.current_cmd_p2 = cmd_p2

        # Default latch commands per phase
        if self.phase == "APPROACH":
            l1, l2 = 0.0, 0.0
            if self.phase_t >= self.segment_dur:
                g1 = np.array([eyelet1_xy[0], eyelet1_xy[1], self.cfg.z_latch], dtype=np.float64)
                g2 = np.array([eyelet2_xy[0], eyelet2_xy[1], self.cfg.z_latch], dtype=np.float64)
                self._begin_segment("DESCEND_LATCH", cmd_p1, cmd_p2, g1, g2, self.cfg.t_descend_latch_s)

        elif self.phase == "DESCEND_LATCH":
            # Command latch engagement as soon as hooks are close to eyelets
            l1 = 1.0 if (uav1_pos[2] < self.cfg.z_latch + 0.12) else 0.0
            l2 = 1.0 if (uav2_pos[2] < self.cfg.z_latch + 0.12) else 0.0
            if latched1 and latched2:
                # Enforce exact nominal separation d_nom during lift
                mid_xy = 0.5 * (eyelet1_xy + eyelet2_xy)
                vec = eyelet2_xy - eyelet1_xy
                nrm = float(np.linalg.norm(vec))
                u_dir = vec / nrm if nrm > 1e-6 else np.array([0.0, 1.0])
                g1 = np.array([mid_xy[0] - 0.5 * self.cfg.d_nom * u_dir[0], mid_xy[1] - 0.5 * self.cfg.d_nom * u_dir[1], self.z_cruise])
                g2 = np.array([mid_xy[0] + 0.5 * self.cfg.d_nom * u_dir[0], mid_xy[1] + 0.5 * self.cfg.d_nom * u_dir[1], self.z_cruise])
                self._begin_segment("LIFT", cmd_p1, cmd_p2, g1, g2, self.cfg.t_lift_s)
            elif self.phase_t >= self.segment_dur:
                # Hold at latch pose with latch commanded until both hooks catch
                l1, l2 = 1.0, 1.0

        elif self.phase == "LIFT":
            l1, l2 = 1.0, 1.0
            if self.phase_t >= self.segment_dur:
                g1, g2 = self._pad_formation_goals(pad_xy, self.z_cruise)
                self._begin_segment("TRANSPORT", cmd_p1, cmd_p2, g1, g2, self.cfg.t_transport_s)

        elif self.phase == "TRANSPORT":
            l1, l2 = 1.0, 1.0
            if self.phase_t >= self.segment_dur:
                g1, g2 = self._pad_formation_goals(pad_xy, self.cfg.z_place)
                self._begin_segment("DESCEND_PLACE", cmd_p1, cmd_p2, g1, g2, self.cfg.t_descend_place_s)

        elif self.phase == "DESCEND_PLACE":
            l1, l2 = 1.0, 1.0
            if self.phase_t >= self.segment_dur:
                self._begin_segment("SETTLE_PLACE", cmd_p1, cmd_p2, cmd_p1, cmd_p2, self.cfg.t_settle_before_release_s)

        elif self.phase == "SETTLE_PLACE":
            l1, l2 = 1.0, 1.0
            if self.phase_t >= self.segment_dur:
                g1, g2 = self._pad_formation_goals(pad_xy, self.cfg.z_retract)
                self._begin_segment("RELEASE", cmd_p1, cmd_p2, g1, g2, 1.2)

        else:  # RELEASE
            l1, l2 = 0.0, 0.0

        return np.array(
            [cmd_p1[0], cmd_p1[1], cmd_p1[2], cmd_p2[0], cmd_p2[1], cmd_p2[2], l1, l2],
            dtype=np.float32,
        )


class PrivilegedExpertPolicy(BasePolicy):
    """Ground-truth oracle (`C-Priv`) and DART demonstration expert."""

    name = "C-Priv"
    uses_integral_compensator = True
    uses_privileged_info = True

    def __init__(self, planner_cfg: PlannerConfig | None = None):
        self.planner = VirtualStructureMinJerkPlanner(planner_cfg)
        self._eyelet1_xy: np.ndarray | None = None
        self._eyelet2_xy: np.ndarray | None = None
        self._pad_blue_xy: np.ndarray | None = None
        self._pad_red_xy: np.ndarray | None = None

    def reset(self, scenario_info: dict[str, Any] | None = None) -> None:
        z_override = None
        if scenario_info and "z_cruise_override" in scenario_info:
            z_override = scenario_info["z_cruise_override"]
        self.planner.reset(z_cruise_override=z_override)
        self._eyelet1_xy = None
        self._eyelet2_xy = None
        self._pad_blue_xy = None
        self._pad_red_xy = None

    def act(self, obs: dict[str, Any], info: dict[str, Any] | None = None) -> np.ndarray:
        assert info is not None and "privileged" in info, "PrivilegedExpertPolicy requires info['privileged']"
        priv = info["privileged"]
        state = obs["state"]

        # Cache initial ground-truth pad positions; track beam eyelets until latched
        if self._pad_blue_xy is None:
            self._pad_blue_xy = np.asarray(priv["pad_blue"][:2], dtype=np.float64)
            self._pad_red_xy = np.asarray(priv["pad_red"][:2], dtype=np.float64)
        latched1 = bool(state[18] > 0.5)
        latched2 = bool(state[19] > 0.5)
        if not (latched1 and latched2):
            self._eyelet1_xy = np.asarray(priv["beam_eyelet1"][:2], dtype=np.float64)
            self._eyelet2_xy = np.asarray(priv["beam_eyelet2"][:2], dtype=np.float64)

        uav1_pos = np.asarray(priv["uav1_pos"], dtype=np.float64)
        uav2_pos = np.asarray(priv["uav2_pos"], dtype=np.float64)
        target_pad = parse_target_pad(obs["prompt"])

        return self.planner.step(
            uav1_pos=uav1_pos,
            uav2_pos=uav2_pos,
            latched1=latched1,
            latched2=latched2,
            eyelet1_xy=self._eyelet1_xy,
            eyelet2_xy=self._eyelet2_xy,
            pad_blue_xy=self._pad_blue_xy,
            pad_red_xy=self._pad_red_xy,
            target_pad=target_pad,
        )
