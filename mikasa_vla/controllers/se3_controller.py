"""Geometric Tracking Controller on SE(3) (Lee, Leok & McClamroch, 2010).

Shared 100 Hz inner-loop controller for both Classical and VLA tracks in MIKASA-VLA.
Reuses the exact verified symmetric X-4 rotor mixer convention from
`uav-controller/envs/pid_controller.py` (d=0.10607 m, km=0.016 m, f_max=6.0 N).

Vertical integral payload compensation (`use_integral_compensator`) is toggled per method:
- Classical-Privileged / Classical-OpenCV: enabled on dual-latch
- V-Naive / V-Guided: disabled (exposing payload sag to Phi_coop)
- V-Naive + Integral (T5 ablation): enabled on dual-latch
"""

from __future__ import annotations

from dataclasses import dataclass, field
import numpy as np

GRAVITY = 9.81


def _vee(skew: np.ndarray) -> np.ndarray:
    """Inverse of the hat map so(3) -> R^3."""
    return np.array([skew[2, 1], skew[0, 2], skew[1, 0]], dtype=np.float64)


@dataclass
class SE3ControllerConfig:
    mass_kg: float = 0.80
    inertia_diag: tuple[float, float, float] = (0.0045, 0.0045, 0.0085)
    arm_d: float = 0.10607
    km: float = 0.016
    f_min: float = 0.0
    f_max: float = 6.0

    # Position PD gains (chosen so 0.4-1.0 kg PD-only sag is 14-35 cm -> exposes hurdle!)
    kp_pos: tuple[float, float, float] = (12.0, 12.0, 14.0)
    kv_pos: tuple[float, float, float] = (6.8, 6.8, 7.2)

    # Vertical integral payload compensator (Routh-Hurwitz: kp_z * kv_z / m = 126.0 >> ki_z)
    ki_z: float = 24.0
    int_z_limit_n: float = 10.0  # max integral vertical force (N) per UAV

    # Attitude SO(3) gains (time-scale separated: faster than position loop)
    k_R: tuple[float, float, float] = (1.6, 1.6, 0.45)
    k_omega: tuple[float, float, float] = (0.24, 0.24, 0.10)

    # Safety clamps
    max_tilt_rad: float = np.deg2rad(32.0)
    max_pos_err_m: float = 0.45
    max_vel_cmd_mps: float = 1.5
    use_integral_compensator: bool = False


class SE3GeometricController:
    """Single-UAV 100 Hz geometric SE(3) tracking controller with toggleable z-integrator."""

    def __init__(self, cfg: SE3ControllerConfig | None = None):
        self.cfg = cfg or SE3ControllerConfig()
        self.J = np.diag(np.asarray(self.cfg.inertia_diag, dtype=np.float64))
        self.kp_pos = np.asarray(self.cfg.kp_pos, dtype=np.float64)
        self.kv_pos = np.asarray(self.cfg.kv_pos, dtype=np.float64)
        self.k_R = np.asarray(self.cfg.k_R, dtype=np.float64)
        self.k_omega = np.asarray(self.cfg.k_omega, dtype=np.float64)

        self.int_force_z: float = 0.0
        self.last_thrust_n: float = self.cfg.mass_kg * GRAVITY
        self.last_force_world: np.ndarray = np.array([0.0, 0.0, self.cfg.mass_kg * GRAVITY])

    def reset(self) -> None:
        self.int_force_z = 0.0
        self.last_thrust_n = self.cfg.mass_kg * GRAVITY
        self.last_force_world = np.array([0.0, 0.0, self.cfg.mass_kg * GRAVITY])

    def set_inertia(self, inertia_diag: np.ndarray) -> None:
        """Optionally synchronize J directly from compiled MuJoCo model.body_inertia."""
        self.J = np.diag(np.asarray(inertia_diag, dtype=np.float64))

    def compute_motor_forces(
        self,
        pos: np.ndarray,
        vel: np.ndarray,
        rot_mat: np.ndarray,
        ang_vel_body: np.ndarray,
        pos_des: np.ndarray,
        vel_des: np.ndarray | None = None,
        acc_des: np.ndarray | None = None,
        yaw_des: float = 0.0,
        dt: float = 0.01,
        integral_active: bool = False,
    ) -> np.ndarray:
        """Compute 4 motor thrusts [F0, F1, F2, F3] in [f_min, f_max].

        Args:
            pos: Current world position (3,).
            vel: Current world linear velocity (3,).
            rot_mat: Current body-to-world rotation matrix R in SO(3) (3, 3).
            ang_vel_body: Current body angular velocity [p, q, r] (3,).
            pos_des: Desired world position (3,).
            vel_des: Desired world velocity (3,), defaults to zero.
            acc_des: Desired feedforward acceleration (3,), defaults to zero.
            yaw_des: Desired yaw angle (rad), locked to 0.0 in MIKASA-VLA.
            dt: Control timestep (s), 0.01 s at 100 Hz.
            integral_active: True when vertical integral payload compensator should integrate
                (e.g., when latched and `cfg.use_integral_compensator` is True).
        """
        v_des = np.zeros(3, dtype=np.float64) if vel_des is None else np.asarray(vel_des, dtype=np.float64)
        a_des = np.zeros(3, dtype=np.float64) if acc_des is None else np.asarray(acc_des, dtype=np.float64)

        # Position & velocity error (clip position error to keep aggressive jumps well-damped)
        e_p = np.asarray(pos, dtype=np.float64) - np.asarray(pos_des, dtype=np.float64)
        e_p_norm = float(np.linalg.norm(e_p))
        if e_p_norm > self.cfg.max_pos_err_m:
            e_p = e_p * (self.cfg.max_pos_err_m / e_p_norm)
        e_v = np.asarray(vel, dtype=np.float64) - v_des

        # Vertical integral disturbance compensator (active only when enabled & latched)
        if self.cfg.use_integral_compensator and integral_active:
            self.int_force_z += self.cfg.ki_z * (-e_p[2]) * dt
            self.int_force_z = float(np.clip(self.int_force_z, -2.0, self.cfg.int_z_limit_n))
        elif not integral_active:
            # Smoothly decay integral state after release so unlatched drone does not jump upward
            self.int_force_z *= max(0.0, 1.0 - 5.0 * dt)

        # Desired translational force vector in world frame
        f_int = np.array([0.0, 0.0, self.int_force_z], dtype=np.float64) if self.cfg.use_integral_compensator else np.zeros(3)
        F_des = (
            -self.kp_pos * e_p
            - self.kv_pos * e_v
            + self.cfg.mass_kg * (np.array([0.0, 0.0, GRAVITY]) + a_des)
            + f_int
        )

        # Enforce upward thrust and tilt angle limit for stability
        F_des[2] = max(F_des[2], 1.5)
        horiz_norm = float(np.linalg.norm(F_des[:2]))
        max_horiz = F_des[2] * np.tan(self.cfg.max_tilt_rad)
        if horiz_norm > max_horiz and horiz_norm > 1e-8:
            F_des[:2] *= max_horiz / horiz_norm

        # Desired body axes R_d = [b1_d, b2_d, b3_d]
        b3_d = F_des / np.linalg.norm(F_des)
        b1_c = np.array([np.cos(yaw_des), np.sin(yaw_des), 0.0], dtype=np.float64)
        b2_d = np.cross(b3_d, b1_c)
        b2_norm = float(np.linalg.norm(b2_d))
        if b2_norm < 1e-6:
            b2_d = np.array([0.0, 1.0, 0.0], dtype=np.float64)
        else:
            b2_d /= b2_norm
        b1_d = np.cross(b2_d, b3_d)
        R_d = np.column_stack((b1_d, b2_d, b3_d))

        # Collective thrust projection onto current body z-axis
        R = np.asarray(rot_mat, dtype=np.float64)
        b3 = R[:, 2]
        thrust_cmd = float(np.dot(F_des, b3))
        thrust_cmd = float(np.clip(thrust_cmd, 0.5, 4.0 * self.cfg.f_max))

        # Geometric attitude error on SO(3) (Lee et al., 2010)
        e_R = 0.5 * _vee(R_d.T @ R - R.T @ R_d)
        omega = np.asarray(ang_vel_body, dtype=np.float64)
        e_omega = omega  # quasi-static desired angular velocity Omega_d = 0

        # Attitude torque law with gyroscopic compensation
        tau = -self.k_R * e_R - self.k_omega * e_omega + np.cross(omega, self.J @ omega)

        # Store diagnostics for closed-loop IMU/thrust-residual Delta-z estimation
        self.last_thrust_n = thrust_cmd
        self.last_force_world = thrust_cmd * b3

        return self.mix_motors(thrust_cmd, tau)

    def mix_motors(self, thrust_cmd: float, tau: np.ndarray) -> np.ndarray:
        """Exact symmetric X-4 inverse mixer verified in `uav-controller/envs/pid_controller.py`.

        Motor layout:
            F0: Front-Right (+d, -d), CCW (-km)
            F1: Front-Left  (+d, +d), CW  (+km)
            F2: Rear-Left   (-d, +d), CCW (-km)
            F3: Rear-Right  (-d, -d), CW  (+km)
        """
        inv_4d = 1.0 / (4.0 * self.cfg.arm_d)
        inv_4km = 1.0 / (4.0 * self.cfg.km)
        f_base = 0.25 * thrust_cmd
        tx, ty, tz = float(tau[0]), float(tau[1]), float(tau[2])

        f0 = f_base - inv_4d * tx - inv_4d * ty - inv_4km * tz
        f1 = f_base + inv_4d * tx - inv_4d * ty + inv_4km * tz
        f2 = f_base + inv_4d * tx + inv_4d * ty - inv_4km * tz
        f3 = f_base - inv_4d * tx + inv_4d * ty + inv_4km * tz

        forces = np.array([f0, f1, f2, f3], dtype=np.float64)
        return np.clip(forces, self.cfg.f_min, self.cfg.f_max)
