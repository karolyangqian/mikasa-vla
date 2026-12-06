"""Cooperative Physics Guidance (Phi_coop) for Flow-Matching SmolVLA (v2 Audited).

Critical v2 Mathematical Guarantees:
1. Exact Hugging Face `lerobot` flow-matching convention (`modeling_smolvla.py`):
   - Flow time runs BACKWARD from t = 1.0 (Gaussian noise eps) to t = 0.0 (clean action A):
     x_t = t * eps + (1 - t) * A, target velocity u_t = eps - A, Euler step x_{t+dt} = x_t + dt * v_t (dt < 0).
   - Exact 1-step clean estimate: A_hat = x_t - t * v_t  (NOT x_tau + (1 - tau) * v_t!).
2. Physical-space step clipping before mapping into normalized space:
   - Eliminates sigma^2 axis distortion under MEAN_STD normalization.
   - Modifies ONLY active position dims [:6]; latches [6:8] and padded dims [8:32] are untouched.
3. Singularity-safe separation norm sqrt(||p1 - p2||^2 + eps^2) (zero NaNs even if p1 == p2).
4. Oracle-free phase & descent gating:
   - Uses unguided clean prediction z_ref = z_bar_base (no external planner oracle!).
   - Automatically disables sag boost on descending or low-altitude placement timesteps.
5. Non-divergent closed-loop Delta-z estimation via LPF onboard thrust/acceleration residual
   (or non-accumulating steady-state droop), strictly avoiding integral windup on z_cmd - z_actual.
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np

GRAVITY = 9.81


@dataclass
class ActionNormalizer:
    """Normalizer matching LeRobot `MEAN_STD` (default for SmolVLA) or `MIN_MAX` stats."""

    mode: str = "MEAN_STD"  # "MEAN_STD" or "MIN_MAX"
    mean: np.ndarray | None = None
    std: np.ndarray | None = None
    min_val: np.ndarray | None = None
    max_val: np.ndarray | None = None
    action_dim: int = 8

    def _scale(self) -> np.ndarray:
        if self.mode == "MEAN_STD":
            assert self.std is not None
            return np.maximum(np.asarray(self.std, dtype=np.float64)[: self.action_dim], 1e-6)
        if self.mode == "MIN_MAX":
            assert self.min_val is not None and self.max_val is not None
            lo = np.asarray(self.min_val, dtype=np.float64)[: self.action_dim]
            hi = np.asarray(self.max_val, dtype=np.float64)[: self.action_dim]
            return np.maximum(0.5 * (hi - lo), 1e-6)
        raise ValueError(f"Unsupported normalizer mode: {self.mode!r}")

    def unnormalize(self, x_norm: np.ndarray) -> np.ndarray:
        """Unnormalize active `[:action_dim]` coordinates into physical units (meters)."""
        x = np.asarray(x_norm, dtype=np.float64)[..., : self.action_dim]
        if self.mode == "MEAN_STD":
            assert self.mean is not None
            mu = np.asarray(self.mean, dtype=np.float64)[: self.action_dim]
            return mu + x * self._scale()
        if self.mode == "MIN_MAX":
            assert self.min_val is not None and self.max_val is not None
            lo = np.asarray(self.min_val, dtype=np.float64)[: self.action_dim]
            hi = np.asarray(self.max_val, dtype=np.float64)[: self.action_dim]
            return 0.5 * (x + 1.0) * (hi - lo) + lo
        raise ValueError(f"Unsupported normalizer mode: {self.mode!r}")

    def phys_delta_to_norm_delta(self, delta_phys: np.ndarray) -> np.ndarray:
        """Convert a physical-space position shift (meters) into normalized action-space delta."""
        scale = self._scale()[: delta_phys.shape[-1]]
        return np.asarray(delta_phys, dtype=np.float64) / scale


@dataclass
class PhiCoopConfig:
    # Core weights (collective z: 0.5*lam_z=3.0; differential z: 2*lam_lev+2*lam_sep=8.0; eta*L_Phi=0.8<2)
    lambda_z: float = 6.0
    lambda_sep: float = 2.0
    lambda_lev: float = 2.0
    eta: float = 0.10

    # Physical & numerical safety parameters
    d_nom: float = 0.90
    eps_norm: float = 1e-4
    max_step_m: float = 0.045        # max physical position correction per ODE step (m)
    guidance_t_start: float = 0.70   # activate guidance once denoising passes t <= 0.70
    ramp_by_one_minus_t: bool = False

    # Phase & oracle-free descent gating
    phase_gating: bool = True
    descent_lookahead_steps: int = 5
    descent_slope_thresh_m: float = 0.035
    descent_z_low_m: float = 0.62

    # Horizon weighting (higher emphasis on executed prefix)
    horizon: int = 50
    n_exec_emphasis: int = 10
    tail_weight_decay: float = 0.97

    # Closed-loop Delta-z estimator settings
    delta_z_mode: str = "thrust_residual"  # "thrust_residual" | "droop_lpf" | "fixed"
    fixed_delta_z_m: float = 0.14
    uav_mass_kg: float = 0.80
    kp_z: float = 14.0
    delta_z_lpf_alpha: float = 0.25
    delta_z_gain: float = 1.0
    delta_z_max_m: float = 0.42
    droop_max_vz_mps: float = 0.18

    def horizon_weights(self, H: int) -> np.ndarray:
        w = np.ones(H, dtype=np.float64)
        if H > self.n_exec_emphasis and self.tail_weight_decay < 1.0:
            k = np.arange(H - self.n_exec_emphasis, dtype=np.float64)
            w[self.n_exec_emphasis :] = self.tail_weight_decay ** (k + 1.0)
        return w

    def lipschitz_constant(self) -> float:
        """Upper bound L_Phi on the physical Hessian spectral norm of Phi_coop on r_k >= d_nom / 2.

        Phi_sag acts strictly along the collective vertical mode (z1 + z2), which is orthogonal to
        both Phi_lev and Phi_sep; the latter two couple along the differential vertical mode (z1 - z2),
        giving spectral norm bound max(0.5 * lambda_z, 2 * lambda_lev + 2 * lambda_sep).
        """
        return float(max(0.5 * self.lambda_z, 2.0 * self.lambda_lev + 2.0 * self.lambda_sep))

    def stability_margin(self) -> float:
        """Theoretical contraction margin 2 / (eta * L_Phi); > 1.0 guarantees stability."""
        denom = self.eta * self.lipschitz_constant()
        return float("inf") if denom <= 1e-12 else float(2.0 / denom)


def clean_estimate_lerobot_flow(x_t: np.ndarray, v_t: np.ndarray, t: float) -> np.ndarray:
    """Exact 1-step clean action estimate under LeRobot SmolVLA's backward flow convention.

    In `lerobot`'s `modeling_smolvla.py`:
        x_t = t * noise + (1 - t) * A
        u_t = noise - A
    Hence:
        x_t - t * u_t = t * noise + (1 - t) * A - t * (noise - A) = A.
    """
    return np.asarray(x_t, dtype=np.float64) - float(t) * np.asarray(v_t, dtype=np.float64)


def compute_descent_mask(
    z_bar_base: np.ndarray,
    lookahead: int = 5,
    slope_thresh_m: float = 0.035,
    z_low_m: float = 0.62,
) -> np.ndarray:
    """Oracle-free descent gate computed strictly from the unguided chunk's z profile.

    Returns float mask in {0.0, 1.0} of shape (H,) where 1.0 means cruising/climbing
    (sag compensation allowed) and 0.0 means descending/near-pad (sag boost disabled).
    """
    z = np.asarray(z_bar_base, dtype=np.float64)
    H = len(z)
    mask = np.ones(H, dtype=np.float64)
    for idx in range(H):
        j = min(idx + lookahead, H - 1)
        slope = z[j] - z[idx]
        if (slope < -slope_thresh_m) or (z[idx] < z_low_m):
            mask[idx] = 0.0
    return mask


def compute_phi_coop_and_grad(
    A_phys: np.ndarray,
    z_ref: np.ndarray,
    delta_z: float,
    cfg: PhiCoopConfig,
    dual_latched: bool,
    descent_mask: np.ndarray | None = None,
) -> tuple[float, np.ndarray]:
    """Compute scalar energy Phi_coop(A_phys) and analytic gradient dPhi/dA_phys (H, 6).

    Complexity: O(H) arithmetic operations, zero neural backpropagation.
    """
    A = np.asarray(A_phys, dtype=np.float64)
    H = A.shape[0]
    p1 = A[:, 0:3]
    p2 = A[:, 3:6]
    z1 = p1[:, 2]
    z2 = p2[:, 2]
    z_bar = 0.5 * (z1 + z2)

    w = cfg.horizon_weights(H)
    grad = np.zeros((H, 6), dtype=np.float64)
    energy = 0.0

    # Phase gating for sag & level-carry terms
    carry_active = True if (not cfg.phase_gating) else bool(dual_latched)

    # 1. Payload-sag hinge term (phase-gated + oracle-free descent-gated)
    if carry_active and cfg.lambda_z > 0.0:
        m_sag = np.ones(H, dtype=np.float64) if descent_mask is None else np.asarray(descent_mask, dtype=np.float64)
        hinge = np.maximum(0.0, np.asarray(z_ref, dtype=np.float64) + float(delta_z) - z_bar)
        energy += 0.5 * cfg.lambda_z * float(np.sum(w * m_sag * (hinge * hinge)))
        # d/dz_i [0.5 * lam_z * w * m * (z_ref + dz - 0.5*(z1+z2))_+^2] = -0.5 * lam_z * w * m * hinge
        gz = -0.5 * cfg.lambda_z * w * m_sag * hinge
        grad[:, 2] += gz
        grad[:, 5] += gz

    # 2. Inter-UAV separation term (singularity-safe with eps_norm)
    if cfg.lambda_sep > 0.0:
        diff = p1 - p2  # (H, 3)
        r = np.sqrt(np.sum(diff * diff, axis=1) + cfg.eps_norm * cfg.eps_norm)  # (H,)
        sep_err = r - cfg.d_nom
        energy += 0.5 * cfg.lambda_sep * float(np.sum(w * (sep_err * sep_err)))
        coeff = (cfg.lambda_sep * w * sep_err / r)[:, None]  # (H, 1)
        g_sep = coeff * diff
        grad[:, 0:3] += g_sep
        grad[:, 3:6] -= g_sep

    # 3. Level-carry term (phase-gated)
    if carry_active and cfg.lambda_lev > 0.0:
        z_diff = z1 - z2
        energy += 0.5 * cfg.lambda_lev * float(np.sum(w * (z_diff * z_diff)))
        g_lev = cfg.lambda_lev * w * z_diff
        grad[:, 2] += g_lev
        grad[:, 5] -= g_lev

    return float(energy), grad


class ClosedLoopDeltaZEstimator:
    """Non-divergent closed-loop payload-sag offset Delta-z estimator (no mass oracle)."""

    def __init__(self, cfg: PhiCoopConfig):
        self.cfg = cfg
        self.delta_z_m: float = 0.0
        self._load_force_lpf: float = 0.0
        self._droop_lpf: float = 0.0

    def reset(self) -> None:
        self.delta_z_m = 0.0
        self._load_force_lpf = 0.0
        self._droop_lpf = 0.0

    def update(
        self,
        dual_latched: bool,
        thrust_z_n: np.ndarray | None = None,
        acc_z_mps2: np.ndarray | None = None,
        z_cmd_mean: float | None = None,
        z_actual_mean: float | None = None,
        vz_actual_mean: float = 0.0,
    ) -> float:
        if not dual_latched:
            self._load_force_lpf *= 0.5
            self._droop_lpf *= 0.5
            self.delta_z_m = 0.0
            return 0.0

        mode = self.cfg.delta_z_mode
        if mode == "fixed":
            self.delta_z_m = float(np.clip(self.cfg.fixed_delta_z_m, 0.0, self.cfg.delta_z_max_m))
            return self.delta_z_m

        alpha = self.cfg.delta_z_lpf_alpha
        if mode == "thrust_residual" and thrust_z_n is not None and acc_z_mps2 is not None:
            # Estimate downward cable load per UAV from vertical force balance:
            # m * a_z = F_thrust_z - m * g - F_load_z  =>  F_load_z = F_thrust_z - m * (g + a_z)
            tz = np.asarray(thrust_z_n, dtype=np.float64)
            az = np.asarray(acc_z_mps2, dtype=np.float64)
            f_load = float(np.mean(tz - self.cfg.uav_mass_kg * (GRAVITY + az)))
            f_load = max(0.0, f_load)
            self._load_force_lpf = (1.0 - alpha) * self._load_force_lpf + alpha * f_load
            raw_dz = self.cfg.delta_z_gain * (self._load_force_lpf / max(self.cfg.kp_z, 1e-6))
            self.delta_z_m = float(np.clip(raw_dz, 0.0, self.cfg.delta_z_max_m))
            return self.delta_z_m

        # Non-accumulating steady-state droop LPF fallback (gated by |vz| to reject climb lag)
        if z_cmd_mean is not None and z_actual_mean is not None:
            if abs(float(vz_actual_mean)) <= self.cfg.droop_max_vz_mps:
                droop = max(0.0, float(z_cmd_mean) - float(z_actual_mean))
                self._droop_lpf = (1.0 - alpha) * self._droop_lpf + alpha * droop
            raw_dz = self.cfg.delta_z_gain * self._droop_lpf
            self.delta_z_m = float(np.clip(raw_dz, 0.0, self.cfg.delta_z_max_m))
        return self.delta_z_m


class PhiCoopGuidance:
    """Stateful inference-time guidance engine hooked into SmolVLA's 10-step ODE loop."""

    def __init__(self, cfg: PhiCoopConfig, normalizer: ActionNormalizer):
        self.cfg = cfg
        self.normalizer = normalizer
        self.dz_estimator = ClosedLoopDeltaZEstimator(cfg)
        self._z_ref_chunk: np.ndarray | None = None
        self._descent_mask_chunk: np.ndarray | None = None

    def reset_episode(self) -> None:
        self.dz_estimator.reset()
        self._z_ref_chunk = None
        self._descent_mask_chunk = None

    def begin_chunk(self) -> None:
        """Reset per-chunk reference z_ref_base before the 10-step Euler ODE loop starts."""
        self._z_ref_chunk = None
        self._descent_mask_chunk = None

    def update_delta_z(
        self,
        dual_latched: bool,
        thrust_z_n: np.ndarray | None = None,
        acc_z_mps2: np.ndarray | None = None,
        z_cmd_mean: float | None = None,
        z_actual_mean: float | None = None,
        vz_actual_mean: float = 0.0,
    ) -> float:
        return self.dz_estimator.update(
            dual_latched=dual_latched,
            thrust_z_n=thrust_z_n,
            acc_z_mps2=acc_z_mps2,
            z_cmd_mean=z_cmd_mean,
            z_actual_mean=z_actual_mean,
            vz_actual_mean=vz_actual_mean,
        )

    def guide_step(
        self,
        x_t: np.ndarray,
        v_t: np.ndarray,
        t: float,
        dual_latched: bool,
    ) -> tuple[np.ndarray, float]:
        """Apply one O(H) physical-space-clipped Phi_coop guidance step to normalized x_t.

        Accepts x_t, v_t of shape (H, D_pad) (e.g., (50, 32) or (50, 8)).
        Modifies ONLY active position dims [:6]; latches [6:8] and padding [8:D_pad] are untouched.
        Returns `(x_t_guided, energy)`.
        """
        x_arr = np.asarray(x_t, dtype=np.float64).copy()
        v_arr = np.asarray(v_t, dtype=np.float64)

        # Skip early high-noise steps to avoid pushing samples off the learned flow manifold
        if float(t) > self.cfg.guidance_t_start + 1e-9:
            return x_arr, 0.0

        # Exact LeRobot clean estimate: A_hat = x_t - t * v_t
        a_hat_norm = clean_estimate_lerobot_flow(x_arr, v_arr, t)
        a_hat_phys = self.normalizer.unnormalize(a_hat_norm)  # (H, 8)

        # Freeze self-referential z_ref_base and oracle-free descent mask on first active step
        z_bar = 0.5 * (a_hat_phys[:, 2] + a_hat_phys[:, 5])
        if self._z_ref_chunk is None:
            self._z_ref_chunk = z_bar.copy()
            self._descent_mask_chunk = compute_descent_mask(
                self._z_ref_chunk,
                lookahead=self.cfg.descent_lookahead_steps,
                slope_thresh_m=self.cfg.descent_slope_thresh_m,
                z_low_m=self.cfg.descent_z_low_m,
            )

        energy, grad_phys = compute_phi_coop_and_grad(
            A_phys=a_hat_phys,
            z_ref=self._z_ref_chunk,
            delta_z=self.dz_estimator.delta_z_m,
            cfg=self.cfg,
            dual_latched=dual_latched,
            descent_mask=self._descent_mask_chunk,
        )

        # Denoising-time scaling + physical-space clipping BEFORE dividing by sigma[:6]
        t_scale = (1.0 - float(t)) if self.cfg.ramp_by_one_minus_t else 1.0
        step_phys = -np.clip(self.cfg.eta * t_scale * grad_phys, -self.cfg.max_step_m, self.cfg.max_step_m)
        step_norm = self.normalizer.phys_delta_to_norm_delta(step_phys)

        x_arr[:, :6] = x_arr[:, :6] + step_norm
        return x_arr, energy
