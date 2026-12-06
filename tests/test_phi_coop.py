"""Phase 3 mathematical & closed-loop MuJoCo tests for Phi_coop guidance."""

import numpy as np

from mikasa_vla.envs.coop_env import CoopEnvConfig, CoopTransportEnv, ScenarioSpec
from mikasa_vla.guidance.phi_coop import (
    ActionNormalizer,
    ClosedLoopDeltaZEstimator,
    PhiCoopConfig,
    PhiCoopGuidance,
    clean_estimate_lerobot_flow,
    compute_descent_mask,
    compute_phi_coop_and_grad,
)
from mikasa_vla.policies.privileged_expert import PrivilegedExpertPolicy
from mikasa_vla.policies.smolvla_policy import guided_euler_sample


def test_lipschitz_bound_and_contraction_margin():
    """Verify corrected spectral bound L_Phi = max(0.5*lam_z, 2*lam_lev + 2*lam_sep)."""
    cfg = PhiCoopConfig(lambda_z=6.0, lambda_sep=2.0, lambda_lev=2.0, eta=0.10)
    assert np.isclose(cfg.lipschitz_constant(), 8.0, atol=1e-12)
    assert np.isclose(cfg.stability_margin(), 2.50, atol=1e-12)

    # Collective z mode dominates when 0.5*lambda_z > 2*lambda_lev + 2*lambda_sep
    cfg_z = PhiCoopConfig(lambda_z=20.0, lambda_sep=1.0, lambda_lev=1.0, eta=0.10)
    assert np.isclose(cfg_z.lipschitz_constant(), 10.0, atol=1e-12)
    assert np.isclose(cfg_z.stability_margin(), 2.0, atol=1e-12)


def test_lerobot_flow_matching_clean_estimate_identity():
    """Verify A_hat = x_t - t * v_t recovers exact A (and old v1 formula recovers pure noise)."""
    rng = np.random.default_rng(0)
    A = rng.normal(0.0, 1.0, size=(50, 32))
    noise = rng.normal(0.0, 1.0, size=(50, 32))
    u_t = noise - A  # LeRobot modeling_smolvla.py target velocity

    for t in (0.1, 0.3, 0.5, 0.8, 1.0):
        x_t = t * noise + (1.0 - t) * A
        a_hat = clean_estimate_lerobot_flow(x_t, u_t, t)
        assert np.allclose(a_hat, A, atol=1e-12), f"Clean estimate failed at t={t}"

        # Confirm why v1 formula was broken (algebraically equals pure Gaussian noise!)
        v1_buggy = x_t + (1.0 - t) * u_t
        assert np.allclose(v1_buggy, noise, atol=1e-12)


def test_phi_coop_analytic_gradient_matches_finite_differences():
    """Verify O(H) analytic gradient matches central finite differences to 1e-5."""
    rng = np.random.default_rng(123)
    H = 12
    A = rng.uniform(-0.5, 1.2, size=(H, 8))
    A[:, 2] = rng.uniform(0.65, 1.05, size=H)
    A[:, 5] = rng.uniform(0.65, 1.05, size=H)
    z_ref = np.full(H, 0.90)
    descent_mask = np.array([1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0], dtype=np.float64)
    cfg = PhiCoopConfig(lambda_z=2.5, lambda_sep=1.8, lambda_lev=2.2, phase_gating=True)

    _, grad_analytic = compute_phi_coop_and_grad(
        A_phys=A, z_ref=z_ref, delta_z=0.18, cfg=cfg, dual_latched=True, descent_mask=descent_mask
    )

    eps = 1e-6
    grad_num = np.zeros((H, 6), dtype=np.float64)
    for t in range(H):
        for j in range(6):
            A_plus = A.copy()
            A_minus = A.copy()
            A_plus[t, j] += eps
            A_minus[t, j] -= eps
            e_p, _ = compute_phi_coop_and_grad(A_plus, z_ref, 0.18, cfg, True, descent_mask)
            e_m, _ = compute_phi_coop_and_grad(A_minus, z_ref, 0.18, cfg, True, descent_mask)
            grad_num[t, j] = (e_p - e_m) / (2.0 * eps)

    assert np.allclose(grad_analytic, grad_num, atol=1e-5), (
        f"Max grad diff: {np.max(np.abs(grad_analytic - grad_num)):.2e}"
    )


def test_singularity_safe_coincident_uavs_and_padding_invariance():
    """Verify zero NaNs when p1 == p2, exact [6:32] invariance, and physical-space clipping."""
    std = np.array([0.80, 0.80, 0.20, 0.80, 0.80, 0.20, 0.50, 0.50], dtype=np.float64)
    norm = ActionNormalizer(mode="MEAN_STD", mean=np.zeros(8), std=std, action_dim=8)
    cfg = PhiCoopConfig(lambda_z=5.0, lambda_sep=5.0, lambda_lev=5.0, eta=0.5, max_step_m=0.04)
    guid = PhiCoopGuidance(cfg, norm)
    guid.begin_chunk()
    guid.dz_estimator.delta_z_m = 0.25

    # Construct padded (50, 32) tensor where p1 == p2 identically
    x_t = np.zeros((50, 32), dtype=np.float64)
    x_t[:, 6:32] = np.linspace(-2.0, 2.0, 26)[None, :]
    v_t = np.zeros((50, 32), dtype=np.float64)

    x_guided, energy = guid.guide_step(x_t, v_t, t=0.5, dual_latched=True)
    assert np.isfinite(energy)
    assert np.all(np.isfinite(x_guided))

    # Latches [6:8] and padding [8:32] MUST be bit-for-bit untouched
    assert np.array_equal(x_guided[:, 6:32], x_t[:, 6:32])

    # Physical displacement per step must respect max_step_m along EVERY axis despite 16x sigma^2 ratio
    delta_phys = (x_guided[:, :6] - x_t[:, :6]) * std[:6]
    assert np.max(np.abs(delta_phys)) <= cfg.max_step_m + 1e-9


def test_guided_euler_sample_fixes_sag_sep_tilt_and_respects_descent():
    """Synthetic flow-matching chunk test verifying sag, separation, tilt & oracle-free descent gate."""
    H = 50
    std = np.array([0.7, 0.6, 0.25, 0.7, 0.6, 0.25, 0.5, 0.5], dtype=np.float64)
    mean = np.array([0.0, -0.45, 0.80, 0.0, 0.45, 0.80, 0.5, 0.5], dtype=np.float64)
    norm = ActionNormalizer(mode="MEAN_STD", mean=mean, std=std, action_dim=8)

    # Flawed unguided chunk: cruising at z=0.90 for t=0..34, then descending 0.90->0.50 for t=35..49,
    # with narrow separation (0.70 m instead of 0.90 m) and 14 cm tilt (z1 = z - 0.07, z2 = z + 0.07)
    A_bad_phys = np.zeros((H, 8), dtype=np.float64)
    z_prof = np.concatenate([np.full(35, 0.90), np.linspace(0.90, 0.50, 15)])
    A_bad_phys[:, 1] = -0.35  # sep = 0.70 m (error = 20 cm)
    A_bad_phys[:, 4] = +0.35
    A_bad_phys[:, 2] = z_prof - 0.07
    A_bad_phys[:, 5] = z_prof + 0.07
    A_bad_phys[:, 6:8] = 1.0

    A_bad_norm = np.zeros((H, 32), dtype=np.float64)
    A_bad_norm[:, :8] = (A_bad_phys - mean) / std

    rng = np.random.default_rng(7)
    noise = rng.normal(0.0, 1.0, size=(H, 32))
    # Constant true flow vector field generating A_bad_norm
    def denoise_fn(x_t, t):
        return noise - A_bad_norm

    cfg = PhiCoopConfig(lambda_z=6.0, lambda_sep=2.5, lambda_lev=2.5, eta=0.10, max_step_m=0.05)
    assert cfg.stability_margin() > 1.0
    guid = PhiCoopGuidance(cfg, norm)
    guid.dz_estimator.delta_z_m = 0.20  # 20 cm payload sag to compensate

    x_out, _ = guided_euler_sample(denoise_fn, noise, num_steps=10, guidance=guid, dual_latched=True)
    A_out_phys = norm.unnormalize(x_out)

    # Check executed cruising prefix [0:10] (weight=1.0): sag lifted, separation pulled to 0.90 m, tilt crushed
    z_bar_cruise = 0.5 * (A_out_phys[:10, 2] + A_out_phys[:10, 5])
    sep_cruise = np.linalg.norm(A_out_phys[:10, 0:3] - A_out_phys[:10, 3:6], axis=1)
    tilt_cruise = np.abs(A_out_phys[:10, 2] - A_out_phys[:10, 5])

    assert np.mean(z_bar_cruise) > 1.06, f"Expected cruise altitude boosted toward 1.10 m, got {np.mean(z_bar_cruise):.3f}"
    assert np.mean(np.abs(sep_cruise - 0.90)) < 0.03, f"Separation not corrected: {np.mean(sep_cruise):.3f}"
    assert np.mean(tilt_cruise) < 0.02, f"Level tilt not corrected: {np.mean(tilt_cruise):.3f}"

    # Check descending tail [40:50]: oracle-free descent gate MUST NOT lift final landing height
    z_bar_land = 0.5 * (A_out_phys[42:, 2] + A_out_phys[42:, 5])
    assert np.allclose(z_bar_land, z_prof[42:], atol=0.02), "Sag term interfered with landing descent!"


def test_delta_z_estimator_converges_and_never_diverges():
    """Verify both thrust_residual and droop_lpf modes converge to exact PD sag and stay bounded."""
    m_obj = 1.0
    kp_z = 14.0
    true_sag = (m_obj * 9.81) / (2.0 * kp_z)  # ~0.350 m

    for mode in ("thrust_residual", "droop_lpf"):
        cfg = PhiCoopConfig(delta_z_mode=mode, kp_z=kp_z, uav_mass_kg=0.80, delta_z_max_m=0.45)
        est = ClosedLoopDeltaZEstimator(cfg)
        for _ in range(100):
            # At steady hover under 1.0 kg load, each UAV thrusts (0.80 + 0.50)*g and droops by true_sag
            dz = est.update(
                dual_latched=True,
                thrust_z_n=np.array([1.30 * 9.81, 1.30 * 9.81]),
                acc_z_mps2=np.array([0.0, 0.0]),
                z_cmd_mean=0.90 + est.delta_z_m,
                z_actual_mean=0.90 + est.delta_z_m - true_sag,
                vz_actual_mean=0.0,
            )
        assert abs(dz - true_sag) < 0.01, f"Mode {mode} failed to converge: dz={dz:.3f} vs {true_sag:.3f}"
        # Unlatching resets Delta-z immediately to 0
        assert est.update(dual_latched=False) == 0.0


def test_closed_loop_mujoco_phi_coop_rescues_pd_only_over_hurdle():
    """LIVE MUJOCO PROOF: Without inner-loop integral control (PD-only), 0.6 kg slams into the hurdle;
    applying Phi_coop closed-loop guidance (zero mass oracle!) rescues it to clean placement SR=1!"""
    sc = ScenarioSpec(mass_kg=0.6, target_pad="blue", seed=1000, offset_lat_m=0.08, offset_yaw_deg=-6.0)
    cfg_env = CoopEnvConfig(render_images=False, enable_proprio_noise=False, use_integral_compensator=False)
    env = CoopTransportEnv(cfg_env)
    expert = PrivilegedExpertPolicy()

    std = np.array([0.75, 0.55, 0.20, 0.75, 0.55, 0.20, 0.50, 0.50], dtype=np.float64)
    mean = np.array([0.0, -0.45, 0.75, 0.0, 0.45, 0.75, 0.5, 0.5], dtype=np.float64)
    norm = ActionNormalizer(mode="MEAN_STD", mean=mean, std=std, action_dim=8)
    phi_cfg = PhiCoopConfig(
        lambda_z=4.0,
        lambda_sep=2.0,
        lambda_lev=2.0,
        eta=0.10,
        max_step_m=0.06,
        delta_z_mode="thrust_residual",
        delta_z_lpf_alpha=0.35,
    )
    guid = PhiCoopGuidance(phi_cfg, norm)

    try:
        obs, info = env.reset(options={"scenario": sc})
        expert.reset()
        guid.reset_episode()
        done = False
        while not done:
            state = obs["state"]
            dual_latched = bool(state[18] > 0.5 and state[19] > 0.5)
            telem = obs["telemetry"]
            guid.update_delta_z(
                dual_latched=dual_latched,
                thrust_z_n=telem["thrust_z_n"],
                acc_z_mps2=telem["acc_z_mps2"],
            )

            # Unguided base action (simulating V-Naive outputting expert geometric waypoint)
            a_base = expert.act(obs, info).astype(np.float64)
            # Construct constant 10-step chunk around current phase action and run guided Euler flow
            chunk_phys = np.tile(a_base, (10, 1))
            chunk_norm = (chunk_phys - mean) / std
            noise = np.zeros_like(chunk_norm)

            def mock_denoise(x_t, t):
                return noise - chunk_norm

            # Only suppress sag boost during actual placement descent (emulating chunk descent profile)
            if expert.planner.phase in ("DESCEND_PLACE", "SETTLE_PLACE", "RELEASE"):
                chunk_phys[:, 2] = np.linspace(a_base[2], max(0.45, a_base[2] - 0.15), 10)
                chunk_phys[:, 5] = chunk_phys[:, 2]
                chunk_norm = (chunk_phys - mean) / std

            x_guided, _ = guided_euler_sample(mock_denoise, noise, num_steps=10, guidance=guid, dual_latched=dual_latched)
            a_guided = norm.unnormalize(x_guided)[0].astype(np.float32)
            a_guided[6:8] = a_base[6:8]

            obs, _, term, trunc, info = env.step(a_guided)
            done = term or trunc

        m = info["episode_metrics"]
        assert not m["hurdle_collision"], f"Phi_coop failed to clear hurdle at 0.6 kg PD-only: {m}"
        assert m["success"] == 1, f"Phi_coop closed-loop rescue failed: {m}"
    finally:
        env.close()
