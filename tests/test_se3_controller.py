"""Phase 1 SE(3) geometric tracking, integral sag cancellation, and hurdle exposure tests."""

import numpy as np

from mikasa_vla.envs.coop_env import CoopEnvConfig, CoopTransportEnv, ScenarioSpec
from mikasa_vla.policies.privileged_expert import PrivilegedExpertPolicy


def test_se3_hover_convergence_and_yaw_lock():
    cfg = CoopEnvConfig(render_images=False, enable_proprio_noise=False, use_integral_compensator=False)
    env = CoopTransportEnv(cfg)
    try:
        env.reset(options={"scenario": ScenarioSpec(mass_kg=0.4, target_pad="blue", seed=1000)})
        target = np.array([-0.80, -0.45, 1.00, -0.80, 0.45, 1.00, 0.0, 0.0], dtype=np.float32)
        for _ in range(30):  # 3.0 s
            obs, _, _, _, info = env.step(target)

        p1 = info["privileged"]["uav1_pos"]
        p2 = info["privileged"]["uav2_pos"]
        err1 = float(np.linalg.norm(p1 - target[0:3]))
        err2 = float(np.linalg.norm(p2 - target[3:6]))
        yaw1 = abs(float(obs["state"][8]))
        yaw2 = abs(float(obs["state"][17]))
        assert err1 < 0.02, f"UAV1 hover error too high: {err1:.4f} m"
        assert err2 < 0.02, f"UAV2 hover error too high: {err2:.4f} m"
        assert yaw1 < 0.05 and yaw2 < 0.05, f"Yaw drifted: yaw1={yaw1:.3f}, yaw2={yaw2:.3f}"
    finally:
        env.close()


def test_integral_vs_pd_sag_and_hurdle_discrimination():
    """Verify PD-only sags substantially at 0.6 kg and hits the hurdle, while integral clears it."""
    sc = ScenarioSpec(mass_kg=0.6, target_pad="blue", seed=1000, offset_lat_m=0.0, offset_yaw_deg=0.0)

    def eval_with_integral(use_int: bool):
        cfg = CoopEnvConfig(render_images=False, enable_proprio_noise=False, use_integral_compensator=use_int)
        env = CoopTransportEnv(cfg)
        policy = PrivilegedExpertPolicy()
        try:
            obs, info = env.reset(options={"scenario": sc})
            policy.reset()
            done = False
            while not done:
                act = policy.act(obs, info)
                obs, _, term, trunc, info = env.step(act)
                done = term or trunc
            return info["episode_metrics"]
        finally:
            env.close()

    m_int = eval_with_integral(True)
    m_pd = eval_with_integral(False)

    assert m_int["success"] == 1, f"Integral controller failed 0.6 kg carry: {m_int}"
    assert not m_int["hurdle_collision"], "Integral controller should clear hurdle cleanly!"
    assert m_int["sag_rms_cm"] < 6.0, f"Integral sag unexpectedly large: {m_int['sag_rms_cm']:.2f} cm"

    # PD-only at 0.6 kg MUST exhibit strong sag (> 14 cm) and clip the hurdle
    assert m_pd["sag_rms_cm"] > 14.0, f"PD-only sag too small to expose Phi_coop: {m_pd['sag_rms_cm']:.2f} cm"
    assert m_pd["hurdle_collision"], (
        f"PD-only at 0.6 kg did not clip hurdle (sag={m_pd['sag_rms_cm']:.1f} cm); "
        "adjust hurdle height or cruise altitude so sag physically drives failure!"
    )
