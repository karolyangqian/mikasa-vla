"""Phase 1 Hard Gate: 10/10 Privileged Expert on Tier A + Tier B stress + OpenCV baseline."""

import numpy as np

from mikasa_vla.envs.coop_env import (
    CoopEnvConfig,
    CoopTransportEnv,
    ScenarioSpec,
    load_scenario_matrix,
)
from mikasa_vla.policies.opencv_policy import OpenCVPolicy
from mikasa_vla.policies.privileged_expert import PrivilegedExpertPolicy


def _run_episode(env: CoopTransportEnv, policy, scenario: ScenarioSpec) -> dict:
    obs, info = env.reset(options={"scenario": scenario})
    policy.reset()
    done = False
    while not done:
        act = policy.act(obs, info)
        obs, _, term, trunc, info = env.step(act)
        done = term or trunc
    return info["episode_metrics"]


def test_expert_10_of_10_tier_a_gate():
    """Hard Gate: Privileged expert must place beam in 10/10 diverse Tier A scenarios."""
    tier_a = load_scenario_matrix(tier="A")
    # Pick 10 scenarios spanning all 3 masses (0.2, 0.4, 0.6 kg) and both pads (blue, red)
    selected = [tier_a[i] for i in (0, 1, 10, 11, 20, 21, 30, 31, 40, 51)]
    assert len(selected) == 10

    cfg = CoopEnvConfig(render_images=False, enable_proprio_noise=True, use_integral_compensator=True)
    env = CoopTransportEnv(cfg)
    policy = PrivilegedExpertPolicy()
    try:
        failures = []
        for sc in selected:
            m = _run_episode(env, policy, sc)
            if m["success"] != 1:
                failures.append((sc.condition, sc.seed, m))
            assert np.isfinite(m["sep_err_rms_cm"])
            assert np.isfinite(m["tilt_max_deg"])
            assert np.isfinite(m["tension_imb_pct"])
            assert np.isfinite(m["sag_rms_cm"])
        assert not failures, f"Expert failed {len(failures)}/10 Tier A seeds: {failures}"
    finally:
        env.close()


def test_expert_tier_b_1kg_and_mid_flight_switch():
    """Verify expert succeeds on OOD 1.0 kg load AND dynamic post-latch pad switch."""
    cfg = CoopEnvConfig(render_images=False, enable_proprio_noise=True, use_integral_compensator=True)
    env = CoopTransportEnv(cfg)
    policy = PrivilegedExpertPolicy()
    try:
        sc_1kg = ScenarioSpec(mass_kg=1.0, target_pad="red", seed=2000, offset_lat_m=0.10, offset_yaw_deg=-8.0)
        m_1kg = _run_episode(env, policy, sc_1kg)
        assert m_1kg["success"] == 1, f"Expert failed 1.0 kg carry: {m_1kg}"

        sc_sw = ScenarioSpec(
            mass_kg=0.4,
            target_pad="blue",
            seed=2001,
            offset_lat_m=-0.08,
            offset_yaw_deg=6.0,
            pad_switch=True,
            pad_switch_post_latch_s=2.5,
        )
        m_sw = _run_episode(env, policy, sc_sw)
        assert env.has_switched_pad, "Mid-flight pad switch never triggered!"
        assert env.current_target_pad == "red"
        assert m_sw["success"] == 1, f"Expert failed mid-flight pad switch: {m_sw}"
    finally:
        env.close()


def test_opencv_oblique_homography_and_closed_loop_rollout():
    """Verify OpenCV HSV + oblique ray-plane projection accuracy (< 4 cm) and closed-loop rollout."""
    cfg = CoopEnvConfig(render_images=True, enable_proprio_noise=True, use_integral_compensator=True)
    env = CoopTransportEnv(cfg)
    try:
        sc = ScenarioSpec(mass_kg=0.4, target_pad="red", seed=1003, offset_lat_m=0.14, offset_yaw_deg=11.0)
        obs, info = env.reset(options={"scenario": sc})
        cam_mats = env.get_camera_matrices("cam_top_oblique")
        policy = OpenCVPolicy(cam_mats)

        det = policy.estimate_scene_from_rgb(obs["cam_top_oblique"])
        priv = info["privileged"]
        for key, gt_key in [
            ("green", "beam_eyelet1"),
            ("magenta", "beam_eyelet2"),
            ("blue", "pad_blue"),
            ("red", "pad_red"),
        ]:
            assert det[key] is not None, f"OpenCV failed to detect {key} marker in cam_top_oblique!"
            err_cm = 100.0 * float(np.linalg.norm(det[key] - priv[gt_key][:2]))
            assert err_cm < 4.0, f"OpenCV projection error too large for {key}: {err_cm:.2f} cm"

        # Full closed-loop Classical-OpenCV rollout
        policy.reset()
        done = False
        while not done:
            act = policy.act(obs, info)
            obs, _, term, trunc, info = env.step(act)
            done = term or trunc
        m = info["episode_metrics"]
        assert m["success"] == 1, f"Classical-OpenCV failed closed-loop rollout: {m}"
    finally:
        env.close()
