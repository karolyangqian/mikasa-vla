"""physics, TWR, tendon latch, hysteresis, and scenario integrity tests."""

import numpy as np
import pytest

from mikasa_vla.envs.coop_env import (
    CoopEnvConfig,
    CoopTransportEnv,
    ScenarioSpec,
    load_scenario_matrix,
)


def test_airframe_mass_and_twr_at_1kg():
    env = CoopTransportEnv(CoopEnvConfig(render_images=False))
    try:
        m1 = float(env.model.body_mass[env.uav1_body_id])
        m2 = float(env.model.body_mass[env.uav2_body_id])
        assert np.isclose(m1, 0.80, atol=0.01), f"Unexpected UAV1 mass: {m1}"
        assert np.isclose(m2, 0.80, atol=0.01), f"Unexpected UAV2 mass: {m2}"

        max_thrust_total = float(np.sum(env.model.actuator_ctrlrange[:, 1]))
        assert np.isclose(max_thrust_total, 48.0, atol=0.1)

        # Verify TWR >= 1.5 at 1.0 kg payload (expected ~1.88)
        total_weight_1kg = (m1 + m2 + 1.0) * 9.81
        twr_1kg = max_thrust_total / total_weight_1kg
        assert twr_1kg >= 1.80, f"TWR too low at 1.0 kg: {twr_1kg:.3f}"
    finally:
        env.close()


def test_scenario_matrix_structure_and_disjoint_seeds():
    tier_a = load_scenario_matrix(tier="A")
    tier_a_abl = load_scenario_matrix(tier="A", ablation_subset=True)
    tier_b = load_scenario_matrix(tier="B")

    assert len(tier_a) == 60
    assert len(tier_a_abl) == 30
    assert len(tier_b) == 60  # 6 stress conditions x 10 seeds

    # Verify strict disjointness from training seeds 0..499
    train_seeds = set(range(500))
    a_seeds = {s.seed for s in tier_a}
    b_seeds = {s.seed for s in tier_b}
    assert a_seeds.isdisjoint(train_seeds)
    assert b_seeds.isdisjoint(train_seeds)
    assert a_seeds.isdisjoint(b_seeds)


def test_direct_tendon_latch_no_snap_and_schmitt_hysteresis():
    cfg = CoopEnvConfig(render_images=False, enable_proprio_noise=False, use_integral_compensator=True)
    env = CoopTransportEnv(cfg)
    try:
        obs, info = env.reset(options={"scenario": ScenarioSpec(mass_kg=0.4, target_pad="blue", seed=1000)})
        assert env.model.tendon_stiffness[env.tendon_ids[0]] == 0.0
        assert env.model.tendon_stiffness[env.tendon_ids[1]] == 0.0

        # Move both UAVs smoothly directly above the beam eyelets at latch height
        e1 = info["privileged"]["beam_eyelet1"]
        e2 = info["privileged"]["beam_eyelet2"]
        for _ in range(30):
            act = np.array([e1[0], e1[1], 0.495, e2[0], e2[1], 0.495, 1.0, 1.0], dtype=np.float32)
            obs, _, _, _, info = env.step(act)

        assert env.latched == [True, True], f"Expected dual latch, got {env.latched}"
        # Zero snapping check: beam vertical velocity right after latch must stay gentle
        beam_vz = abs(float(env.data.qvel[env.beam_jnt_qvel + 2]))
        assert beam_vz < 0.5, f"Snapping detected on latch! beam_vz={beam_vz:.3f} m/s"

        # Single-step chatter below 0.30 MUST NOT release latch (2-step Schmitt hysteresis)
        act_chatter = np.array([e1[0], e1[1], 0.55, e2[0], e2[1], 0.55, 0.1, 0.1], dtype=np.float32)
        env.step(act_chatter)
        assert env.latched == [True, True], "1-step chatter prematurely unlatched beam!"

        # High latch command resets release counter
        act_hold = np.array([e1[0], e1[1], 0.55, e2[0], e2[1], 0.55, 0.9, 0.9], dtype=np.float32)
        env.step(act_hold)
        assert env.latched == [True, True]

        # 2 consecutive steps < 0.30 cleanly releases both latches
        env.step(act_chatter)
        env.step(act_chatter)
        assert env.latched == [False, False], "2-step low command failed to release latch!"
        assert env.model.tendon_stiffness[env.tendon_ids[0]] == 0.0

        # Reset must restore tendons to inactive and match deterministic start
        obs2, _ = env.reset(options={"scenario": ScenarioSpec(mass_kg=0.6, target_pad="red", seed=1001)})
        assert env.model.tendon_stiffness[env.tendon_ids[0]] == 0.0
        assert np.isclose(env.model.body_mass[env.beam_body_id], 0.6, atol=1e-6)
        assert obs2["state"].shape == (20,)
        assert np.all(np.isfinite(obs2["state"]))
    finally:
        env.close()


def test_lockstep_seed_determinism():
    cfg = CoopEnvConfig(render_images=False, enable_proprio_noise=True, use_integral_compensator=False)
    sc = ScenarioSpec(mass_kg=0.4, target_pad="red", seed=1002, offset_lat_m=0.12, offset_yaw_deg=-9.0)

    def run_once():
        env = CoopTransportEnv(cfg)
        try:
            obs, _ = env.reset(options={"scenario": sc})
            traj = [obs["state"].copy()]
            for k in range(15):
                act = np.array([-0.9 + 0.02 * k, -0.45, 0.85, -0.9 + 0.02 * k, 0.45, 0.85, 0.0, 0.0], dtype=np.float32)
                obs, _, _, _, _ = env.step(act)
                traj.append(obs["state"].copy())
            return np.stack(traj)
        finally:
            env.close()

    t1 = run_once()
    t2 = run_once()
    assert np.allclose(t1, t2, atol=1e-6), "Lockstep rollouts with identical seed diverged!"


def test_reset_preserves_requested_beam_pose():
    env = CoopTransportEnv(CoopEnvConfig(render_images=False))
    try:
        for y, yaw in [(0.2, 15), (-0.3, -25), (0, 0)]:
            scenario = ScenarioSpec(offset_lat_m=y, offset_yaw_deg=yaw)
            env.reset(options={"scenario": scenario})
            beam = env.data.body(env.beam_body_id)
            np.testing.assert_allclose(beam.xpos, [-0.8, y, 0.03], atol=1e-8)
            half = np.deg2rad(yaw) / 2
            np.testing.assert_allclose(beam.xquat, [np.cos(half), 0, 0, np.sin(half)], atol=1e-8)
    finally:
        env.close()
