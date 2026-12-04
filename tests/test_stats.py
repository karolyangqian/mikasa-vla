"""Phase 3 tests for Wilson 95% CI, McNemar test, paired bootstrap, and survivor-bias-free summaries."""

import numpy as np
import pandas as pd

from mikasa_vla.eval.stats import (
    mcnemar_test,
    paired_bootstrap_ci,
    paired_comparison_summary,
    summarize_method_df,
    wilson_ci,
)


def test_wilson_ci_bounds():
    sr, lo, hi = wilson_ci(30, 60)
    assert np.isclose(sr, 50.0)
    assert 35.0 < lo < 50.0 < hi < 65.0

    sr0, lo0, hi0 = wilson_ci(0, 10)
    assert sr0 == 0.0 and lo0 == 0.0 and hi0 > 0.0

    sr1, lo1, hi1 = wilson_ci(60, 60)
    assert np.isclose(sr1, 100.0) and np.isclose(hi1, 100.0) and lo1 > 90.0


def test_mcnemar_exact_and_asymptotic():
    # Exact binomial case (b + c = 12 < 25): A beats B 11 to 1 -> p < 0.01
    a = np.array([1] * 20 + [1] * 11 + [0] * 1 + [0] * 28)
    b = np.array([1] * 20 + [0] * 11 + [1] * 1 + [0] * 28)
    res = mcnemar_test(a, b)
    assert res["test_type"] == "exact_binomial"
    assert res["b_a_only"] == 11 and res["c_b_only"] == 1
    assert res["p_value"] < 0.01

    # Asymptotic continuity-corrected chi2 case (b + c = 30 >= 25)
    a2 = np.array([1] * 25 + [1] * 26 + [0] * 4 + [0] * 5)
    b2 = np.array([1] * 25 + [0] * 26 + [1] * 4 + [0] * 5)
    res2 = mcnemar_test(a2, b2)
    assert res2["test_type"] == "chi2_continuity"
    assert res2["p_value"] < 0.001


def test_paired_bootstrap_and_survivor_bias_fix():
    # Build synthetic paired Tier A logs where V-Naive fails 5/10 episodes with huge sag (25 cm),
    # while V-Guided succeeds 10/10 with low sag (4 cm).
    rows_g, rows_n = [], []
    for seed in range(1000, 1010):
        naive_ok = int(seed < 1005)
        rows_g.append(
            {
                "method": "V-Guided",
                "condition": "A_m0.6_blue",
                "seed": seed,
                "dual_latched": 1,
                "success": 1,
                "failure_mode": "none",
                "placement_err_cm": 5.0,
                "sep_err_rms_cm": 2.0,
                "tilt_max_deg": 2.5,
                "tension_imb_pct": 4.0,
                "sag_rms_cm": 4.0,
                "completion_time_s": 15.0,
                "compute_ms_mean": 45.0,
                "guidance_ms_mean": 0.4,
            }
        )
        rows_n.append(
            {
                "method": "V-Naive",
                "condition": "A_m0.6_blue",
                "seed": seed,
                "dual_latched": 1,
                "success": naive_ok,
                "failure_mode": "none" if naive_ok else "hurdle_collision",
                "placement_err_cm": 6.0 if naive_ok else 95.0,
                "sep_err_rms_cm": 5.0 if naive_ok else 12.0,
                "tilt_max_deg": 4.0 if naive_ok else 14.0,
                "tension_imb_pct": 8.0 if naive_ok else 22.0,
                "sag_rms_cm": 10.0 if naive_ok else 25.0,
                "completion_time_s": 15.5 if naive_ok else np.nan,
                "compute_ms_mean": 44.5,
                "guidance_ms_mean": 0.0,
            }
        )

    df_g = pd.DataFrame(rows_g)
    df_n = pd.DataFrame(rows_n)

    sum_n = summarize_method_df(df_n)
    # Survivor-bias check: carry sag MUST average across ALL 10 dual-latched episodes = (5*10 + 5*25)/10 = 17.5 cm!
    assert sum_n["n_dual_latched"] == 10
    assert sum_n["n_success"] == 5
    assert np.isclose(sum_n["sag_mean_cm"], 17.5), f"Survivor bias crept in: {sum_n['sag_mean_cm']}"
    assert np.isclose(sum_n["placement_mean_cm"], 6.0)  # placement uses successes only

    comp = paired_comparison_summary(df_g, df_n, n_resamples=2000)
    assert comp["n_both_carry"] == 10
    assert comp["n_both_success"] == 5
    assert comp["delta_sag_cm"]["ci_hi"] < 0.0  # V-Guided significantly reduces sag across all 10 carry pairs!
