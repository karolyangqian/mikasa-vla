"""Bias-free paired statistics for MIKASA-VLA (Wilson 95% CI, McNemar, 10k Paired Bootstrap).

Implements v2 audit rules:
- Carry metrics (`sep_err_rms_cm`, `tilt_max_deg`, `tension_imb_pct`, `sag_rms_cm`) are
  aggregated across ALL `dual_latched == 1` episodes (eliminating survivor bias!).
- End-of-episode metrics (`placement_err_cm`, `completion_time_s`) are aggregated across
  `success == 1` episodes with explicit paired count `n_both_success` reported.
"""

from __future__ import annotations

from typing import Any
import numpy as np
import pandas as pd
from scipy.stats import binomtest, chi2


def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float, float]:
    """Return `(rate_pct, lo_pct, hi_pct)` Wilson score 95% CI."""
    if n <= 0:
        return float("nan"), float("nan"), float("nan")
    p = k / n
    denom = 1.0 + (z * z) / n
    center = (p + (z * z) / (2.0 * n)) / denom
    half = (z / denom) * np.sqrt((p * (1.0 - p)) / n + (z * z) / (4.0 * n * n))
    lo = max(0.0, center - half)
    hi = min(1.0, center + half)
    return 100.0 * p, 100.0 * lo, 100.0 * hi


def mcnemar_test(success_a: np.ndarray, success_b: np.ndarray) -> dict[str, Any]:
    """Paired McNemar test on binary success arrays (exact binomial if b + c < 25)."""
    a = np.asarray(success_a, dtype=int)
    b_arr = np.asarray(success_b, dtype=int)
    assert len(a) == len(b_arr) and len(a) > 0

    b = int(np.sum((a == 1) & (b_arr == 0)))  # A succeeds, B fails
    c = int(np.sum((a == 0) & (b_arr == 1)))  # A fails, B succeeds
    n_disc = b + c

    if n_disc == 0:
        p_val = 1.0
        method = "exact_zero_discordant"
    elif n_disc < 25:
        p_val = float(binomtest(min(b, c), n=n_disc, p=0.5, alternative="two-sided").pvalue)
        method = "exact_binomial"
    else:
        # Edwards continuity-corrected chi-square
        stat = ((abs(b - c) - 1.0) ** 2) / n_disc
        p_val = float(1.0 - chi2.cdf(stat, df=1))
        method = "chi2_continuity"

    delta_sr_pp = 100.0 * float(np.mean(a) - np.mean(b_arr))
    return {
        "n_pairs": len(a),
        "b_a_only": b,
        "c_b_only": c,
        "delta_sr_pp": delta_sr_pp,
        "p_value": p_val,
        "test_type": method,
    }


def paired_bootstrap_ci(
    vals_a: np.ndarray,
    vals_b: np.ndarray,
    n_resamples: int = 10_000,
    seed: int = 42,
) -> dict[str, float]:
    """Paired bootstrap 95% CI for mean(A - B) over valid finite pairs."""
    a = np.asarray(vals_a, dtype=np.float64)
    b = np.asarray(vals_b, dtype=np.float64)
    valid = np.isfinite(a) & np.isfinite(b)
    diffs = a[valid] - b[valid]
    n = len(diffs)
    if n == 0:
        return {"n_pairs": 0, "delta_mean": float("nan"), "ci_lo": float("nan"), "ci_hi": float("nan")}
    if n == 1:
        d0 = float(diffs[0])
        return {"n_pairs": 1, "delta_mean": d0, "ci_lo": d0, "ci_hi": d0}

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_resamples, n))
    boot_means = diffs[idx].mean(axis=1)
    lo, hi = np.percentile(boot_means, [2.5, 97.5])
    return {
        "n_pairs": int(n),
        "delta_mean": float(np.mean(diffs)),
        "ci_lo": float(lo),
        "ci_hi": float(hi),
    }


def summarize_method_df(df: pd.DataFrame) -> dict[str, Any]:
    """Compute Table T1 summary row for a single method's rollouts (bias-free populations)."""
    n_total = len(df)
    k_succ = int(df["success"].sum())
    sr, sr_lo, sr_hi = wilson_ci(k_succ, n_total)

    df_succ = df[df["success"] == 1]
    df_carry = df[df["dual_latched"] == 1]

    def _ms(series: pd.Series) -> tuple[float, float]:
        s = series.dropna()
        if len(s) == 0:
            return float("nan"), float("nan")
        return float(s.mean()), float(s.std(ddof=1) if len(s) > 1 else 0.0)

    place_m, place_s = _ms(df_succ["placement_err_cm"])
    time_m, time_s = _ms(df_succ["completion_time_s"])
    sep_m, sep_s = _ms(df_carry["sep_err_rms_cm"])
    tilt_m, tilt_s = _ms(df_carry["tilt_max_deg"])
    imb_m, imb_s = _ms(df_carry["tension_imb_pct"])
    sag_m, sag_s = _ms(df_carry["sag_rms_cm"])
    comp_m, comp_s = _ms(df["compute_ms_mean"])
    guid_m, _ = _ms(df["guidance_ms_mean"]) if "guidance_ms_mean" in df.columns else (0.0, 0.0)

    failure_counts = df[df["success"] == 0]["failure_mode"].value_counts().to_dict()

    return {
        "n_total": n_total,
        "n_success": k_succ,
        "n_dual_latched": int(len(df_carry)),
        "sr_pct": sr,
        "sr_ci_lo": sr_lo,
        "sr_ci_hi": sr_hi,
        "placement_mean_cm": place_m,
        "placement_std_cm": place_s,
        "sep_mean_cm": sep_m,
        "sep_std_cm": sep_s,
        "tilt_mean_deg": tilt_m,
        "tilt_std_deg": tilt_s,
        "tension_imb_mean_pct": imb_m,
        "tension_imb_std_pct": imb_s,
        "sag_mean_cm": sag_m,
        "sag_std_cm": sag_s,
        "time_mean_s": time_m,
        "time_std_s": time_s,
        "compute_mean_ms": comp_m,
        "compute_std_ms": comp_s,
        "guidance_mean_ms": guid_m,
        "failure_counts": failure_counts,
    }


def paired_comparison_summary(
    df_a: pd.DataFrame,
    df_b: pd.DataFrame,
    n_resamples: int = 10_000,
    seed: int = 42,
) -> dict[str, Any]:
    """Compute paired Table T1b/T2 comparison (A - B) aligned strictly by `(condition, seed)`."""
    merged = pd.merge(
        df_a,
        df_b,
        on=["condition", "seed"],
        suffixes=("_a", "_b"),
        how="inner",
    )
    assert len(merged) > 0, "No shared (condition, seed) pairs between A and B!"

    mc = mcnemar_test(merged["success_a"].to_numpy(), merged["success_b"].to_numpy())

    # Carry metrics paired over all episodes where BOTH achieved dual-latch (avoids survivor bias)
    both_carry = merged[(merged["dual_latched_a"] == 1) & (merged["dual_latched_b"] == 1)]
    # End-of-episode placement paired over episodes where BOTH succeeded
    both_succ = merged[(merged["success_a"] == 1) & (merged["success_b"] == 1)]

    return {
        "n_paired_total": int(len(merged)),
        "n_both_carry": int(len(both_carry)),
        "n_both_success": int(len(both_succ)),
        "mcnemar": mc,
        "delta_placement_cm": paired_bootstrap_ci(
            both_succ["placement_err_cm_a"].to_numpy(),
            both_succ["placement_err_cm_b"].to_numpy(),
            n_resamples=n_resamples,
            seed=seed,
        ),
        "delta_sep_cm": paired_bootstrap_ci(
            both_carry["sep_err_rms_cm_a"].to_numpy(),
            both_carry["sep_err_rms_cm_b"].to_numpy(),
            n_resamples=n_resamples,
            seed=seed + 1,
        ),
        "delta_tilt_deg": paired_bootstrap_ci(
            both_carry["tilt_max_deg_a"].to_numpy(),
            both_carry["tilt_max_deg_b"].to_numpy(),
            n_resamples=n_resamples,
            seed=seed + 2,
        ),
        "delta_sag_cm": paired_bootstrap_ci(
            both_carry["sag_rms_cm_a"].to_numpy(),
            both_carry["sag_rms_cm_b"].to_numpy(),
            n_resamples=n_resamples,
            seed=seed + 3,
        ),
    }
