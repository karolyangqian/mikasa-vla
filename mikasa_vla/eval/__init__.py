"""Unified evaluation runner, metrics aggregation, and bias-free paired statistics."""

from mikasa_vla.eval.stats import (
    mcnemar_test,
    paired_bootstrap_ci,
    paired_comparison_summary,
    summarize_method_df,
    wilson_ci,
)

__all__ = [
    "mcnemar_test",
    "paired_bootstrap_ci",
    "paired_comparison_summary",
    "summarize_method_df",
    "wilson_ci",
]
