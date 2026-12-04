"""Publication-grade IEEE tables, figures, and side-by-side rollout video generators."""

from mikasa_vla.viz.plots import (
    plot_f1_scene_overview,
    plot_f2_rollout_timeseries,
    plot_f3_sensitivity_heatmap,
)
from mikasa_vla.viz.tables import generate_all_tables
from mikasa_vla.viz.video import record_side_by_side_video

__all__ = [
    "generate_all_tables",
    "plot_f1_scene_overview",
    "plot_f2_rollout_timeseries",
    "plot_f3_sensitivity_heatmap",
    "record_side_by_side_video",
]
