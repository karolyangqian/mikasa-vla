"""Publication-grade IEEEtran Matplotlib figures (F1 Scene, F2 Time-Series, F3 Heatmap).

Uses restrained, colorblind-safe scientific palettes (muted slate-blue & terracotta),
clean serif typography, zero overlapping labels, and saves both 300 DPI PNG and vector PDF.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import MaxNLocator
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from mikasa_vla.envs.coop_env import CoopEnvConfig, CoopTransportEnv, ScenarioSpec
from mikasa_vla.policies.privileged_expert import PrivilegedExpertPolicy

# Restrained scientific palette (colorblind-safe & grayscale-distinguishable)
PALETTE = {
    "blue": "#245A88",       # primary guided curve (muted scientific slate-blue)
    "vermilion": "#B85A3A",  # baseline curve (muted terracotta)
    "green": "#2E7D6B",      # auxiliary accent (muted sage-teal)
    "slate": "#475569",      # reference lines (hurdle height, tilt limit)
    "ink": "#1E293B",        # primary text & spines (rich charcoal)
    "grid": "#CBD5E1",       # subtle horizontal guide lines
    "carry_bg": "#EDF3F8",   # soft mist shading for dual-latched carry interval
    "carry_edge": "#B4C6D8", # vertical phase boundary markers
}

# Restrained sequential scientific colormaps (never neon, never pitch-black)
CMAP_SR = LinearSegmentedColormap.from_list(
    "mikasa_sr_blue",
    ["#F5F8FB", "#D6E5F2", "#8FB6D4", "#3F76A5", "#1E466E"],
)
CMAP_ERR = LinearSegmentedColormap.from_list(
    "mikasa_err_terra",
    ["#FAF7F2", "#EEDCC9", "#D7A782", "#B16746", "#743423"],
)


def _apply_ieee_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["DejaVu Serif", "Times New Roman", "serif"],
            "font.size": 8.5,
            "axes.titlesize": 9.0,
            "axes.labelsize": 8.5,
            "xtick.labelsize": 7.8,
            "ytick.labelsize": 7.8,
            "legend.fontsize": 7.9,
            "text.color": PALETTE["ink"],
            "axes.labelcolor": PALETTE["ink"],
            "axes.edgecolor": "#64748B",
            "xtick.color": PALETTE["ink"],
            "ytick.color": PALETTE["ink"],
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.linewidth": 0.7,
            "xtick.major.width": 0.65,
            "ytick.major.width": 0.65,
            "savefig.dpi": 300,
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.05,
        }
    )


def plot_f1_scene_overview(out_stem: Path) -> tuple[Path, Path]:
    """F1: Clean 2x2 MuJoCo scene overview (2 oblique cameras x 2 key phases)."""
    _apply_ieee_style()
    out_stem.parent.mkdir(parents=True, exist_ok=True)

    cfg = CoopEnvConfig(render_images=True, enable_proprio_noise=False, use_integral_compensator=True)
    env = CoopTransportEnv(cfg)
    pol = PrivilegedExpertPolicy()
    sc = ScenarioSpec(mass_kg=0.6, target_pad="blue", seed=1000, offset_lat_m=0.10, offset_yaw_deg=-8.0)

    imgs = {}
    try:
        obs, info = env.reset(options={"scenario": sc})
        pol.reset()
        imgs["start_top"] = obs["cam_top_oblique"].copy()
        imgs["start_side"] = obs["cam_side_oblique"].copy()

        done = False
        while not done:
            obs, _, term, trunc, info = env.step(pol.act(obs, info))
            bx = float(info["privileged"]["beam_center"][0])
            if "hurdle_top" not in imgs and pol.planner.phase == "TRANSPORT" and abs(bx) < 0.08:
                imgs["hurdle_top"] = obs["cam_top_oblique"].copy()
                imgs["hurdle_side"] = obs["cam_side_oblique"].copy()
            done = term or trunc
    finally:
        env.close()

    fig, axes = plt.subplots(2, 2, figsize=(6.8, 5.5), constrained_layout=True)
    panels = [
        (axes[0, 0], imgs["start_top"], "(a) Top-Oblique Cam — Initial (t = 0 s)"),
        (axes[0, 1], imgs["start_side"], "(b) Side-Oblique Cam — Initial (t = 0 s)"),
        (axes[1, 0], imgs["hurdle_top"], "(c) Top-Oblique Cam — Crossing (0.6 kg)"),
        (axes[1, 1], imgs["hurdle_side"], "(d) Side-Oblique Cam — Clearance (h = 0.25 m)"),
    ]
    for ax, img, title in panels:
        ax.imshow(img)
        ax.set_title(title, pad=5, fontsize=8.5, fontweight="semibold", color=PALETTE["ink"])
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(True)
            sp.set_color("#CBD5E1")
            sp.set_linewidth(0.75)

    png_p = out_stem.with_suffix(".png")
    pdf_p = out_stem.with_suffix(".pdf")
    fig.savefig(png_p)
    fig.savefig(pdf_p)
    plt.close(fig)
    return png_p, pdf_p


def plot_f2_rollout_timeseries(
    trace_baseline_csv: Path,
    trace_guided_csv: Path,
    out_stem: Path,
    label_baseline: str = "V-Naive (PD-only)",
    label_guided: str = r"V-Guided ($\Phi_{\mathrm{coop}}$)",
    hurdle_height_cm: float = 25.0,
) -> tuple[Path, Path]:
    """F2: 4-panel stacked rollout time-series comparing baseline vs guided on identical seed."""
    _apply_ieee_style()
    out_stem.parent.mkdir(parents=True, exist_ok=True)

    df_b = pd.read_csv(trace_baseline_csv)
    df_g = pd.read_csv(trace_guided_csv)

    fig, axes = plt.subplots(4, 1, figsize=(6.8, 6.2), sharex=True, constrained_layout=True)

    # Shade dual-latched carry interval based on guided trace
    dual_g = (df_g["latched1"] == 1) & (df_g["latched2"] == 1)
    t_carry_start, t_carry_end = None, None
    if dual_g.any():
        t_carry_start = float(df_g.loc[dual_g, "t"].iloc[0])
        t_carry_end = float(df_g.loc[dual_g, "t"].iloc[-1])

    t_max = max(float(df_b["t"].max()), float(df_g["t"].max()))

    series_spec = [
        (
            axes[0],
            100.0 * (df_b["beam_z"] - 0.028),
            100.0 * (df_g["beam_z"] - 0.028),
            "Beam Bottom\nHeight (cm)",
            hurdle_height_cm,
            f"Hurdle top ({hurdle_height_cm:.0f} cm)",
        ),
        (axes[1], df_b["sag_cm"], df_g["sag_cm"], "Payload Sag\n(cm)", None, None),
        (axes[2], df_b["sep_err_cm"], df_g["sep_err_cm"], "Sep. Error\n(cm)", None, None),
        (axes[3], df_b["tilt_deg"], df_g["tilt_deg"], "Beam Tilt\n(deg)", 10.0, "Tilt limit (10°)"),
    ]

    for idx, (ax, y_b, y_g, ylabel, ref_line, ref_lbl) in enumerate(series_spec):
        if t_carry_start is not None and t_carry_end is not None:
            ax.axvspan(t_carry_start, t_carry_end, color=PALETTE["carry_bg"], alpha=0.85, zorder=0)
            ax.axvline(t_carry_start, color=PALETTE["carry_edge"], linestyle="--", linewidth=0.7, zorder=1)
            ax.axvline(t_carry_end, color=PALETTE["carry_edge"], linestyle="--", linewidth=0.7, zorder=1)

        ax.plot(
            df_b["t"], y_b,
            color=PALETTE["vermilion"], linestyle="--", linewidth=1.45,
            label=label_baseline if idx == 0 else None, zorder=2,
        )
        ax.plot(
            df_g["t"], y_g,
            color=PALETTE["blue"], linestyle="-", linewidth=1.65,
            label=label_guided if idx == 0 else None, zorder=3,
        )
        if ref_line is not None:
            ax.axhline(
                ref_line, color=PALETTE["slate"], linestyle=":", linewidth=1.05,
                label=ref_lbl if idx == 0 else None, zorder=1,
            )

        ax.set_ylabel(ylabel)
        ax.grid(True, axis="y", color=PALETTE["grid"], linestyle="-", linewidth=0.5, alpha=0.65)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=4))
        ax.set_xlim(0.0, t_max * 1.01)

        if idx == 0:
            ymax = max(float(np.nanmax(y_b)), float(np.nanmax(y_g)), hurdle_height_cm)
            ax.set_ylim(bottom=-1.5, top=ymax * 1.24)
            if t_carry_start is not None and t_carry_end is not None:
                ax.text(
                    0.5 * (t_carry_start + t_carry_end),
                    ymax * 1.18,
                    "Dual-Latched Carry Phase",
                    ha="center", va="top", fontsize=7.6, color=PALETTE["blue"], fontweight="semibold",
                )
        elif idx == 3:
            ymax_t = max(float(np.nanmax(y_b)), float(np.nanmax(y_g)), 10.0)
            ax.set_ylim(bottom=-0.5, top=ymax_t * 1.18)
            ax.text(
                t_max * 0.995, 10.35, "Tilt limit (10°)",
                ha="right", va="bottom", fontsize=7.2, color=PALETTE["slate"], style="italic",
            )
        else:
            ymax_s = max(float(np.nanmax(y_b)), float(np.nanmax(y_g)), 1.0)
            ax.set_ylim(bottom=-0.05 * ymax_s, top=ymax_s * 1.14)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles, labels,
        loc="outside upper center", ncol=3, frameon=True, fancybox=True,
        framealpha=0.96, edgecolor="#CBD5E1", facecolor="white",
    )
    axes[3].set_xlabel("Simulation Time (s)")

    png_p = out_stem.with_suffix(".png")
    pdf_p = out_stem.with_suffix(".pdf")
    fig.savefig(png_p)
    fig.savefig(pdf_p)
    plt.close(fig)
    return png_p, pdf_p


def plot_f3_sensitivity_heatmap(
    sensitivity_csv: Path,
    out_stem: Path,
    x_col: str = "eta",
    y_col: str = "lambda_sep",
) -> tuple[Path, Path]:
    """F3: Dual-panel sensitivity heatmap (SR % & Carry Sag/Sep Error cm) over (lambda x eta)."""
    _apply_ieee_style()
    out_stem.parent.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(sensitivity_csv)
    ys = sorted(df[y_col].unique())
    xs = sorted(df[x_col].unique())

    sr_grid = np.full((len(ys), len(xs)), np.nan)
    err_grid = np.full((len(ys), len(xs)), np.nan)

    for r, yv in enumerate(ys):
        for c, xv in enumerate(xs):
            sub = df[(np.isclose(df[y_col], yv)) & (np.isclose(df[x_col], xv))]
            if len(sub) == 0:
                continue
            sr_grid[r, c] = 100.0 * float(sub["success"].mean())
            carry = sub[sub["dual_latched"] == 1]
            if len(carry) > 0:
                err_grid[r, c] = float(carry["sep_err_rms_cm"].mean() + carry["sag_rms_cm"].mean())

    fig, axes = plt.subplots(1, 2, figsize=(6.8, 2.95), constrained_layout=True)
    panels = [
        (axes[0], sr_grid, "(a) Success Rate (%)", CMAP_SR, 0.0, 100.0, "{:.0f}%"),
        (axes[1], err_grid, "(b) Carry Sep. + Sag Error (cm)", CMAP_ERR, None, None, "{:.1f}"),
    ]

    for ax, grid, title, cmap, vmin, vmax, fmt in panels:
        im = ax.imshow(grid, origin="lower", aspect="auto", cmap=cmap, vmin=vmin, vmax=vmax)
        ax.set_title(title, fontweight="semibold", pad=6, color=PALETTE["ink"])
        ax.set_xticks(range(len(xs)))
        ax.set_xticklabels([f"{v:g}" for v in xs])
        ax.set_yticks(range(len(ys)))
        ax.set_yticklabels([f"{v:g}" for v in ys])
        ax.set_xlabel(r"Guidance Step Size $\eta$")
        ax.set_ylabel(r"Weight $\lambda_{\mathrm{sep}}$" if y_col == "lambda_sep" else y_col)

        # Crisp white cell dividers for clean journal-table look
        ax.set_xticks(np.arange(-0.5, len(xs), 1.0), minor=True)
        ax.set_yticks(np.arange(-0.5, len(ys), 1.0), minor=True)
        ax.grid(which="minor", color="white", linestyle="-", linewidth=1.4)
        ax.tick_params(which="minor", bottom=False, left=False)
        for sp in ax.spines.values():
            sp.set_visible(True)
            sp.set_color("#94A3B8")
            sp.set_linewidth(0.65)

        for r in range(len(ys)):
            for c in range(len(xs)):
                val = grid[r, c]
                if not np.isfinite(val):
                    continue
                rgba = im.cmap(im.norm(val))
                luminance = 0.299 * rgba[0] + 0.587 * rgba[1] + 0.114 * rgba[2]
                ax.text(
                    c, r, fmt.format(val),
                    ha="center", va="center", fontsize=8.0, fontweight="semibold",
                    color="white" if luminance < 0.54 else PALETTE["ink"],
                )
        cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.035)
        cbar.outline.set_edgecolor("#94A3B8")
        cbar.outline.set_linewidth(0.6)
        cbar.ax.tick_params(labelsize=7.3, width=0.55)

    png_p = out_stem.with_suffix(".png")
    pdf_p = out_stem.with_suffix(".pdf")
    fig.savefig(png_p)
    fig.savefig(pdf_p)
    plt.close(fig)
    return png_p, pdf_p
