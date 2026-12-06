"""Generate IEEEtran booktabs LaTeX and Markdown tables directly from canonical eval CSVs.

Produces:
- T1_tier_a.tex: Main Tier A pooled results (n=60 paired rollouts, Wilson 95% CI, bias-free carry)
- T1b_paired.tex: Paired comparisons (McNemar exact/chi2 + 10k paired bootstrap 95% CI)
- T2_tier_b.tex: Tier B held-out robustness (0.8/1.0 kg, offset, mid-flight switch, cam noise)
- T3_ablations.tex: Phi_coop ablations including V-Naive + Integral
- A1_per_cell.tex & A2_failures.tex: Repo appendix tables (per-cell SR & M9 failure taxonomy)
- results_tables.md: Combined human-readable Markdown report of all tables
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from mikasa_vla.eval.stats import paired_comparison_summary, summarize_method_df

TIER_A_ORDER = ["C-Priv", "C-CV", "V-Naive", "V-Guided"]
TIER_B_CONDITIONS = [
    ("B_mass_0.8kg", "OOD Mass 0.8 kg"),
    ("B_mass_1.0kg", "OOD Mass 1.0 kg"),
    ("B_ood_offset", r"OOD Offset $\pm 0.30$ m / $\pm 25^\circ$"),
    ("B_mid_flight_switch", "Mid-Flight Pad Switch"),
    ("B_cam_noise_l1", r"Camera Noise L1 ($\sigma=0.02$)"),
    ("B_cam_noise_l2", r"Camera Noise L2 ($\sigma=0.05$)"),
]
ABLATION_ORDER = [
    "V-Naive",
    "V-Naive+Int",
    "Full Phi_coop",
    "w/o sag",
    "w/o separation",
    "w/o level",
    "w/o phase gating",
    "Fixed Delta-z",
]


def _fmt_num(val: float, dec: int = 1) -> str:
    return "—" if not np.isfinite(val) else f"{val:.{dec}f}"


def _fmt_ms(mean: float, std: float, dec: int = 1, latex: bool = False) -> str:
    if not np.isfinite(mean):
        return "--" if latex else "—"
    pm = r" $\pm$ " if latex else " ± "
    return f"{mean:.{dec}f}{pm}{std:.{dec}f}"


def _fmt_sr(sr: float, lo: float, hi: float, latex: bool = False) -> str:
    if not np.isfinite(sr):
        return "--" if latex else "—"
    return f"{sr:.1f} [{lo:.1f}, {hi:.1f}]"


def _fmt_ci(delta: float, lo: float, hi: float, dec: int = 2) -> str:
    if not np.isfinite(delta):
        return "—"
    sign = "+" if delta > 0 else ""
    return f"{sign}{delta:.{dec}f} [{lo:.{dec}f}, {hi:.{dec}f}]"


def _to_tex(text: str) -> str:
    """Convert Unicode/Markdown table cells to clean LaTeX."""
    return (
        text.replace("—", "--")
        .replace("±", r"$\pm$")
        .replace("%", r"\%")
        .replace("_", r"\_")
    )


def _bold(text: str, active: bool, latex: bool) -> str:
    if not active or text in ("—", "--"):
        return text
    return f"\\textbf{{{text}}}" if latex else f"**{text}**"


def _best_non_oracle(summaries: dict[str, dict[str, Any]], key: str, higher_is_better: bool) -> str | None:
    best_m, best_v = None, None
    for m, s in summaries.items():
        if m == "C-Priv":
            continue
        v = s.get(key, float("nan"))
        if not np.isfinite(v):
            continue
        if best_v is None or (higher_is_better and v > best_v) or ((not higher_is_better) and v < best_v):
            best_m, best_v = m, v
    return best_m


def _build_t1_tier_a(df_a: pd.DataFrame) -> tuple[str, str]:
    present = [m for m in TIER_A_ORDER if m in set(df_a["method"])]
    extra = [m for m in df_a["method"].unique() if m not in present]
    methods = present + extra

    summaries = {m: summarize_method_df(df_a[df_a["method"] == m]) for m in methods}

    best = {
        "sr_pct": _best_non_oracle(summaries, "sr_pct", True),
        "placement_mean_cm": _best_non_oracle(summaries, "placement_mean_cm", False),
        "sep_mean_cm": _best_non_oracle(summaries, "sep_mean_cm", False),
        "tilt_mean_deg": _best_non_oracle(summaries, "tilt_mean_deg", False),
        "tension_imb_mean_pct": _best_non_oracle(summaries, "tension_imb_mean_pct", False),
        "sag_mean_cm": _best_non_oracle(summaries, "sag_mean_cm", False),
        "time_mean_s": _best_non_oracle(summaries, "time_mean_s", False),
    }

    md_lines = [
        "### T1. Main Results — Tier A Pooled (n = 60 paired rollouts/method)",
        "",
        "| Method | SR (%) [95% CI] | Placement (cm) | Sep. err. (cm) | Max tilt (deg) | Tension imb. (%) | Droop M6 (cm) | Time (s) | Compute (ms) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    tex_lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{Main Tier A Results (Pooled $n=60$ Paired Rollouts per Method; Carry Metrics Across All Dual-Latched Episodes). M6 Reports Inner-Loop UAV Vertical PD Droop.}",
        r"\label{tab:tier_a}",
        r"\footnotesize",
        r"\begin{tabular}{@{}lcccccccc@{}}",
        r"\toprule",
        r"Method & SR (\%) [95\% CI] & Place. (cm) & Sep. (cm) & Tilt ($^\circ$) & Imb. (\%) & Droop M6 (cm) & Time (s) & Compute (ms) \\",
        r"\midrule",
    ]

    for m in methods:
        s = summaries[m]
        label = f"{m} (oracle)" if m == "C-Priv" else m
        cols_md = [
            _bold(_fmt_sr(s["sr_pct"], s["sr_ci_lo"], s["sr_ci_hi"], False), best["sr_pct"] == m, False),
            _bold(_fmt_ms(s["placement_mean_cm"], s["placement_std_cm"], 2, False), best["placement_mean_cm"] == m, False),
            _bold(_fmt_ms(s["sep_mean_cm"], s["sep_std_cm"], 2, False), best["sep_mean_cm"] == m, False),
            _bold(_fmt_ms(s["tilt_mean_deg"], s["tilt_std_deg"], 2, False), best["tilt_mean_deg"] == m, False),
            _bold(_fmt_ms(s["tension_imb_mean_pct"], s["tension_imb_std_pct"], 1, False), best["tension_imb_mean_pct"] == m, False),
            _bold(_fmt_ms(s["sag_mean_cm"], s["sag_std_cm"], 2, False), best["sag_mean_cm"] == m, False),
            _bold(_fmt_ms(s["time_mean_s"], s["time_std_s"], 1, False), best["time_mean_s"] == m, False),
            _fmt_ms(s["compute_mean_ms"], s["compute_std_ms"], 2, False),
        ]
        md_lines.append(f"| {label} | " + " | ".join(cols_md) + " |")

        cols_tex = [
            _bold(_fmt_sr(s["sr_pct"], s["sr_ci_lo"], s["sr_ci_hi"], True), best["sr_pct"] == m, True),
            _bold(_fmt_ms(s["placement_mean_cm"], s["placement_std_cm"], 2, True), best["placement_mean_cm"] == m, True),
            _bold(_fmt_ms(s["sep_mean_cm"], s["sep_std_cm"], 2, True), best["sep_mean_cm"] == m, True),
            _bold(_fmt_ms(s["tilt_mean_deg"], s["tilt_std_deg"], 2, True), best["tilt_mean_deg"] == m, True),
            _bold(_fmt_ms(s["tension_imb_mean_pct"], s["tension_imb_std_pct"], 1, True), best["tension_imb_mean_pct"] == m, True),
            _bold(_fmt_ms(s["sag_mean_cm"], s["sag_std_cm"], 2, True), best["sag_mean_cm"] == m, True),
            _bold(_fmt_ms(s["time_mean_s"], s["time_std_s"], 1, True), best["time_mean_s"] == m, True),
            _fmt_ms(s["compute_mean_ms"], s["compute_std_ms"], 2, True),
        ]
        tex_lines.append(f"{label} & " + " & ".join(cols_tex) + r" \\")

    tex_lines += [r"\bottomrule", r"\end{tabular}", r"\end{table*}"]
    return "\n".join(md_lines), "\n".join(tex_lines)


def _build_t1b_paired(df_a: pd.DataFrame) -> tuple[str, str]:
    pairs = [
        ("V-Guided", "V-Naive"),
        ("V-Guided", "C-CV"),
        ("C-CV", "C-Priv"),
    ]
    present = set(df_a["method"])
    md_lines = [
        "### T1b. Paired Comparisons — Tier A Pooled (Δ = A − B on shared seeds)",
        "",
        "| Comparison (A vs B) | ΔSR (pp) | McNemar b / c | p-value | ΔSep. (cm) [95% CI] | ΔTilt (deg) [95% CI] | ΔM6 (cm) [95% CI] | Pairs (carry/succ) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    tex_lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{Paired Statistical Comparisons on Tier A ($\Delta = A - B$; Negative Error Deltas Favor $A$).}",
        r"\label{tab:paired}",
        r"\footnotesize",
        r"\begin{tabular}{@{}lccccccc@{}}",
        r"\toprule",
        r"Comparison ($A$ vs.\ $B$) & $\Delta$SR (pp) & $b / c$ & $p$-val & $\Delta$Sep (cm) [95\% CI] & $\Delta$Tilt ($^\circ$) [95\% CI] & $\Delta$M6 (cm) [95\% CI] & $n_{\text{carry}}/n_{\text{succ}}$ \\",
        r"\midrule",
    ]

    for m_a, m_b in pairs:
        if m_a not in present or m_b not in present:
            md_lines.append(f"| {m_a} vs {m_b} | — | — | — | — | — | — | — |")
            tex_lines.append(f"{m_a} vs.\\ {m_b} & -- & -- & -- & -- & -- & -- & -- " + r"\\")
            continue
        res = paired_comparison_summary(df_a[df_a["method"] == m_a], df_a[df_a["method"] == m_b])
        mc = res["mcnemar"]
        dsr = f"{mc['delta_sr_pp']:+.1f}"
        bc = f"{mc['b_a_only']} / {mc['c_b_only']}"
        pval = "<0.001" if mc["p_value"] < 0.001 else f"{mc['p_value']:.3f}"
        dsep = _fmt_ci(res["delta_sep_cm"]["delta_mean"], res["delta_sep_cm"]["ci_lo"], res["delta_sep_cm"]["ci_hi"])
        dtilt = _fmt_ci(res["delta_tilt_deg"]["delta_mean"], res["delta_tilt_deg"]["ci_lo"], res["delta_tilt_deg"]["ci_hi"])
        dsag = _fmt_ci(res["delta_sag_cm"]["delta_mean"], res["delta_sag_cm"]["ci_lo"], res["delta_sag_cm"]["ci_hi"])
        npairs = f"{res['n_both_carry']} / {res['n_both_success']}"

        md_lines.append(f"| {m_a} vs {m_b} | {dsr} | {bc} | {pval} | {dsep} | {dtilt} | {dsag} | {npairs} |")
        tex_row = " & ".join([f"{m_a} vs.\\ {m_b}", dsr, bc, pval, _to_tex(dsep), _to_tex(dtilt), _to_tex(dsag), npairs])
        tex_lines.append(tex_row + r" \\")

    tex_lines += [r"\bottomrule", r"\end{tabular}", r"\end{table*}"]
    return "\n".join(md_lines), "\n".join(tex_lines)


def _build_t2_tier_b(df_a: pd.DataFrame | None, df_b: pd.DataFrame) -> tuple[str, str]:
    methods = TIER_A_ORDER
    md_lines = [
        "### T2. Tier B Held-Out Stress & Robustness (n = 10 seeds/condition; format: SR% / Droop M6 cm)",
        "",
        "| Condition | " + " | ".join(methods) + " |",
        "| :--- | " + " | ".join([":---:"] * len(methods)) + " |",
    ]
    tex_lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Tier B Held-Out Stress Robustness ($n=10$/Condition; Cell Format: SR\% / Droop M6 cm).}",
        r"\label{tab:tier_b}",
        r"\scriptsize",
        r"\begin{tabular}{@{}lcccc@{}}",
        r"\toprule",
        r"Condition & C-Priv & C-CV & V-Naive & V-Guided \\",
        r"\midrule",
    ]

    def _cell(df: pd.DataFrame | None, method: str, is_noise: bool, latex: bool) -> str:
        if is_noise and method == "C-Priv":
            return r"N/A$^\dagger$" if latex else "N/A†"
        if df is None or len(df) == 0:
            return "--" if latex else "—"
        sub = df[df["method"] == method]
        if len(sub) == 0:
            return "--" if latex else "—"
        s = summarize_method_df(sub)
        pct = rf"{s['sr_pct']:.0f}\%" if latex else f"{s['sr_pct']:.0f}%"
        return f"{pct} / {_fmt_num(s['sag_mean_cm'], 1)}"

    # Reference row from Tier A
    ref_md = [_cell(df_a, m, False, False) for m in methods]
    ref_tex = [_cell(df_a, m, False, True) for m in methods]
    md_lines.append("| Tier A reference (pooled) | " + " | ".join(ref_md) + " |")
    tex_lines.append("Tier A ref. (pooled) & " + " & ".join(ref_tex) + r" \\")
    tex_lines.append(r"\midrule")

    for cond_key, cond_label in TIER_B_CONDITIONS:
        is_noise = "cam_noise" in cond_key
        sub_c = df_b[df_b["condition"] == cond_key]
        cells_md = [_cell(sub_c, m, is_noise, False) for m in methods]
        cells_tex = [_cell(sub_c, m, is_noise, True) for m in methods]
        clean_md_label = cond_label.replace("$", "").replace(r"\pm", "±").replace(r"^\circ", "°").replace(r"\sigma", "σ")
        md_lines.append(f"| {clean_md_label} | " + " | ".join(cells_md) + " |")
        tex_lines.append(f"{cond_label} & " + " & ".join(cells_tex) + r" \\")

    tex_lines += [
        r"\bottomrule",
        r"\multicolumn{5}{@{}l@{}}{\tiny $^\dagger$\texttt{C-Priv} reads ground-truth state directly and is invariant to RGB pixel noise.}",
        r"\end{tabular}",
        r"\end{table}",
    ]
    return "\n".join(md_lines), "\n".join(tex_lines)


def _build_t3_ablations(df_abl: pd.DataFrame) -> tuple[str, str]:
    present = list(df_abl["method"].unique())
    ordered = [m for m in ABLATION_ORDER if m in present] + [m for m in present if m not in ABLATION_ORDER]

    md_lines = [
        "### T3. Φ_coop Ablation (Tier A seeds 1000..1004 n = 30 + Tier B 0.8 kg n = 10)",
        "",
        "| Variant | SR Tier A (%) [CI] | Sep. (cm) | Tilt (deg) | Droop M6 (cm) | Imb. (%) | SR Tier B 0.8kg (%) | Hook (ms) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    tex_lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{$\Phi_{\text{coop}}$ Component Ablation and \texttt{V-Naive+Int} Inner-Loop Control Comparison (Tier A Seeds \texttt{1000..1004}, $n=30$; Tier B $0.8$\,kg, $n=10$).}",
        r"\label{tab:ablation}",
        r"\footnotesize",
        r"\begin{tabular}{@{}lccccccc@{}}",
        r"\toprule",
        r"Variant & Tier A SR (\%) [95\% CI] & Sep. (cm) & Tilt ($^\circ$) & Droop M6 (cm) & Imb. (\%) & Tier B 0.8\,kg (\%) & Hook (ms) \\",
        r"\midrule",
    ]

    for m in ordered:
        sub_a = df_abl[(df_abl["method"] == m) & (df_abl["tier"] == "A")]
        sub_b = df_abl[(df_abl["method"] == m) & (df_abl["condition"] == "B_mass_0.8kg")]
        sa = summarize_method_df(sub_a) if len(sub_a) else None
        sb = summarize_method_df(sub_b) if len(sub_b) else None

        sr_a = _fmt_sr(sa["sr_pct"], sa["sr_ci_lo"], sa["sr_ci_hi"]) if sa else "—"
        sep = _fmt_ms(sa["sep_mean_cm"], sa["sep_std_cm"], 2) if sa else "—"
        tilt = _fmt_ms(sa["tilt_mean_deg"], sa["tilt_std_deg"], 2) if sa else "—"
        sag = _fmt_ms(sa["sag_mean_cm"], sa["sag_std_cm"], 2) if sa else "—"
        imb = _fmt_ms(sa["tension_imb_mean_pct"], sa["tension_imb_std_pct"], 1) if sa else "—"
        sr_b = f"{sb['sr_pct']:.0f}%" if sb else "—"
        ovh = _fmt_num(sa["guidance_mean_ms"], 2) if sa else "—"

        md_lines.append(f"| {m} | {sr_a} | {sep} | {tilt} | {sag} | {imb} | {sr_b} | {ovh} |")
        tex_cells = [_to_tex(x) for x in (m, sr_a, sep, tilt, sag, imb, sr_b, ovh)]
        tex_lines.append(" & ".join(tex_cells) + r" \\")

    tex_lines += [r"\bottomrule", r"\end{tabular}", r"\end{table*}"]
    return "\n".join(md_lines), "\n".join(tex_lines)


def _build_a1_per_cell_and_failures(df_a: pd.DataFrame) -> tuple[str, str]:
    methods = [m for m in TIER_A_ORDER if m in set(df_a["method"])]
    cells = sorted(df_a["condition"].unique())
    md_lines = [
        "### A1. Tier A Per-Cell Success Rate (k / 10) & M9 Failure Breakdown",
        "",
        "| Cell | " + " | ".join(methods) + " |",
        "| :--- | " + " | ".join([":---:"] * len(methods)) + " |",
    ]
    for c in cells:
        row = []
        for m in methods:
            sub = df_a[(df_a["condition"] == c) & (df_a["method"] == m)]
            row.append(f"{int(sub['success'].sum())}/{len(sub)}" if len(sub) else "—")
        md_lines.append(f"| {c} | " + " | ".join(row) + " |")

    md_lines += ["", "**M9 Failure Mode Counts (Tier A):**", ""]
    fail_cols = ["missed_latch", "hurdle_collision", "drop_unlatch", "wrong_pad", "uav_collision", "placement_oob", "timeout"]
    md_lines.append("| Method | " + " | ".join(fail_cols) + " |")
    md_lines.append("| :--- | " + " | ".join([":---:"] * len(fail_cols)) + " |")
    for m in methods:
        sub_f = df_a[(df_a["method"] == m) & (df_a["success"] == 0)]
        vc = sub_f["failure_mode"].value_counts().to_dict()
        md_lines.append(f"| {m} | " + " | ".join(str(int(vc.get(fc, 0))) for fc in fail_cols) + " |")

    return "\n".join(md_lines), ""


def generate_all_tables(
    tier_a_csv: Path | None,
    tier_b_csv: Path | None,
    ablations_csv: Path | None,
    out_dir: Path,
) -> dict[str, str]:
    """Generate all available Markdown + IEEEtran LaTeX tables cleanly into `out_dir`."""
    out_dir.mkdir(parents=True, exist_ok=True)
    tex_dir = out_dir / "latex"
    tex_dir.mkdir(parents=True, exist_ok=True)

    df_a = pd.read_csv(tier_a_csv) if (tier_a_csv and tier_a_csv.exists()) else None
    df_b = pd.read_csv(tier_b_csv) if (tier_b_csv and tier_b_csv.exists()) else None
    df_abl = pd.read_csv(ablations_csv) if (ablations_csv and ablations_csv.exists()) else None

    md_sections = ["# MIKASA-VLA Auto-Generated Experiment Tables (EL4033 Group 3)", ""]
    generated: dict[str, str] = {}

    if df_a is not None and len(df_a) > 0:
        t1_md, t1_tex = _build_t1_tier_a(df_a)
        t1b_md, t1b_tex = _build_t1b_paired(df_a)
        a1_md, _ = _build_a1_per_cell_and_failures(df_a)
        (tex_dir / "T1_tier_a.tex").write_text(t1_tex, encoding="utf-8")
        (tex_dir / "T1b_paired.tex").write_text(t1b_tex, encoding="utf-8")
        md_sections += [t1_md, "", t1b_md, "", a1_md, ""]
        generated["T1_tier_a"] = str(tex_dir / "T1_tier_a.tex")
        generated["T1b_paired"] = str(tex_dir / "T1b_paired.tex")

    if df_b is not None and len(df_b) > 0:
        t2_md, t2_tex = _build_t2_tier_b(df_a, df_b)
        (tex_dir / "T2_tier_b.tex").write_text(t2_tex, encoding="utf-8")
        md_sections += [t2_md, ""]
        generated["T2_tier_b"] = str(tex_dir / "T2_tier_b.tex")

        # Also append Tier B M9 failure breakdown to Markdown
        fail_cols = ["missed_latch", "hurdle_collision", "drop_unlatch", "wrong_pad", "uav_collision", "placement_oob", "timeout"]
        b_methods = [m for m in TIER_A_ORDER if m in set(df_b["method"])]
        m9_b_lines = [
            "**M9 Failure Mode Counts (Tier B):**",
            "",
            "| Method | " + " | ".join(fail_cols) + " |",
            "| :--- | " + " | ".join([":---:"] * len(fail_cols)) + " |",
        ]
        for m in b_methods:
            sub_f = df_b[(df_b["method"] == m) & (df_b["success"] == 0)]
            vc = sub_f["failure_mode"].value_counts().to_dict()
            m9_b_lines.append(f"| {m} | " + " | ".join(str(int(vc.get(fc, 0))) for fc in fail_cols) + " |")
        md_sections += m9_b_lines + [""]

    if df_abl is not None and len(df_abl) > 0:
        t3_md, t3_tex = _build_t3_ablations(df_abl)
        (tex_dir / "T3_ablations.tex").write_text(t3_tex, encoding="utf-8")
        md_sections += [t3_md, ""]
        generated["T3_ablations"] = str(tex_dir / "T3_ablations.tex")

    md_path = out_dir / "results_tables.md"
    md_path.write_text("\n".join(md_sections), encoding="utf-8")
    generated["markdown"] = str(md_path)
    return generated
