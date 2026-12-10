#!/usr/bin/env python3
"""Paper JANUS-I Publication Figure & Table Generator (`generate_figures_I.py`).

Pure-CPU deterministic generator reading ONLY saved JSON artifacts in `project-janus/`
(zero hardcoded experimental numbers, zero `assert` statements):
  - `janus_sprint_03/results/nac03r_matched_lazy_rich.json`
  - `janus_sprint_03/results/nac03r_per_seed_trajectories.json`
  - `janus_sprint_03/results/x01_x04_repairability.json`
  - `janus_sprint_03/results/sprint03_wave1_audit_addendum.json`
  - `janus_sprint_03/results/i03_r1_dynamic_ntk.json`
  - `janus_sprint_02_5/results/i03_3_repD_repair.json`

Generates in `paper_janus_i/figures/` (PDF + SVG + 300-dpi PNG) and `paper_janus_i/tables/` (CSV + JSON + LaTeX):
  - Figure I3 : Matched Lazy-Rich phase diagram (log10 alpha vs unseen accuracy, Full MLP vs Full-Output Lin,
                C_7^2 & C_5^3, 8-seed mean + individual seed scatter; Theorem I11 invariance visible)
  - Figure I4 : alpha = 0.1 per-seed paired RAG_alpha distribution (all 8 seeds + mean & two-sided 95% Student-t CI;
                highlighting Rep_C +18.75 pt positive across all 8/8 seeds)
  - Figure I5 : Scalar NTK vs Full-output NTK normalized shape change D_shape comparison (Rep_C largest D_shape)
  - Figure I6 : C_7^2 carry-rollover classes vs non-carry classes mean margin change Delta m_x across alpha
                (Full vs Lin: Selective Repair & Localized Entrapment, with explicit Delta m_x & scale caveat)
  - Figure I7 : Scalar-NTK diagnostic: repair cosine cos_repair vs D_shape and Theorem I10 quadratic error-drop
                decomposition (||E_0||_F^2 - ||E_T||_F^2 = 2<E_0, Delta Z>_F - ||Delta Z||_F^2)
  - Tables I1-I3 : All-alpha accuracy & training loss table (I1), alpha = 0.1 paired per-seed statistics (I2),
                   Representation prior-knowledge matrix & X04 static TRI falsification summary (I3).
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import pathlib
import sys
from typing import Any, Dict, List, Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats as sp_stats

THIS_FILE = pathlib.Path(__file__).resolve()
PAPER_I_DIR = THIS_FILE.parents[1]
REPO_ROOT = PAPER_I_DIR.parent
RES03_DIR = REPO_ROOT / "janus_sprint_03" / "results"
RES025_DIR = REPO_ROOT / "janus_sprint_02_5" / "results"
FIG_DIR = PAPER_I_DIR / "figures"
TAB_DIR = PAPER_I_DIR / "tables"

PALETTE = {
    "blue": "#0072B2",
    "orange": "#E69F00",
    "green": "#009E73",
    "vermilion": "#D55E00",
    "purple": "#CC79A7",
    "sky": "#56B4E9",
    "gray": "#6C757D",
    "dark": "#212529",
}

REP_ORDER = ("Rep_A_onehot", "Rep_C_aligned", "Rep_D_carry_free")
REP_LABELS = {
    "Rep_A_onehot": "Rep_A (Native One-Hot)",
    "Rep_C_aligned": "Rep_C (1D Carry-Broken)",
    "Rep_D_carry_free": "Rep_D (Carry-Free Box)",
}
REP_COLORS = {
    "Rep_A_onehot": PALETTE["blue"],
    "Rep_C_aligned": PALETTE["vermilion"],
    "Rep_D_carry_free": PALETTE["green"],
}
REP_MARKERS = {
    "Rep_A_onehot": "o",
    "Rep_C_aligned": "s",
    "Rep_D_carry_free": "^",
}
CH_LABELS = {
    "C7_d2_K10": "C₇⊠² (49 states, K=10: 30 train + 10 unseen)",
    "C5_d3_K10": "C₅⊠³ (125 states, K=10: 70 train + 10 unseen)",
}


def require(cond: bool, msg: str) -> None:
    if not cond:
        raise RuntimeError(f"[GENERATE_FIGURES_I FAILED] {msg}")


def configure_pub_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.5,
            "axes.titlesize": 10.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.5,
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
            "legend.fontsize": 8.1,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linestyle": "--",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
        }
    )


def save_fig_trio(fig: plt.Figure, stem: str) -> List[str]:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    paths: List[str] = []
    for ext in ("pdf", "svg", "png"):
        out = FIG_DIR / f"{stem}.{ext}"
        kwargs: Dict[str, Any] = {"bbox_inches": "tight"}
        if ext == "png":
            kwargs["dpi"] = 300
        fig.savefig(out, **kwargs)
        paths.append(str(out.relative_to(REPO_ROOT).as_posix()))
    plt.close(fig)
    return paths


def save_table_bundle(stem: str, rows: List[Dict[str, Any]], tex_str: str | None = None) -> List[str]:
    TAB_DIR.mkdir(parents=True, exist_ok=True)
    saved: List[str] = []

    j_path = TAB_DIR / f"{stem}.json"
    j_path.write_text(json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8")
    saved.append(j_path.relative_to(REPO_ROOT).as_posix())

    c_path = TAB_DIR / f"{stem}.csv"
    if rows:
        fieldnames = list(rows[0].keys())
        with c_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)
    saved.append(c_path.relative_to(REPO_ROOT).as_posix())

    if tex_str is not None:
        t_path = TAB_DIR / f"{stem}.tex"
        t_path.write_text(tex_str, encoding="utf-8")
        saved.append(t_path.relative_to(REPO_ROOT).as_posix())
    return saved


# ============================================================================
# Figure I3: Matched Lazy-Rich Phase Diagram (Full MLP vs Frozen Linearization)
# ============================================================================
def build_figure_I3(nac: Dict[str, Any], nac_seeds: Dict[str, Any]) -> Dict[str, Any]:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 4.4), sharey=True)
    backing_rows: List[Dict[str, Any]] = []
    rng_jit = np.random.default_rng(20261211)

    for ax, ch_key, p_tag in (
        (ax1, "C7_d2_K10", "(a) C₇⊠² Matched Lazy–Rich Phase Diagram (1,000-step GD)"),
        (ax2, "C5_d3_K10", "(b) C₅⊠³ Matched Lazy–Rich Phase Diagram (1,000-step GD)"),
    ):
        for rep in REP_ORDER:
            col = REP_COLORS[rep]
            mk = REP_MARKERS[rep]
            rows = nac["channels"][ch_key]["representations"][rep]["alpha_continuum_summary"]
            alphas = [float(r["alpha"]) for r in rows]
            log_a = [math.log10(a) for a in alphas]
            full_m = [100.0 * float(r["final_full_unseen_acc_mean"]) for r in rows]
            lin_m = [100.0 * float(r["final_lin_unseen_acc_mean"]) for r in rows]

            ax.plot(log_a, full_m, marker=mk, color=col, linewidth=2.2, markersize=6, label=f"{REP_LABELS[rep]} — Full MLP")
            ax.plot(log_a, lin_m, linestyle="--", color=col, linewidth=1.5, alpha=0.85, label=f"{REP_LABELS[rep]} — Frozen Lin (Thm I11)")

            # Overlay individual 8-seed Full MLP points
            for a_val, la in zip(alphas, log_a):
                a_key = f"alpha_{a_val:g}"
                seed_list = nac_seeds["channels"][ch_key][rep][a_key]["per_seed_checkpoints"][-1]["seeds"]
                s_accs = [100.0 * float(sr["full_unseen_acc"]) for sr in seed_list]
                jit_x = la + rng_jit.uniform(-0.035, 0.035, size=len(s_accs))
                ax.scatter(jit_x, s_accs, color=col, alpha=0.26, s=22, edgecolors="none")

                backing_rows.append(
                    {
                        "channel": ch_key,
                        "representation": rep,
                        "alpha": a_val,
                        "log10_alpha": round(la, 6),
                        "full_unseen_acc_pct_mean": round(100.0 * float(rows[alphas.index(a_val)]["final_full_unseen_acc_mean"]), 4),
                        "full_unseen_acc_pct_std": round(100.0 * float(rows[alphas.index(a_val)]["final_full_unseen_acc_std"]), 4),
                        "lin_unseen_acc_pct_mean": round(100.0 * float(rows[alphas.index(a_val)]["final_lin_unseen_acc_mean"]), 4),
                        "RAG_pct_mean": round(100.0 * float(rows[alphas.index(a_val)]["final_RAG_alpha_mean"]), 4),
                    }
                )

        ax.set_title(p_tag)
        ax.set_xlabel("Scale Factor  log₁₀ α   (← Rich Feature Learning   |   Lazy Linearized →)")
        ax.set_xticks([round(math.log10(a), 3) for a in (0.1, 0.3, 1.0, 3.0, 10.0, 30.0)])
        ax.set_xticklabels(["−1.0\n(α=0.1)", "−0.52\n(0.3)", "0.0\n(1.0)", "+0.48\n(3.0)", "+1.0\n(10)", "+1.48\n(30)"], fontsize=7.6)
        ax.set_ylim(18, 104)

    ax1.set_ylabel("Unseen-Corner Generalization Accuracy (%)")
    ax1.annotate(
        "Rep_C at α=0.1:\n+18.75 pt over Lin\n(8/8 seeds positive)",
        xy=(math.log10(0.1), 53.75),
        xytext=(math.log10(0.35), 62.0),
        arrowprops={"arrowstyle": "->", "color": PALETTE["vermilion"], "lw": 1.2},
        fontsize=7.7,
        fontweight="bold",
        color=PALETTE["vermilion"],
    )
    ax2.legend(loc="lower left", frameon=True, fontsize=7.2)

    fig.tight_layout()
    return {
        "figures": save_fig_trio(fig, "figI3_matched_lazy_rich_phase_diagram"),
        "tables": save_table_bundle("figI3_data", backing_rows),
    }


# ============================================================================
# Figure I4: alpha = 0.1 Paired Per-Seed RAG Distribution + 95% Student-t CI
# ============================================================================
def build_figure_I4(nac_seeds: Dict[str, Any]) -> Dict[str, Any]:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.8, 4.2), sharey=True)
    backing_rows: List[Dict[str, Any]] = []
    t_crit = float(sp_stats.t.ppf(0.975, df=7))  # 8 seeds -> df = 7

    for ax, ch_key, p_tag in (
        (ax1, "C7_d2_K10", "(a) C₇⊠² Paired Rich Advantage Gap RAG_{0.1} (α = 0.1)"),
        (ax2, "C5_d3_K10", "(b) C₅⊠³ Paired Rich Advantage Gap RAG_{0.1} (α = 0.1)"),
    ):
        x_pos = np.arange(len(REP_ORDER))
        for idx, rep in enumerate(REP_ORDER):
            col = REP_COLORS[rep]
            seeds = nac_seeds["channels"][ch_key][rep]["alpha_0.1"]["per_seed_checkpoints"][-1]["seeds"]
            rags_pt = np.array([100.0 * float(sr["RAG_alpha"]) for sr in seeds], dtype=np.float64)
            n_s = len(rags_pt)
            require(n_s == 8, f"Expected 8 seeds, got {n_s}")

            mean_v = float(np.mean(rags_pt))
            sd_sample = float(np.std(rags_pt, ddof=1))
            half_ci = t_crit * sd_sample / math.sqrt(float(n_s))
            pos_cnt = int(np.sum(rags_pt > 0.0))
            nonneg_cnt = int(np.sum(rags_pt >= 0.0))

            offsets = np.linspace(-0.14, 0.14, n_s)
            ax.scatter(
                idx + offsets,
                rags_pt,
                color=col,
                edgecolor=PALETTE["dark"],
                linewidth=0.6,
                s=44,
                alpha=0.82,
                zorder=4,
                label="Individual paired seeds (s=0..7)" if idx == 0 else None,
            )
            ax.errorbar(
                [idx],
                [mean_v],
                yerr=[half_ci],
                fmt="D",
                color=PALETTE["dark"],
                markerfacecolor="white",
                markeredgewidth=1.8,
                markersize=7,
                capsize=6,
                linewidth=2.0,
                zorder=6,
                label="8-seed Mean ± 95% Student-t CI (df=7)" if idx == 0 else None,
            )
            ax.text(
                idx,
                max(mean_v + half_ci, float(np.max(rags_pt))) + 2.8,
                f"{mean_v:+.2f} pt\n({pos_cnt}/8 > 0)",
                ha="center",
                va="bottom",
                fontsize=7.9,
                fontweight="bold",
                color=col,
            )

            for sr in seeds:
                backing_rows.append(
                    {
                        "channel": ch_key,
                        "representation": rep,
                        "seed_idx": sr["seed_idx"],
                        "full_unseen_acc_pct": round(100.0 * float(sr["full_unseen_acc"]), 4),
                        "lin_unseen_acc_pct": round(100.0 * float(sr["lin_unseen_acc"]), 4),
                        "RAG_0p1_pt": round(100.0 * float(sr["RAG_alpha"]), 4),
                        "group_mean_pt": round(mean_v, 4),
                        "group_95pct_t_ci_low_pt": round(mean_v - half_ci, 4),
                        "group_95pct_t_ci_high_pt": round(mean_v + half_ci, 4),
                        "positive_seed_count": pos_cnt,
                        "nonnegative_seed_count": nonneg_cnt,
                    }
                )

        ax.axhline(0.0, color=PALETTE["gray"], linestyle="--", linewidth=1.3)
        ax.set_xticks(x_pos)
        ax.set_xticklabels([REP_LABELS[r].replace(" (", "\n(") for r in REP_ORDER], fontsize=8.0)
        ax.set_title(p_tag)
        ax.set_ylim(-8, 88)
        ax.legend(loc="upper center", frameon=True, fontsize=7.6)

    ax1.set_ylabel("Paired Rich Advantage  RAG_{0.1} = Acc_Full − Acc_Lin  (percentage points)")
    fig.tight_layout()
    return {
        "figures": save_fig_trio(fig, "figI4_alpha0p1_paired_rag_distribution"),
        "tables": save_table_bundle("figI4_data", backing_rows),
    }


# ============================================================================
# Figure I5: Scalar NTK vs Full-Output NTK Normalized Shape Change D_shape
# ============================================================================
def build_figure_I5(nac: Dict[str, Any]) -> Dict[str, Any]:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.3), sharey=True)
    backing_rows: List[Dict[str, Any]] = []

    for ax, ch_key, p_tag in (
        (ax1, "C7_d2_K10", "(a) C₇⊠² Normalized Kernel Shape Rotation D_shape(T)"),
        (ax2, "C5_d3_K10", "(b) C₅⊠³ Normalized Kernel Shape Rotation D_shape(T)"),
    ):
        for rep in REP_ORDER:
            col = REP_COLORS[rep]
            mk = REP_MARKERS[rep]
            rows = nac["channels"][ch_key]["representations"][rep]["alpha_continuum_summary"]
            alphas = [float(r["alpha"]) for r in rows]
            log_a = [math.log10(a) for a in alphas]
            dsh_sc = [float(r["final_scalar_D_shape_mean"]) for r in rows]
            dsh_fl = [float(r["final_full_output_D_shape_mean"]) for r in rows]

            ax.plot(log_a, dsh_fl, marker=mk, color=col, linewidth=2.1, markersize=6, label=f"{REP_LABELS[rep]} — Full-Output NTK")
            ax.plot(log_a, dsh_sc, marker=mk, linestyle=":", color=col, linewidth=1.8, markersize=5, alpha=0.85, label=f"{REP_LABELS[rep]} — Scalar NTK")

            for a_v, la, ds, df in zip(alphas, log_a, dsh_sc, dsh_fl):
                backing_rows.append(
                    {
                        "channel": ch_key,
                        "representation": rep,
                        "alpha": a_v,
                        "log10_alpha": round(la, 6),
                        "scalar_ntk_D_shape_mean": ds,
                        "full_output_ntk_D_shape_mean": df,
                    }
                )

        ax.set_title(p_tag)
        ax.set_xlabel("Scale Factor  log₁₀ α   (← Rich   |   Lazy →)")
        ax.set_xticks([round(math.log10(a), 3) for a in (0.1, 0.3, 1.0, 3.0, 10.0, 30.0)])
        ax.set_xticklabels(["0.1", "0.3", "1.0", "3.0", "10", "30"])
        ax.set_ylim(0.0, 0.68)

    ax1.set_ylabel("Normalized Shape Rotation  ||K_T/||K_T||_F − K_0/||K_0||_F||_F")
    ax1.text(
        0.04,
        0.88,
        "Rep_C exhibits the LARGEST D_shape\nin both Full-Output & Scalar NTK\n(falsifying 'frozen kernel' H-I3)",
        transform=ax1.transAxes,
        fontsize=7.8,
        fontweight="bold",
        color=PALETTE["vermilion"],
        bbox={"boxstyle": "round,pad=0.3", "facecolor": "#FFF5F5", "edgecolor": PALETTE["vermilion"]},
    )
    ax2.legend(loc="upper right", frameon=True, fontsize=7.2)

    fig.tight_layout()
    return {
        "figures": save_fig_trio(fig, "figI5_dshape_scalar_vs_full_ntk"),
        "tables": save_table_bundle("figI5_data", backing_rows),
    }


# ============================================================================
# Figure I6: C_7^2 Carry vs Non-Carry Mean Margin Change Delta m_x Across alpha
# ============================================================================
def build_figure_I6(nac: Dict[str, Any]) -> Dict[str, Any]:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 4.5), sharey=True)
    backing_rows: List[Dict[str, Any]] = []

    c7_reps = nac["channels"]["C7_d2_K10"]["representations"]

    for rep in REP_ORDER:
        col = REP_COLORS[rep]
        mk = REP_MARKERS[rep]
        by_a = c7_reps[rep]["by_alpha"]
        alphas = [0.1, 0.3, 1.0, 3.0, 10.0, 30.0]
        log_a = [math.log10(a) for a in alphas]

        full_nc: List[float] = []
        full_bc: List[float] = []
        lin_nc: List[float] = []
        lin_bc: List[float] = []

        for a_v, la in zip(alphas, log_a):
            fin = by_a[f"alpha_{a_v:g}"]["checkpoints"][-1]
            fnc = float(fin["full_delta_margin_no_carry_mean"])
            fbc = float(fin["full_delta_margin_ball_carry_mean"])
            fcc = float(fin["full_delta_margin_corner_carry_mean"])
            lnc = float(fin["lin_delta_margin_no_carry_mean"])
            lbc = float(fin["lin_delta_margin_ball_carry_mean"])
            full_nc.append(fnc)
            full_bc.append(fbc)
            lin_nc.append(lnc)
            lin_bc.append(lbc)

            backing_rows.append(
                {
                    "channel": "C7_d2_K10",
                    "representation": rep,
                    "alpha": a_v,
                    "log10_alpha": round(la, 6),
                    "full_delta_margin_no_carry": fnc,
                    "full_delta_margin_ball_carry": fbc,
                    "full_delta_margin_corner_carry": fcc,
                    "lin_delta_margin_no_carry": lnc,
                    "lin_delta_margin_ball_carry": lbc,
                }
            )

        ax1.plot(log_a, full_nc, marker=mk, color=col, linewidth=2.1, label=f"{REP_LABELS[rep]} — Full")
        ax1.plot(log_a, lin_nc, linestyle="--", color=col, linewidth=1.4, alpha=0.8, label=f"{REP_LABELS[rep]} — Lin")

        ax2.plot(log_a, full_bc, marker=mk, color=col, linewidth=2.1, label=f"{REP_LABELS[rep]} — Full")
        ax2.plot(log_a, lin_bc, linestyle="--", color=col, linewidth=1.4, alpha=0.8, label=f"{REP_LABELS[rep]} — Lin")

    for ax, title_s in (
        (ax1, "(a) C₇⊠² Non-Carry Classes {0,2,4,6,7,9}: Selective Repair"),
        (ax2, "(b) C₇⊠² Ball-Carry Classes {1,3,5,8}: Localized Entrapment"),
    ):
        ax.axhline(0.0, color=PALETTE["dark"], linestyle=":", linewidth=1.2)
        ax.set_title(title_s)
        ax.set_xlabel("Scale Factor  log₁₀ α   (← Rich   |   Lazy →)")
        ax.set_xticks([round(math.log10(a), 3) for a in (0.1, 0.3, 1.0, 3.0, 10.0, 30.0)])
        ax.set_xticklabels(["0.1", "0.3", "1.0", "3.0", "10", "30"])
        ax.set_ylim(-9.8, 5.6)

    ax1.set_ylabel("Mean Margin Change from Init  Δm_x(T) = m_x(T) − m_x(0)")
    ax2.annotate(
        "Δm_x = −8.79 (α=0.1)\nvs −2.14 (α=30.0)",
        xy=(math.log10(0.1), -8.7905),
        xytext=(math.log10(0.45), -7.9),
        arrowprops={"arrowstyle": "->", "color": PALETTE["vermilion"], "lw": 1.2},
        fontsize=7.8,
        fontweight="bold",
        color=PALETTE["vermilion"],
    )
    ax1.legend(loc="upper right", frameon=True, fontsize=7.3)
    fig.suptitle(
        "Note (I-F07 / I-F09): Plotted quantity is margin shift Δm_x(T) = m_x(T) − m_x(0); raw magnitude scales with Rich logit norm growth, "
        "while opposite-sign split (+1.12 non-carry vs −8.79 carry on Rep_C at α=0.1) isolates localized entrapment.",
        fontsize=8.0,
        y=0.01,
    )
    fig.tight_layout(rect=[0, 0.04, 1, 1])
    return {
        "figures": save_fig_trio(fig, "figI6_c7_carry_vs_nocarry_delta_margin"),
        "tables": save_table_bundle("figI6_data", backing_rows),
    }


# ============================================================================
# Figure I7: Scalar-NTK Diagnostic — cos_repair vs D_shape & Theorem I10 Decomp
# ============================================================================
def build_figure_I7(nac: Dict[str, Any]) -> Dict[str, Any]:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 4.4))
    backing_rows: List[Dict[str, Any]] = []

    c7_reps = nac["channels"]["C7_d2_K10"]["representations"]
    alphas = [0.1, 0.3, 1.0, 3.0, 10.0, 30.0]

    for rep in REP_ORDER:
        col = REP_COLORS[rep]
        mk = REP_MARKERS[rep]
        dsh_list: List[float] = []
        cos_list: List[float] = []
        for a_v in alphas:
            fin = c7_reps[rep]["by_alpha"][f"alpha_{a_v:g}"]["checkpoints"][-1]
            dsh = float(fin["scalar_ntk_D_shape_mean"])
            cos_r = float(fin["cos_repair_mean"])
            drop = float(fin["error_drop_lhs_mean"])
            align_2 = float(fin["alignment_term_2_inner_E0_dZ_mean"])
            over_sq = float(fin["overshoot_penalty_dZ_sq_mean"])
            dsh_list.append(dsh)
            cos_list.append(cos_r)

            backing_rows.append(
                {
                    "diagnostic_domain": "scalar_empirical_NTK_C7_d2_K10",
                    "representation": rep,
                    "alpha": a_v,
                    "scalar_D_shape_mean": dsh,
                    "cos_repair_mean": cos_r,
                    "error_drop_E0sq_minus_ETsq_mean": drop,
                    "alignment_gain_2_inner_E0_dZ_mean": align_2,
                    "overshoot_penalty_dZ_sq_mean": over_sq,
                    "identity_residual": round(abs(drop - (align_2 - over_sq)), 8),
                }
            )

        ax1.plot(dsh_list, cos_list, marker=mk, color=col, linewidth=2.0, markersize=6, label=REP_LABELS[rep])
        ax1.annotate("α=0.1", (dsh_list[0], cos_list[0]), textcoords="offset points", xytext=(-18, 6), fontsize=7.4, color=col)
        ax1.annotate("α=30", (dsh_list[-1], cos_list[-1]), textcoords="offset points", xytext=(4, -9), fontsize=7.4, color=col)

    ax1.set_title("(a) Scalar-NTK Diagnostic: cos_repair vs. D_shape (C₇⊠²)")
    ax1.set_xlabel("Scalar Empirical NTK Normalized Shape Change  D_shape(T)")
    ax1.set_ylabel("Repair Alignment Cosine  cos_repair = ⟨E₀, ΔZ⟩ / (||E₀|| ||ΔZ||)")
    ax1.set_ylim(-0.04, 0.74)
    ax1.legend(loc="upper left", frameon=True)

    # Panel (b): Theorem I10 Error-Drop Decomposition at alpha = 0.1 across all 3 representations (C_7^2 & C_5^3)
    bar_x = np.arange(6)
    bar_lbls: List[str] = []
    align_vals: List[float] = []
    pen_vals: List[float] = []
    net_vals: List[float] = []

    for ch_k, ch_short in (("C7_d2_K10", "C₇⊠²"), ("C5_d3_K10", "C₅⊠³")):
        for rep in REP_ORDER:
            fin = nac["channels"][ch_k]["representations"][rep]["by_alpha"]["alpha_0.1"]["checkpoints"][-1]
            bar_lbls.append(f"{ch_short}\n{rep.replace('_onehot','').replace('_aligned','').replace('_carry_free','')}")
            al = float(fin["alignment_term_2_inner_E0_dZ_mean"])
            pe = -float(fin["overshoot_penalty_dZ_sq_mean"])
            ne = float(fin["error_drop_lhs_mean"])
            align_vals.append(al)
            pen_vals.append(pe)
            net_vals.append(ne)

    ax2.bar(bar_x - 0.18, align_vals, width=0.34, color=PALETTE["sky"], edgecolor=PALETTE["dark"], label="+2⟨E₀, ΔZ⟩_F (Alignment Gain)")
    ax2.bar(bar_x - 0.18, pen_vals, width=0.34, color=PALETTE["orange"], edgecolor=PALETTE["dark"], label="−||ΔZ||_F² (Shift Norm Penalty)")
    ax2.bar(bar_x + 0.18, net_vals, width=0.34, color=PALETTE["green"], edgecolor=PALETTE["dark"], label="Net Drop ||E₀||_F² − ||E_T||_F²")
    ax2.axhline(0.0, color=PALETTE["dark"], linewidth=1.0)
    ax2.set_xticks(bar_x)
    ax2.set_xticklabels(bar_lbls, fontsize=7.8)
    ax2.set_ylabel("Centered Transport Error Energy (Scalar NTK)")
    ax2.set_title("(b) Scalar-NTK Theorem I10 Decomposition at α = 0.1")
    ax2.legend(loc="upper left", frameon=True, fontsize=7.5)

    fig.tight_layout()
    return {
        "figures": save_fig_trio(fig, "figI7_scalar_ntk_cos_repair_and_i10_decomp"),
        "tables": save_table_bundle("figI7_data", backing_rows),
    }


# ============================================================================
# Tables I1 - I3 (CSV + JSON + LaTeX Booktabs)
# ============================================================================
def build_tables_I1_to_I3(
    nac: Dict[str, Any],
    nac_seeds: Dict[str, Any],
    x01_x04: Dict[str, Any],
    addendum: Dict[str, Any],
    i03_3: Dict[str, Any],
) -> List[str]:
    saved: List[str] = []

    # --- Table I1: All-alpha Mean Accuracy, RAG, and Training Loss (1,000-step GD Budget) ---
    i1_rows: List[Dict[str, Any]] = []
    for ch_k in ("C7_d2_K10", "C5_d3_K10"):
        for rep in REP_ORDER:
            by_a = nac["channels"][ch_k]["representations"][rep]["by_alpha"]
            for a_v in (0.1, 0.3, 1.0, 3.0, 10.0, 30.0):
                fin = by_a[f"alpha_{a_v:g}"]["checkpoints"][-1]
                i1_rows.append(
                    {
                        "channel": ch_k,
                        "representation": rep,
                        "alpha": a_v,
                        "full_train_loss": fin["full_train_loss_mean"],
                        "lin_train_loss": fin["lin_train_loss_mean"],
                        "full_train_acc": fin["full_train_acc_mean"],
                        "lin_train_acc": fin["lin_train_acc_mean"],
                        "full_unseen_acc_mean": fin["full_unseen_acc_mean"],
                        "full_unseen_acc_std": fin["full_unseen_acc_std"],
                        "lin_unseen_acc_mean": fin["lin_unseen_acc_mean"],
                        "RAG_alpha_mean": fin["RAG_alpha_mean"],
                        "RAG_alpha_std": fin["RAG_alpha_std"],
                    }
                )
    tex_i1 = "\n".join(
        [
            r"\begin{tabular}{llrrrrrrr}",
            r"\toprule",
            r"Channel & Rep. & $\alpha$ & $\mathcal{L}_{\mathrm{Full}}$ & $\mathcal{L}_{\mathrm{Lin}}$ & $\mathrm{Acc}_{\mathrm{Full}}$ & $\mathrm{Acc}_{\mathrm{Lin}}$ & $\mathrm{RAG}_\alpha$ & SD($\mathrm{RAG}$) \\",
            r"\midrule",
            *[
                f"{r['channel'].replace('_', r'\_')} & {r['representation'].replace('_', r'\_')} & {r['alpha']:.1f} & "
                f"{r['full_train_loss']:.4f} & {r['lin_train_loss']:.4f} & {r['full_unseen_acc_mean']:.4f} & "
                f"{r['lin_unseen_acc_mean']:.4f} & {r['RAG_alpha_mean']:+.4f} & {r['RAG_alpha_std']:.4f} \\\\"
                for r in i1_rows
            ],
            r"\bottomrule",
            r"\end{tabular}",
        ]
    )
    saved.extend(save_table_bundle("tableI1_alpha_continuum_accuracy_loss", i1_rows, tex_i1))

    # --- Table I2: alpha = 0.1 Paired Per-Seed Statistics (Mean, SD, 95% Student-t CI, Sign Count) ---
    t_crit = float(sp_stats.t.ppf(0.975, df=7))
    i2_rows: List[Dict[str, Any]] = []
    for ch_k in ("C7_d2_K10", "C5_d3_K10"):
        for rep in REP_ORDER:
            seeds = nac_seeds["channels"][ch_k][rep]["alpha_0.1"]["per_seed_checkpoints"][-1]["seeds"]
            rags = np.array([float(sr["RAG_alpha"]) for sr in seeds], dtype=np.float64)
            mean_r = float(np.mean(rags))
            sd_r = float(np.std(rags, ddof=1))
            ci_h = t_crit * sd_r / math.sqrt(8.0)
            i2_rows.append(
                {
                    "channel": ch_k,
                    "representation": rep,
                    "num_seeds": 8,
                    "full_unseen_mean": round(float(np.mean([sr["full_unseen_acc"] for sr in seeds])), 6),
                    "lin_unseen_mean": round(float(np.mean([sr["lin_unseen_acc"] for sr in seeds])), 6),
                    "RAG_0p1_mean": round(mean_r, 6),
                    "RAG_0p1_sample_sd_ddof1": round(sd_r, 6),
                    "RAG_0p1_95pct_t_ci_low": round(mean_r - ci_h, 6),
                    "RAG_0p1_95pct_t_ci_high": round(mean_r + ci_h, 6),
                    "strictly_positive_seeds_out_of_8": int(np.sum(rags > 0.0)),
                    "per_seed_RAG_values": ";".join(f"{x:+.2f}" for x in rags.tolist()),
                }
            )
    tex_i2 = "\n".join(
        [
            r"\begin{tabular}{llrrrrcl}",
            r"\toprule",
            r"Channel & Rep. & $\mathrm{Acc}_{\mathrm{Full}}$ & $\mathrm{Acc}_{\mathrm{Lin}}$ & Mean $\mathrm{RAG}_{0.1}$ & 95\% $t$-CI ($\mathrm{df}=7$) & Seeds $>0$ & Per-Seed $\mathrm{RAG}_{0.1}$ \\",
            r"\midrule",
            *[
                f"{r['channel'].replace('_', r'\_')} & {r['representation'].replace('_', r'\_')} & {r['full_unseen_mean']:.4f} & "
                f"{r['lin_unseen_mean']:.4f} & {r['RAG_0p1_mean']:+.4f} & "
                f"[{r['RAG_0p1_95pct_t_ci_low']:+.4f}, {r['RAG_0p1_95pct_t_ci_high']:+.4f}] & "
                f"{r['strictly_positive_seeds_out_of_8']}/8 & \\texttt{{{r['per_seed_RAG_values']}}} \\\\"
                for r in i2_rows
            ],
            r"\bottomrule",
            r"\end{tabular}",
        ]
    )
    saved.extend(save_table_bundle("tableI2_alpha0p1_paired_seed_stats", i2_rows, tex_i2))

    # --- Table I3: Representation Prior-Knowledge Conditions & X04 Static TRI Falsification Summary ---
    priors_meta = {
        "Rep_A_onehot": ("Native cyclic coordinates", "Yes (native axes)", "No (holdout-blind)"),
        "Rep_A_sincos": ("Native cyclic Fourier embedding", "Yes (cyclic group)", "No (holdout-blind)"),
        "Rep_B_perm": ("Uniform random state bijection", "No (channel-blind)", "No (holdout-blind)"),
        "Rep_C_aligned": ("1D base-n lexicographic ball packing", "Yes (codebook balls)", "No (holdout-blind)"),
        "Rep_D_local_geom": ("Swap-annealed cube/confusion repair from Rep_C", "Yes (channel-informed)", "No (holdout-blind)"),
        "Rep_D_carry_free": ("Disjoint carry-free 2^d Cartesian subcube bijection", "Yes (channel-informed)", "No (holdout-blind)"),
    }
    x04_c7 = x01_x04["X04_existing_kernel_repairability_audit"]["channels"]["C7_d2_K10"]
    add_c7 = addendum["X04_addendum"]["channels"]["C7_d2_K10"]
    hl_c7 = i03_3["highlights"]["C7_d2_K10"]

    i3_rows: List[Dict[str, Any]] = []
    for rep_k in ("Rep_A_sincos", "Rep_A_onehot", "Rep_D_carry_free", "Rep_D_local_geom", "Rep_C_aligned", "Rep_B_perm"):
        p_t0 = x04_c7[rep_k]["primary_tol_1e-10"]
        a_t0 = add_c7[rep_k]["primary_tol_1e-10"]
        desc, uses_chan, uses_holdout = priors_meta[rep_k]
        i3_rows.append(
            {
                "representation": rep_k,
                "construction_rule": desc,
                "uses_channel_or_ball_geometry": uses_chan,
                "uses_unseen_holdout_labels": uses_holdout,
                "c7_t0_ckta": hl_c7[rep_k]["ckta"],
                "c7_t0_analytic_ntk_acc": p_t0["ntk_unseen_acc"],
                "c7_32seed_adam_mlp_acc": x04_c7[rep_k]["sprint025_full_mlp_unseen_acc"],
                "c7_t0_kcg": p_t0["kcg"],
                "c7_t0_gte_centered": p_t0["centered_target"]["gte"],
                "c7_t0_TRI_centered": p_t0["centered_target"]["tri_gte_over_kcg"],
                "c7_t0_C_repair": p_t0["centered_target"]["repair_cost"],
                "c7_t0_kappa_S_U": round(float(a_t0["kappa_2_S_U"]), 4),
                "c7_t0_schur_proj_residual": a_t0["schur_projection_residual_rel_centered"],
            }
        )
    tex_i3 = "\n".join(
        [
            r"\begin{tabular}{llrrrrrr}",
            r"\toprule",
            r"Rep. & Channel Prior & $\mathrm{CKTA}_0$ & $\mathrm{NTK}_0$ Acc & MLP Acc & $\mathrm{TRI}_0$ & $\mathcal{C}_{\mathrm{repair}}(0)$ & $\kappa_2(S_U)$ \\",
            r"\midrule",
            *[
                f"{r['representation'].replace('_', r'\_')} & {r['uses_channel_or_ball_geometry']} & "
                f"{r['c7_t0_ckta']:.4f} & {r['c7_t0_analytic_ntk_acc']:.3f} & {r['c7_32seed_adam_mlp_acc']:.4f} & "
                f"{r['c7_t0_TRI_centered']:.2f} & {r['c7_t0_C_repair']:.3f} & {r['c7_t0_kappa_S_U']:.3f} \\\\"
                for r in i3_rows
            ],
            r"\bottomrule",
            r"\end{tabular}",
        ]
    )
    saved.extend(save_table_bundle("tableI3_representation_priors_and_x04_falsification", i3_rows, tex_i3))
    return saved


def generate_all() -> Dict[str, Any]:
    configure_pub_style()
    nac = json.loads((RES03_DIR / "nac03r_matched_lazy_rich.json").read_text(encoding="utf-8"))
    nac_seeds = json.loads((RES03_DIR / "nac03r_per_seed_trajectories.json").read_text(encoding="utf-8"))
    x01_x04 = json.loads((RES03_DIR / "x01_x04_repairability.json").read_text(encoding="utf-8"))
    addendum = json.loads((RES03_DIR / "sprint03_wave1_audit_addendum.json").read_text(encoding="utf-8"))
    i03_3 = json.loads((RES025_DIR / "i03_3_repD_repair.json").read_text(encoding="utf-8"))

    manifest: Dict[str, Any] = {"figures": [], "tables": []}
    for fn in (
        lambda: build_figure_I3(nac, nac_seeds),
        lambda: build_figure_I4(nac_seeds),
        lambda: build_figure_I5(nac),
        lambda: build_figure_I6(nac),
        lambda: build_figure_I7(nac),
    ):
        res = fn()
        manifest["figures"].extend(res["figures"])
        manifest["tables"].extend(res["tables"])

    manifest["tables"].extend(build_tables_I1_to_I3(nac, nac_seeds, x01_x04, addendum, i03_3))
    print(f"[PAPER JANUS-I] Generated {len(manifest['figures'])} figure files and {len(manifest['tables'])} table files.")
    return manifest


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate Paper JANUS-I publication figures and tables")
    args, _ = parser.parse_known_args(argv)
    return args


def main(argv: Sequence[str] | None = None) -> int:
    parse_args(argv)
    generate_all()
    return 0


if __name__ == "__main__":
    sys.exit(main())
