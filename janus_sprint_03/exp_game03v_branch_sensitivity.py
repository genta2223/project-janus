#!/usr/bin/env python3
"""Project JANUS Sprint 03 Final Closure (`exp_game03v_branch_sensitivity.py`): Branch Sensitivity Audit (`GAME-03V-BRANCH`).

Colab GPU Experiment (`GAME-03V-BRANCH` — Multi-QRE Branch Sensitivity & Exact Rational DP Interval):
  Strictly reconstructs the exact pre-registered 100-game control cohort of
  `(independent_random, n=4, m=3, beta=18)` from `GAME-03V` (zero new game generation; identical
  seeds `20261210` and `CONTROL_SAMPLE_SEED = 20261211`).

  For each of the 100 control games:
    1. Runs all 3 solvers without relaxing `(fp_err < 1e-6) & (logit_res_norm < 1e-5)`:
         - `original_solver`            (exact `GAME-03A` solver, start_index = 0)
         - `method_B_beta_continuation` (discrete homotopy beta = 0 -> 1 -> 2 -> 4 -> 6 -> 9 -> 12 -> 15 -> 18)
         - `method_A_multistart18`      (18 deterministic initializations: uniform + original + 16 fixed-seed)
    2. Merges duplicates strictly by probability Linf distance `||p_i* - p_j*||_inf <= 1e-3` and saves
       EVERY distinct QRE root without exception (zero filtering or selection by anomaly/stability).
    3. Evaluates every discovered root across all 3 dynamics
       (`logit_br`, `entropy_regularized_natural_pg`, `entropy_regularized_softmax_pg`), recording:
         - `game_index`, `root_index`, `root_probability_vector`, `source_solver`, `source_start_index`
         - `probability_residual`, `tangent_logit_residual`
         - `semi_boundary`, `min_sensitivity_eigenvalue`, `spectral_gap` (cancellation-free via L_q_bal),
           `stability_regime` (`strong_margin_stable`, `near_critical_stable`, `numerically_unresolved`, `unstable`)
         - `G80_plus`, `G100_plus`, `anomaly_h80`, `anomaly_h100`, `whitened_transient_gain`.

  Primary Analyses (`<out_dir>/game03v_branch_sensitivity.json`):
    1. Original vs Method B Inter-Branch Agreement & 6x6 State Transition Table:
         - Saturation agreement C_semi, stability agreement C_stable, joint-stable anomaly agreement C_anom
         - Full 6x6 transition matrix across:
             (`unstable`, `stable_nonsemi_normal`, `stable_nonsemi_anom`,
              `stable_semi_normal`, `stable_semi_anom`, `numerically_unresolved`)
           evaluated on both `strong_margin_rho_lt_0p98_h80` and `unfiltered_stable_rho_lt_1_h100`
           (reported for all Method-B-converged pairs N=77 and the branch-switched subset N=63).
    2. Exact Rational Dynamic Programming (`fractions.Fraction`, zero float comparison) for the
       Observed-Branch Sensitivity Interval `[R_min^found, R_max^found]`:
         - Extracts achievable `(a, s) in {(0,0), (0,1), (1,1)}` per game across all discovered roots,
           enumerates 100% of reachable `(A, S)` states over the 100 games, and computes exact
           `Fraction` bounds `[R_min^found, R_max^found]` over `S > 0` (plus reachable state counts
           and `empty_cohort_selection_possible` check) for both `rho < 0.98` and `rho < 1`.

  Outputs:
    - `<out_dir>/game03v_branch_sensitivity.json`  (agreement rates, 6x6 transition matrices, exact Fraction DP)
    - `<out_dir>/game03v_branch_root_records.json` (all 100 control games x all discovered QRE roots)

Includes Colab T4 cuSOLVER CPU fallback patch on `torch.linalg.solve` at module load.
Strict compliance: zero `assert` statements; `parse_known_args()` support.
"""

from __future__ import annotations

import argparse
from fractions import Fraction
import json
import pathlib
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
import torch

# ============================================================================
# Colab T4 cuSOLVER Fallback Patch for `torch.linalg.solve`
# ============================================================================
_ORIG_TORCH_LINALG_SOLVE = torch.linalg.solve


def _t4_safe_linalg_solve(A: torch.Tensor, B: torch.Tensor, *, left: bool = True) -> torch.Tensor:
    if A.is_cuda:
        try:
            return _ORIG_TORCH_LINALG_SOLVE(A, B, left=left)
        except RuntimeError:
            res_cpu = _ORIG_TORCH_LINALG_SOLVE(A.detach().cpu(), B.detach().cpu(), left=left)
            return res_cpu.to(device=A.device, dtype=res_cpu.dtype)
    return _ORIG_TORCH_LINALG_SOLVE(A, B, left=left)


torch.linalg.solve = _t4_safe_linalg_solve

THIS_DIR = pathlib.Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

import exp_game03a_normal_form as g03a  # noqa: E402
import exp_game03s_stageB_population as g03sb  # noqa: E402
import exp_game03v_solver_bias as g03v  # noqa: E402

DEFAULT_OUT_DIR = "/content/drive/MyDrive/project_janus/sprint_03/results"

STATES_6: Tuple[str, ...] = (
    "unstable",
    "stable_nonsemi_normal",
    "stable_nonsemi_anom",
    "stable_semi_normal",
    "stable_semi_anom",
    "numerically_unresolved",
)


def require(cond: bool, msg: str) -> None:
    if not cond:
        raise RuntimeError(f"[GAME-03V-BRANCH CHECK FAILED] {msg}")


# ============================================================================
# Root Deduplication & Full Per-Root 3-Dynamics Evaluation
# ============================================================================
def stability_regime_label_from_gap(gap: float) -> str:
    if gap > 0.02:
        return "strong_margin_stable"
    if gap >= g03sb.UNRESOLVED_TOL:
        return "near_critical_stable"
    if abs(gap) < g03sb.UNRESOLVED_TOL:
        return "numerically_unresolved"
    return "unstable"


def classify_6state(semi_boundary: bool, stability_regime: str, is_anom: bool, criterion: str) -> str:
    """Map a root's metrics into one of the 6 mutually-exclusive transition-table states.

    Args:
      criterion:
        - `"strong_margin_rho_lt_0p98_h80"`: target stable = `strong_margin_stable` (rho < 0.98);
          `numerically_unresolved` kept separate; `near_critical_stable` & `unstable` -> non-strong (`unstable` bin).
        - `"unfiltered_stable_rho_lt_1_h100"`: target stable = `strong_margin_stable | near_critical_stable` (rho < 1).
    """
    if stability_regime == "numerically_unresolved":
        return "numerically_unresolved"

    if criterion == "strong_margin_rho_lt_0p98_h80":
        is_st = stability_regime == "strong_margin_stable"
    elif criterion == "unfiltered_stable_rho_lt_1_h100":
        is_st = stability_regime in ("strong_margin_stable", "near_critical_stable")
    else:
        raise RuntimeError(f"Unknown criterion: {criterion}")

    if not is_st:
        return "unstable"
    if semi_boundary:
        return "stable_semi_anom" if is_anom else "stable_semi_normal"
    return "stable_nonsemi_anom" if is_anom else "stable_nonsemi_normal"


def collect_distinct_qre_roots_for_control(
    ctrl_idx_np: np.ndarray,
    p_orig_ctrl_np: np.ndarray,
    fp_orig_ctrl_np: np.ndarray,
    lr_orig_ctrl_np: np.ndarray,
    res_B_ctrl: Dict[str, Any],
    res_A_ctrl: Dict[str, Any],
    tol_linf: float = g03v.BRANCH_DIFF_LINFTY_TOL,
) -> Tuple[List[Dict[str, Any]], List[Optional[int]]]:
    """Collect and deduplicate all converged QRE roots across Original, Method B, and Method A (18 starts).

    Deterministic discovery order per game:
      1. `original_solver` (start_index=0) -> always `root_index = 0`
      2. `method_B_beta_continuation` (start_index=0) -> matched to existing root within `<= tol_linf` or appended
      3. `method_A_multistart18` (start_index=0..17) -> matched to first existing root within `<= tol_linf` or appended.

    Returns:
      flat_roots              : list of root metadata dicts across all 100 control games
      method_B_root_idx_by_ci : for each ci in 0..99, `root_index` matched/created by Method B (or None if non-converged)
    """
    pB_np = res_B_ctrl["p_star"].detach().cpu().numpy()
    fpB_np = res_B_ctrl["fp_err"].detach().cpu().numpy()
    lrB_np = res_B_ctrl["logit_res"].detach().cpu().numpy()
    convB_np = res_B_ctrl["converged"].detach().cpu().numpy()

    pA_np = res_A_ctrl["p_starts"].detach().cpu().numpy()          # (18, 100, 4, 3)
    fpA_np = res_A_ctrl["fp_err_starts"].detach().cpu().numpy()    # (18, 100)
    lrA_np = res_A_ctrl["logit_res_starts"].detach().cpu().numpy() # (18, 100)
    convA_np = res_A_ctrl["converged_starts"].detach().cpu().numpy()

    flat_roots: List[Dict[str, Any]] = []
    method_B_root_idx_by_ci: List[Optional[int]] = []

    for ci in range(len(ctrl_idx_np)):
        g_idx = int(ctrl_idx_np[ci])
        game_roots: List[Dict[str, Any]] = []

        def find_or_add(
            p_cand: np.ndarray,
            fp_val: float,
            lr_val: float,
            solver_name: str,
            start_idx: int,
        ) -> int:
            for r_obj in game_roots:
                dist = float(np.max(np.abs(p_cand - r_obj["_p_np"])))
                if dist <= tol_linf:
                    r_obj["discovered_by_sources"].append(
                        {
                            "solver": solver_name,
                            "start_index": start_idx,
                            "linf_to_canonical_root": dist,
                            "probability_residual": fp_val,
                            "tangent_logit_residual": lr_val,
                        }
                    )
                    return int(r_obj["root_index"])

            new_r_idx = len(game_roots)
            linf_orig = 0.0 if new_r_idx == 0 else float(np.max(np.abs(p_cand - game_roots[0]["_p_np"])))
            game_roots.append(
                {
                    "control_position": ci,
                    "game_index": g_idx,
                    "root_index": new_r_idx,
                    "_p_np": p_cand.copy(),
                    "root_probability_vector": [[float(x) for x in row] for row in p_cand.tolist()],
                    "source_solver": solver_name,
                    "source_start_index": start_idx,
                    "probability_residual": fp_val,
                    "tangent_logit_residual": lr_val,
                    "linf_distance_from_original_root": linf_orig,
                    "discovered_by_sources": [
                        {
                            "solver": solver_name,
                            "start_index": start_idx,
                            "linf_to_canonical_root": 0.0,
                            "probability_residual": fp_val,
                            "tangent_logit_residual": lr_val,
                        }
                    ],
                }
            )
            return new_r_idx

        # 1. Original solver (guaranteed converged on control cohort)
        r0 = find_or_add(
            p_cand=p_orig_ctrl_np[ci],
            fp_val=float(fp_orig_ctrl_np[ci]),
            lr_val=float(lr_orig_ctrl_np[ci]),
            solver_name="original_solver",
            start_idx=0,
        )
        require(r0 == 0, "Original root must have root_index == 0")

        # 2. Method B (homotopy beta-continuation)
        if bool(convB_np[ci]):
            rb = find_or_add(
                p_cand=pB_np[ci],
                fp_val=float(fpB_np[ci]),
                lr_val=float(lrB_np[ci]),
                solver_name="method_B_beta_continuation",
                start_idx=0,
            )
            method_B_root_idx_by_ci.append(rb)
        else:
            method_B_root_idx_by_ci.append(None)

        # 3. Method A (18 deterministic starts)
        for k in range(18):
            if bool(convA_np[k, ci]):
                find_or_add(
                    p_cand=pA_np[k, ci],
                    fp_val=float(fpA_np[k, ci]),
                    lr_val=float(lrA_np[k, ci]),
                    solver_name="method_A_multistart18",
                    start_idx=k,
                )

        flat_roots.extend(game_roots)

    return flat_roots, method_B_root_idx_by_ci


def evaluate_all_discovered_roots_batched(
    A_all: torch.Tensor,
    flat_roots: List[Dict[str, Any]],
    beta: float,
    U_m: torch.Tensor,
    Q_delta: torch.Tensor,
) -> List[Dict[str, Any]]:
    """Evaluate all discovered roots in a single batched GPU pass across all 3 dynamics."""
    dev = A_all.device
    num_roots = len(flat_roots)
    require(num_roots > 0, "No roots discovered")

    g_indices_t = torch.tensor([r["game_index"] for r in flat_roots], dtype=torch.long, device=dev)
    p_stack_np = np.stack([r["_p_np"] for r in flat_roots], axis=0)  # (R_tot, 4, 3)
    p_roots_t = torch.tensor(p_stack_np, dtype=torch.float64, device=dev)
    A_roots_t = A_all[g_indices_t]

    min_mode_p = np.min(p_stack_np, axis=(1, 2))
    max_player_slack = np.max(1.0 - np.max(p_stack_np, axis=2), axis=1)
    semi_np = (min_mode_p < 1e-3) & (max_player_slack >= 1e-3)

    _, Dg = g03a.eval_expected_payoff_and_jacobian(A_roots_t, p_roots_t)
    S_tan, S_half, B_tan = g03a.build_tangent_operators_batched(p_roots_t, Dg, U_m, Q_delta)

    dyn_metrics_by_name: Dict[str, Dict[str, np.ndarray]] = {}
    s_min_shared: Optional[np.ndarray] = None

    for cdyn in g03a.CANONICAL_DYNAMICS:
        gaps, rho_vals, s_min = g03sb.compute_balanced_gap_and_smin_batched(
            p_conv=p_roots_t,
            S_tan=S_tan,
            S_half=S_half,
            B_tan=B_tan,
            U_m=U_m,
            beta=beta,
            cdyn=cdyn,
        )
        if s_min_shared is None:
            s_min_shared = s_min

        J_tan, H_whiten = g03a.tangent_jacobian_and_whitened_H(
            S_tan=S_tan, S_half=S_half, B_tan=B_tan, beta=beta, dyn_name=cdyn
        )
        g80 = g03sb.batched_transient_gain_only(J_tan, horizon=80)
        g100 = g03sb.batched_transient_gain_only(J_tan, horizon=100)
        w100 = g03sb.batched_transient_gain_only(H_whiten, horizon=100)
        w80 = g03sb.batched_transient_gain_only(H_whiten, horizon=80)

        dyn_metrics_by_name[cdyn] = {
            "gaps": gaps,
            "rho": rho_vals,
            "g80": g80,
            "g100": g100,
            "w80": w80,
            "w100": w100,
        }

    require(s_min_shared is not None, "Missing min_sensitivity_eigenvalue")
    enriched_records: List[Dict[str, Any]] = []
    for idx, r_raw in enumerate(flat_roots):
        rec = {k: v for k, v in r_raw.items() if k != "_p_np"}
        rec["semi_boundary"] = bool(semi_np[idx])
        rec["min_sensitivity_eigenvalue"] = float(s_min_shared[idx])

        dyn_dict: Dict[str, Any] = {}
        for cdyn in g03a.CANONICAL_DYNAMICS:
            dm = dyn_metrics_by_name[cdyn]
            gap_v = float(dm["gaps"][idx])
            rho_v = float(dm["rho"][idx])
            reg_lbl = stability_regime_label_from_gap(gap_v)
            g80_v = float(dm["g80"][idx])
            g100_v = float(dm["g100"][idx])
            w100_v = float(dm["w100"][idx])
            w80_v = float(dm["w80"][idx])

            dyn_dict[cdyn] = {
                "spectral_gap": gap_v,
                "rho": rho_v,
                "stability_regime": reg_lbl,
                "G80_plus": g80_v,
                "G100_plus": g100_v,
                "anomaly_h80": bool(g80_v > 5.0),
                "anomaly_h100": bool(g100_v > 5.0),
                "whitened_transient_gain": w100_v,
                "whitened_G80_plus": w80_v,
                "whitened_G_H_max1": max(1.0, w100_v),
            }
        rec["dynamics"] = dyn_dict
        enriched_records.append(rec)

    return enriched_records


# ============================================================================
# Analysis 1: Original vs Method B Inter-Branch Agreement & 6x6 Transition Matrix
# ============================================================================
def analyze_original_vs_method_B_pairs(
    roots_by_ci: List[List[Dict[str, Any]]],
    method_B_root_idx_by_ci: List[Optional[int]],
    cdyn: str,
    criterion: str,
    only_branch_switched: bool,
) -> Dict[str, Any]:
    state_to_pos = {s: i for i, s in enumerate(STATES_6)}
    mat_6x6 = [[0 for _ in range(6)] for _ in range(6)]

    n_pairs = 0
    semi_agree = 0
    stable_agree = 0
    regime4_agree = 0
    both_stable_count = 0
    both_stable_anom_agree = 0
    both_stable_semi_count = 0
    both_stable_semi_anom_agree = 0
    state6_exact_agree = 0

    anom_key = "anomaly_h80" if criterion == "strong_margin_rho_lt_0p98_h80" else "anomaly_h100"

    for ci, r_list in enumerate(roots_by_ci):
        rb_idx = method_B_root_idx_by_ci[ci]
        if rb_idx is None:
            continue
        if only_branch_switched and rb_idx == 0:
            continue

        r_orig = r_list[0]
        r_mb = r_list[rb_idx]
        d_orig = r_orig["dynamics"][cdyn]
        d_mb = r_mb["dynamics"][cdyn]

        s6_orig = classify_6state(
            semi_boundary=bool(r_orig["semi_boundary"]),
            stability_regime=str(d_orig["stability_regime"]),
            is_anom=bool(d_orig[anom_key]),
            criterion=criterion,
        )
        s6_mb = classify_6state(
            semi_boundary=bool(r_mb["semi_boundary"]),
            stability_regime=str(d_mb["stability_regime"]),
            is_anom=bool(d_mb[anom_key]),
            criterion=criterion,
        )

        mat_6x6[state_to_pos[s6_orig]][state_to_pos[s6_mb]] += 1
        n_pairs += 1

        if bool(r_orig["semi_boundary"]) == bool(r_mb["semi_boundary"]):
            semi_agree += 1
        if str(d_orig["stability_regime"]) == str(d_mb["stability_regime"]):
            regime4_agree += 1
        if s6_orig == s6_mb:
            state6_exact_agree += 1

        st_orig = s6_orig not in ("unstable", "numerically_unresolved")
        st_mb = s6_mb not in ("unstable", "numerically_unresolved")
        if st_orig == st_mb:
            stable_agree += 1

        if st_orig and st_mb:
            both_stable_count += 1
            if bool(d_orig[anom_key]) == bool(d_mb[anom_key]):
                both_stable_anom_agree += 1

            if bool(r_orig["semi_boundary"]) and bool(r_mb["semi_boundary"]):
                both_stable_semi_count += 1
                if bool(d_orig[anom_key]) == bool(d_mb[anom_key]):
                    both_stable_semi_anom_agree += 1

    total_in_matrix = sum(sum(row) for row in mat_6x6)
    require(total_in_matrix == n_pairs, f"6x6 transition matrix sum mismatch: {total_in_matrix} != {n_pairs}")

    def rate_or_na(num: int, den: int) -> Any:
        return round(num / float(den), 6) if den > 0 else "NA_EMPTY_COHORT"

    labeled_6x6 = {
        STATES_6[r]: {STATES_6[c]: mat_6x6[r][c] for c in range(6)} for r in range(6)
    }

    return {
        "N_paired_games": n_pairs,
        "only_branch_switched_subset": only_branch_switched,
        "C_semi_saturation_agreement": rate_or_na(semi_agree, n_pairs),
        "C_semi_numerator": semi_agree,
        "C_stable_target_stability_agreement": rate_or_na(stable_agree, n_pairs),
        "C_stable_numerator": stable_agree,
        "C_regime4_exact_stability_agreement": rate_or_na(regime4_agree, n_pairs),
        "C_anom_among_both_target_stable": rate_or_na(both_stable_anom_agree, both_stable_count),
        "both_target_stable_count": both_stable_count,
        "both_target_stable_anom_agree_count": both_stable_anom_agree,
        "C_anom_among_both_target_stable_and_semi": rate_or_na(
            both_stable_semi_anom_agree, both_stable_semi_count
        ),
        "both_target_stable_and_semi_count": both_stable_semi_count,
        "both_target_stable_and_semi_anom_agree_count": both_stable_semi_anom_agree,
        "C_state6_full_classification_agreement": rate_or_na(state6_exact_agree, n_pairs),
        "states_order": list(STATES_6),
        "transition_matrix_6x6_counts": mat_6x6,
        "transition_table_6x6_labeled_orig_to_methodB": labeled_6x6,
    }


# ============================================================================
# Analysis 2: Exact `fractions.Fraction` Dynamic Programming over Discovered Roots
# ============================================================================
def run_exact_fraction_dp_branch_interval(
    roots_by_ci: List[List[Dict[str, Any]]],
    method_B_root_idx_by_ci: List[Optional[int]],
    cdyn: str,
    criterion: str,
    require_semi_boundary: bool = True,
) -> Dict[str, Any]:
    """Compute exact rational Observed-Branch Sensitivity Interval [R_min^found, R_max^found]
    via Dynamic Programming over achievable (a, s) in {(0, 0), (0, 1), (1, 1)} per game, using
    `fractions.Fraction` exclusively for all ratio comparisons (zero float comparisons).
    """
    anom_key = "anomaly_h80" if criterion == "strong_margin_rho_lt_0p98_h80" else "anomaly_h100"

    def root_pair_as(r_obj: Dict[str, Any]) -> Tuple[int, int]:
        d_obj = r_obj["dynamics"][cdyn]
        reg = str(d_obj["stability_regime"])
        if criterion == "strong_margin_rho_lt_0p98_h80":
            is_st = reg == "strong_margin_stable"
        elif criterion == "unfiltered_stable_rho_lt_1_h100":
            is_st = reg in ("strong_margin_stable", "near_critical_stable")
        else:
            raise RuntimeError(f"Unknown criterion: {criterion}")

        in_denom = is_st and (bool(r_obj["semi_boundary"]) if require_semi_boundary else True)
        if not in_denom:
            return (0, 0)
        return (1, 1) if bool(d_obj[anom_key]) else (0, 1)

    reachable: Set[Tuple[int, int]] = {(0, 0)}
    games_with_multiple_as_outcomes = 0
    orig_A = 0
    orig_S = 0
    mb_fallback_orig_A = 0
    mb_fallback_orig_S = 0

    for ci, r_list in enumerate(roots_by_ci):
        # Baseline single-branch reference: Original solver (root 0)
        a0, s0 = root_pair_as(r_list[0])
        orig_A += a0
        orig_S += s0

        # Principal-branch reference: Method B if converged on ci, else Original root 0
        rb_idx = method_B_root_idx_by_ci[ci]
        ab, sb = root_pair_as(r_list[rb_idx if rb_idx is not None else 0])
        mb_fallback_orig_A += ab
        mb_fallback_orig_S += sb

        omega_i: Set[Tuple[int, int]] = {root_pair_as(r_item) for r_item in r_list}
        if len(omega_i) > 1:
            games_with_multiple_as_outcomes += 1

        next_reachable: Set[Tuple[int, int]] = set()
        for A_prev, S_prev in reachable:
            for da, ds in omega_i:
                next_reachable.add((A_prev + da, S_prev + ds))
        reachable = next_reachable

    empty_cohort_possible = (0, 0) in reachable
    positive_S_states = sorted([st for st in reachable if st[1] > 0])

    orig_frac: Optional[Fraction] = Fraction(orig_A, orig_S) if orig_S > 0 else None
    mb_frac: Optional[Fraction] = (
        Fraction(mb_fallback_orig_A, mb_fallback_orig_S) if mb_fallback_orig_S > 0 else None
    )

    if not positive_S_states:
        return {
            "num_games_in_dp": len(roots_by_ci),
            "games_with_multiple_achievable_as_outcomes": games_with_multiple_as_outcomes,
            "total_reachable_AS_states": len(reachable),
            "positive_S_reachable_AS_states": 0,
            "empty_cohort_S_eq_0_selection_possible": empty_cohort_possible,
            "R_min_found_fraction": "NA_EMPTY_COHORT",
            "R_max_found_fraction": "NA_EMPTY_COHORT",
            "interval_width_fraction": "NA_EMPTY_COHORT",
            "R_min_found_float": "NA_EMPTY_COHORT",
            "R_max_found_float": "NA_EMPTY_COHORT",
            "interval_width_float": "NA_EMPTY_COHORT",
            "original_branch_AS": [orig_A, orig_S],
            "original_branch_rate_fraction": str(orig_frac) if orig_frac is not None else "NA_EMPTY_COHORT",
        }

    min_frac: Optional[Fraction] = None
    max_frac: Optional[Fraction] = None
    min_attaining_states: List[List[int]] = []
    max_attaining_states: List[List[int]] = []

    for A_val, S_val in positive_S_states:
        q_frac = Fraction(A_val, S_val)
        if min_frac is None or q_frac < min_frac:
            min_frac = q_frac
            min_attaining_states = [[A_val, S_val]]
        elif q_frac == min_frac:
            min_attaining_states.append([A_val, S_val])

        if max_frac is None or q_frac > max_frac:
            max_frac = q_frac
            max_attaining_states = [[A_val, S_val]]
        elif q_frac == max_frac:
            max_attaining_states.append([A_val, S_val])

    require(min_frac is not None and max_frac is not None, "DP min/max Fraction missing")
    if orig_frac is not None:
        require(
            min_frac <= orig_frac <= max_frac,
            f"Original branch rate {orig_frac} fell outside DP [R_min, R_max]=[{min_frac}, {max_frac}]",
        )
    if mb_frac is not None:
        require(
            min_frac <= mb_frac <= max_frac,
            f"Method B branch rate {mb_frac} fell outside DP [R_min, R_max]=[{min_frac}, {max_frac}]",
        )

    width_frac = max_frac - min_frac
    s_values = [st[1] for st in positive_S_states]

    return {
        "num_games_in_dp": len(roots_by_ci),
        "games_with_multiple_achievable_as_outcomes": games_with_multiple_as_outcomes,
        "total_reachable_AS_states": len(reachable),
        "positive_S_reachable_AS_states": len(positive_S_states),
        "empty_cohort_S_eq_0_selection_possible": empty_cohort_possible,
        "reachable_denominator_S_min_max": [min(s_values), max(s_values)],
        "R_min_found_fraction": f"{min_frac.numerator}/{min_frac.denominator}",
        "R_max_found_fraction": f"{max_frac.numerator}/{max_frac.denominator}",
        "interval_width_fraction": f"{width_frac.numerator}/{width_frac.denominator}",
        "R_min_found_float": round(float(min_frac), 6),
        "R_max_found_float": round(float(max_frac), 6),
        "interval_width_float": round(float(width_frac), 6),
        "R_min_attaining_AS_states": min_attaining_states,
        "R_max_attaining_AS_states": max_attaining_states,
        "original_branch_AS": [orig_A, orig_S],
        "original_branch_rate_fraction": (
            f"{orig_frac.numerator}/{orig_frac.denominator}" if orig_frac is not None else "NA_EMPTY_COHORT"
        ),
        "original_branch_rate_float": round(float(orig_frac), 6) if orig_frac is not None else "NA_EMPTY_COHORT",
        "methodB_or_orig_fallback_AS": [mb_fallback_orig_A, mb_fallback_orig_S],
        "methodB_or_orig_fallback_rate_fraction": (
            f"{mb_frac.numerator}/{mb_frac.denominator}" if mb_frac is not None else "NA_EMPTY_COHORT"
        ),
        "methodB_or_orig_fallback_rate_float": (
            round(float(mb_frac), 6) if mb_frac is not None else "NA_EMPTY_COHORT"
        ),
    }


def run_experiment(
    out_dir: str = DEFAULT_OUT_DIR,
    num_games: int = 1000,
    control_size: int = 100,
    seed: int = 20261210,
) -> Dict[str, Any]:
    t0 = time.time()
    out_path = pathlib.Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    n, m, beta = 4, 3, g03v.BETA_TARGET
    d_tan = n * (m - 1)
    U_m, Q_delta = g03a.build_block_tangent_basis(n=n, m=m, device=device)

    # Exact dataset & pre-registered 100-game control cohort reconstruction from GAME-03V
    cond_seed = seed + 1009 * g03v.COND_IDX_4_3_18 + 97 * n + 31 * m
    A_all = g03a.sample_payoff_tensors(
        family="independent_random", batch_size=num_games, n=n, m=m, seed=cond_seed, device=device
    )

    gen_orig = torch.Generator(device="cpu")
    gen_orig.manual_seed(70000 + g03v.COND_IDX_4_3_18)
    orig_init_xi_all = (0.05 * torch.randn((num_games, d_tan), generator=gen_orig, dtype=torch.float64)).to(device)

    p_orig, _, fp_orig, lr_orig, _ = g03a.solve_qre_batched(
        A=A_all, beta=beta, U_m=U_m, Q_delta=Q_delta, seed_offset=g03v.COND_IDX_4_3_18
    )
    conv_orig_mask = ((fp_orig < 1e-6) & (lr_orig < 1e-5)).detach().cpu().numpy()
    orig_succ_idx = np.nonzero(conv_orig_mask)[0]
    n_orig_succ = int(orig_succ_idx.size)
    n_orig_fail = int(num_games - n_orig_succ)

    actual_ctrl_size = min(control_size, n_orig_succ)
    rng_ctrl = np.random.default_rng(g03v.CONTROL_SAMPLE_SEED)
    ctrl_idx_np = np.sort(rng_ctrl.choice(orig_succ_idx, size=actual_ctrl_size, replace=False))
    t_ctrl = torch.tensor(ctrl_idx_np, dtype=torch.long, device=device)

    print(
        f"[GAME-03V-BRANCH] device={device} | reconstructed control cohort N={actual_ctrl_size} "
        f"from orig_solved={n_orig_succ} (orig_failed={n_orig_fail})"
    )

    # Run Method A (18 starts) and Method B (discrete beta-continuation) on the 100 control games
    res_A_ctrl = g03v.run_method_A_multistart_18(
        A_sub=A_all[t_ctrl],
        orig_init_xi_sub=orig_init_xi_all[t_ctrl],
        beta=beta,
        U_m=U_m,
        Q_delta=Q_delta,
    )
    res_B_ctrl = g03v.run_method_B_beta_continuation(A_sub=A_all[t_ctrl], U_m=U_m, Q_delta=Q_delta)

    flat_roots_raw, method_B_root_idx_by_ci = collect_distinct_qre_roots_for_control(
        ctrl_idx_np=ctrl_idx_np,
        p_orig_ctrl_np=p_orig[t_ctrl].detach().cpu().numpy(),
        fp_orig_ctrl_np=fp_orig[t_ctrl].detach().cpu().numpy(),
        lr_orig_ctrl_np=lr_orig[t_ctrl].detach().cpu().numpy(),
        res_B_ctrl=res_B_ctrl,
        res_A_ctrl=res_A_ctrl,
        tol_linf=g03v.BRANCH_DIFF_LINFTY_TOL,
    )

    # Cross-check exact reproducibility with saved `game03v_solver_bias.json` if present
    g03v_json_path = out_path / "game03v_solver_bias.json"
    if g03v_json_path.is_file():
        d_v_ref = json.loads(g03v_json_path.read_text(encoding="utf-8"))
        c_audit_ref = d_v_ref["control_100_branch_multiplicity_audit"]
        mb_conv_cnt = sum(1 for r_idx in method_B_root_idx_by_ci if r_idx is not None)
        mb_diff_cnt = sum(1 for r_idx in method_B_root_idx_by_ci if (r_idx is not None and r_idx != 0))
        require(
            len(flat_roots_raw) == int(round(c_audit_ref["mean_distinct_QRE_branches_discovered_per_control_game"] * actual_ctrl_size))
            and mb_conv_cnt == int(c_audit_ref["method_B_converged_on_control"])
            and mb_diff_cnt == int(c_audit_ref["method_B_converged_to_different_QRE_branch_count"]),
            "Control branch discovery counts did not match saved game03v_solver_bias.json!",
        )

    enriched_roots = evaluate_all_discovered_roots_batched(
        A_all=A_all, flat_roots=flat_roots_raw, beta=beta, U_m=U_m, Q_delta=Q_delta
    )

    roots_by_ci: List[List[Dict[str, Any]]] = [[] for _ in range(actual_ctrl_size)]
    for r_obj in enriched_roots:
        roots_by_ci[int(r_obj["control_position"])].append(r_obj)
    for ci in range(actual_ctrl_size):
        roots_by_ci[ci].sort(key=lambda x: int(x["root_index"]))

    root_counts = [len(r_list) for r_list in roots_by_ci]
    mb_conv_total = sum(1 for r_idx in method_B_root_idx_by_ci if r_idx is not None)
    mb_switched_total = sum(1 for r_idx in method_B_root_idx_by_ci if (r_idx is not None and r_idx != 0))
    mb_nonconv_total = actual_ctrl_size - mb_conv_total

    analyses_by_dynamics: Dict[str, Any] = {}
    for cdyn in g03a.CANONICAL_DYNAMICS:
        crit_results: Dict[str, Any] = {}
        for crit in ("strong_margin_rho_lt_0p98_h80", "unfiltered_stable_rho_lt_1_h100"):
            agree_all_mb = analyze_original_vs_method_B_pairs(
                roots_by_ci=roots_by_ci,
                method_B_root_idx_by_ci=method_B_root_idx_by_ci,
                cdyn=cdyn,
                criterion=crit,
                only_branch_switched=False,
            )
            agree_switched_only = analyze_original_vs_method_B_pairs(
                roots_by_ci=roots_by_ci,
                method_B_root_idx_by_ci=method_B_root_idx_by_ci,
                cdyn=cdyn,
                criterion=crit,
                only_branch_switched=True,
            )
            dp_semi = run_exact_fraction_dp_branch_interval(
                roots_by_ci=roots_by_ci,
                method_B_root_idx_by_ci=method_B_root_idx_by_ci,
                cdyn=cdyn,
                criterion=crit,
                require_semi_boundary=True,
            )
            dp_all_stable = run_exact_fraction_dp_branch_interval(
                roots_by_ci=roots_by_ci,
                method_B_root_idx_by_ci=method_B_root_idx_by_ci,
                cdyn=cdyn,
                criterion=crit,
                require_semi_boundary=False,
            )
            crit_results[crit] = {
                "original_vs_methodB_all_converged_pairs": agree_all_mb,
                "original_vs_methodB_branch_switched_subset": agree_switched_only,
                "observed_branch_dp_interval_semi_boundary_stable": dp_semi,
                "observed_branch_dp_interval_all_stable": dp_all_stable,
            }

            print(
                f"  [{cdyn:30s} | {crit:32s}] "
                f"C_semi={agree_all_mb['C_semi_saturation_agreement']}, "
                f"C_st={agree_all_mb['C_stable_target_stability_agreement']}, "
                f"C_anom={agree_all_mb['C_anom_among_both_target_stable']} | "
                f"DP_semi=[{dp_semi['R_min_found_float']}, {dp_semi['R_max_found_float']}] "
                f"({dp_semi['R_min_found_fraction']} .. {dp_semi['R_max_found_fraction']}, "
                f"states={dp_semi['total_reachable_AS_states']})"
            )

        analyses_by_dynamics[cdyn] = crit_results

    # Save full per-root detailed records
    roots_dest = out_path / "game03v_branch_root_records.json"
    roots_payload = {
        "experiment_id": "GAME03V_BRANCH_ROOT_RECORDS_CONTROL_100",
        "device": str(device),
        "target_condition": {
            "cond_index": g03v.COND_IDX_4_3_18,
            "family": "independent_random",
            "n": n,
            "m": m,
            "beta": beta,
            "control_sample_size": actual_ctrl_size,
            "control_sample_seed": g03v.CONTROL_SAMPLE_SEED,
            "dedup_linf_threshold": g03v.BRANCH_DIFF_LINFTY_TOL,
        },
        "total_distinct_roots_saved": len(enriched_roots),
        "control_game_indices": [int(x) for x in ctrl_idx_np.tolist()],
        "method_B_matched_root_index_by_control_pos": method_B_root_idx_by_ci,
        "root_records": enriched_roots,
    }
    roots_dest.write_text(json.dumps(roots_payload, indent=2, ensure_ascii=False), encoding="utf-8")

    # Save main branch sensitivity analysis summary
    summary_dest = out_path / "game03v_branch_sensitivity.json"
    summary_payload = {
        "experiment_id": "GAME03V_BRANCH_SENSITIVITY_AND_EXACT_DP_AUDIT",
        "device": str(device),
        "t4_cusolver_cpu_fallback_installed": True,
        "root_records_file": str(roots_dest.name),
        "dataset_and_root_discovery_summary": {
            "cond_index": g03v.COND_IDX_4_3_18,
            "family": "independent_random",
            "n": n,
            "m": m,
            "beta": beta,
            "N_generated_population": num_games,
            "N_orig_solver_success_population": n_orig_succ,
            "N_orig_solver_failure_population": n_orig_fail,
            "N_control_games": actual_ctrl_size,
            "control_sample_seed": g03v.CONTROL_SAMPLE_SEED,
            "dedup_linf_threshold": g03v.BRANCH_DIFF_LINFTY_TOL,
            "total_distinct_QRE_roots_discovered": len(enriched_roots),
            "mean_distinct_roots_per_game": round(float(np.mean(root_counts)), 4),
            "min_distinct_roots_per_game": int(min(root_counts)),
            "max_distinct_roots_per_game": int(max(root_counts)),
            "games_with_multiple_distinct_roots": int(sum(1 for c in root_counts if c > 1)),
            "method_B_converged_count": mb_conv_total,
            "method_B_nonconverged_count": mb_nonconv_total,
            "method_B_same_root_as_original_count": mb_conv_total - mb_switched_total,
            "method_B_switched_to_distinct_root_count": mb_switched_total,
        },
        "analyses_by_dynamics": analyses_by_dynamics,
        "total_elapsed_sec": round(time.time() - t0, 3),
    }
    summary_dest.write_text(json.dumps(summary_payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        f"[GAME-03V-BRANCH] Completed in {summary_payload['total_elapsed_sec']}s | "
        f"total_roots={len(enriched_roots)} -> saved {summary_dest} & {roots_dest}"
    )
    return summary_payload


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Project JANUS Sprint 03 Final Closure - GAME-03V-BRANCH Sensitivity Audit"
    )
    parser.add_argument("--out-dir", type=str, default=DEFAULT_OUT_DIR)
    parser.add_argument("--num-games", type=int, default=1000)
    parser.add_argument("--control-size", type=int, default=100)
    parser.add_argument("--seed", type=int, default=20261210)
    args, _ = parser.parse_known_args(argv)
    return args


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    run_experiment(
        out_dir=args.out_dir,
        num_games=args.num_games,
        control_size=args.control_size,
        seed=args.seed,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
