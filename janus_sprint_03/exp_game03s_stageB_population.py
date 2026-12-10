#!/usr/bin/env python3
"""Project JANUS Sprint 03 Wave 2 - Part B (`exp_game03s_stageB_population.py`): Unfiltered 48,000-Game Re-Analysis.

Colab GPU Experiment (`GAME-03S Stage B` — Removing the rho < 0.98 Filter Across 48,000 Games):
  Reconstructs the exact 48,000 normal-form games (48 conditions x 1,000 games, identical seeds
  and QRE solver criteria as `GAME-03A`), removes the `rho < 0.98` margin filter, and classifies
  EVERY solved QRE across all 3 dynamics (`logit_br`, `entropy_regularized_natural_pg`,
  `entropy_regularized_softmax_pg`) via the cancellation-free balanced relaxation operator
  L_q_bal = S^{q-1} - beta * S^{q/2} B S^{q/2} into 4 mutually-exclusive spectral regimes:
    1. `strong_margin_stable`   : rho < 0.98          (gap 1 - rho > 0.02)
    2. `near_critical_stable`   : 0.98 <= rho < 1     (1e-13 <= gap <= 0.02), subdivided into:
         `[0.98, 0.99)`, `[0.99, 0.999)`, `[0.999, 0.9999)`, `[0.9999, 1)`
    3. `numerically_unresolved` : |1 - rho| < 1e-13
    4. `unstable`               : rho > 1             (gap <= -1e-13)

  Records:
    - Full denominator accounting (`N_generated`, `N_solver_success`, `N_solver_failure`, 4-regime counts)
    - Raw 2x2 contingency tables (Semi-Boundary vs Non-Semi-Boundary x Anomalous G_100^+ > 5 vs Non-Anomalous)
      for `all_stable` (rho < 1), `strong_margin_stable` (rho < 0.98), and `near_critical_stable` (0.98 <= rho < 1)
    - Strictly UNCORRECTED Risk Ratio (`RR_raw`) and Risk Difference (`RD`); empty cohorts report
      `"NA_EMPTY_COHORT"` and Haldane-Anscombe smoothing is NEVER used as a representative RR
    - Distribution of `(1 - rho(J_SPG)) / lambda_min(S_tan)` validating Theorem G10 across the
      random normal-form population, plus `G_100^+(J_SPG)` inside `near_critical_stable`.

Includes Colab T4 cuSOLVER CPU fallback patch on `torch.linalg.solve` at module load.
Strict compliance: zero `assert` statements; `parse_known_args()` support.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys
import time
from typing import Any, Dict, List, Sequence, Tuple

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

DEFAULT_OUT_DIR = "/content/drive/MyDrive/project_janus/sprint_03/results"
UNRESOLVED_TOL = 1e-13
HORIZON_G100 = 100


def require(cond: bool, msg: str) -> None:
    if not cond:
        raise RuntimeError(f"[GAME-03S STAGE-B CHECK FAILED] {msg}")


# ============================================================================
# Cancellation-Free Spectral Gap 1 - rho(J_q) via Balanced Relaxation Operator
# ============================================================================
def compute_balanced_gap_and_smin_batched(
    p_conv: torch.Tensor,
    S_tan: torch.Tensor,
    S_half: torch.Tensor,
    B_tan: torch.Tensor,
    U_m: torch.Tensor,
    beta: float,
    cdyn: str,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (gap_1_minus_rho, rho_val, lambda_min_S_tan) in float64 numpy arrays.

    Uses inverse-free balanced relaxation operator L_q_bal:
      - LBR (q=1, alpha=0.5) & NPG (q=1, alpha=0.25): L_1_bal = I - beta * S^{1/2} B S^{1/2}
      - SPG (q=2, alpha=0.5):                         L_2_bal = S - beta * S B S
    and evaluates 1 - |1 - alpha * mu_j| = (2*alpha*Re(mu_j) - alpha^2*|mu_j|^2) / (1 + |1 - alpha*mu_j|).
    """
    B = p_conv.shape[0]
    if B == 0:
        z = np.zeros((0,), dtype=np.float64)
        return z, z, z

    with torch.no_grad():
        d_tan = S_tan.shape[1]
        I_d = torch.eye(d_tan, dtype=torch.float64, device=p_conv.device).unsqueeze(0).expand(B, d_tan, d_tan)

        if cdyn == "logit_br":
            alpha = g03a.LBR_ETA
            L_bal = I_d - beta * torch.bmm(torch.bmm(S_half, B_tan), S_half)
        elif cdyn == "entropy_regularized_natural_pg":
            alpha = g03a.NPG_ALPHA
            L_bal = I_d - beta * torch.bmm(torch.bmm(S_half, B_tan), S_half)
        elif cdyn == "entropy_regularized_softmax_pg":
            alpha = g03a.SPG_ALPHA
            L_bal = S_tan - beta * torch.bmm(torch.bmm(S_tan, B_tan), S_tan)
        else:
            raise RuntimeError(f"Unknown canonical dynamics: {cdyn}")

        mus = torch.linalg.eigvals(L_bal)  # complex128 (B, d_tan)
        re_mu = torch.real(mus)
        im_mu = torch.imag(mus)
        abs_mu_sq = re_mu * re_mu + im_mu * im_mu
        lam = 1.0 - alpha * mus
        abs_lam = torch.abs(lam)
        gaps = (2.0 * alpha * re_mu - (alpha * alpha) * abs_mu_sq) / (1.0 + abs_lam)
        min_gap = torch.amin(gaps, dim=1)
        rho_val = 1.0 - min_gap

        # Exact lambda_min(S_tan) per game from per-player small blocks (1x1 or 2x2)
        Sigma = g03a.cancellation_free_fisher_sigma(p_conv)
        S_blocks = torch.einsum("ap,zjac,cq->zjpq", U_m, Sigma, U_m)
        S_blocks = 0.5 * (S_blocks + S_blocks.transpose(-1, -2))
        if S_blocks.shape[-1] == 1:
            s_min = torch.amin(S_blocks.squeeze(-1).squeeze(-1), dim=1)
        else:
            ev_s = torch.linalg.eigvalsh(S_blocks)  # (B, n, m-1)
            s_min = torch.amin(ev_s, dim=(1, 2))

    return (
        min_gap.detach().cpu().numpy(),
        rho_val.detach().cpu().numpy(),
        s_min.detach().cpu().numpy(),
    )


def batched_transient_gain_only(J: torch.Tensor, horizon: int = HORIZON_G100) -> np.ndarray:
    if J.shape[0] == 0:
        return np.zeros((0,), dtype=np.float64)
    with torch.no_grad():
        g_plus = torch.zeros((J.shape[0],), dtype=torch.float64, device=J.device)
        Jk = J.clone()
        for k in range(1, horizon + 1):
            s_max = torch.linalg.matrix_norm(Jk, ord=2)
            g_plus = torch.maximum(g_plus, s_max)
            if k < horizon:
                Jk = torch.bmm(Jk, J)
    return g_plus.detach().cpu().numpy()


def raw_2x2_contingency_and_uncorrected_rr(
    anom_mask: np.ndarray, semi_mask: np.ndarray
) -> Dict[str, Any]:
    """Compute raw 2x2 contingency table, uncorrected RR_raw, and Risk Difference RD.

    Strict Empty-Cell Rule:
      - If n_semi == 0 or n_nonsemi == 0: RR_raw = "NA_EMPTY_COHORT", RD = "NA_EMPTY_COHORT".
      - Haldane-Anscombe smoothing is NEVER reported as a representative RR.
    """
    n_semi = int(np.sum(semi_mask))
    n_nonsemi = int(np.sum(~semi_mask))
    semi_anom = int(np.sum(semi_mask & anom_mask))
    semi_nonanom = int(np.sum(semi_mask & (~anom_mask)))
    nonsemi_anom = int(np.sum((~semi_mask) & anom_mask))
    nonsemi_nonanom = int(np.sum((~semi_mask) & (~anom_mask)))

    p_semi: Any = round(semi_anom / n_semi, 6) if n_semi > 0 else "NA_EMPTY_COHORT"
    p_nonsemi: Any = round(nonsemi_anom / n_nonsemi, 6) if n_nonsemi > 0 else "NA_EMPTY_COHORT"

    if n_semi == 0 or n_nonsemi == 0:
        rr_raw: Any = "NA_EMPTY_COHORT"
        rd_raw: Any = "NA_EMPTY_COHORT"
    else:
        ps_f = semi_anom / float(n_semi)
        pn_f = nonsemi_anom / float(n_nonsemi)
        rd_raw = round(ps_f - pn_f, 6)
        if nonsemi_anom == 0:
            rr_raw = "INF_ZERO_NONSEMI_ANOM" if semi_anom > 0 else "NA_ZERO_ANOM_IN_BOTH"
        else:
            rr_raw = round(ps_f / pn_f, 6)

    return {
        "contingency_2x2": {
            "semi_anomalous": semi_anom,
            "semi_non_anomalous": semi_nonanom,
            "non_semi_anomalous": nonsemi_anom,
            "non_semi_non_anomalous": nonsemi_nonanom,
            "n_semi": n_semi,
            "n_non_semi": n_nonsemi,
            "n_total": n_semi + n_nonsemi,
        },
        "p_anom_given_semi": p_semi,
        "p_anom_given_non_semi": p_nonsemi,
        "risk_ratio_uncorrected": rr_raw,
        "risk_difference": rd_raw,
    }


def summarize_1d_distribution(arr: np.ndarray) -> Dict[str, Any]:
    if arr.size == 0:
        return {"count": 0}
    return {
        "count": int(arr.size),
        "min": round(float(np.min(arr)), 6),
        "p05": round(float(np.percentile(arr, 5)), 6),
        "p25": round(float(np.percentile(arr, 25)), 6),
        "median": round(float(np.median(arr)), 6),
        "p75": round(float(np.percentile(arr, 75)), 6),
        "p95": round(float(np.percentile(arr, 95)), 6),
        "max": round(float(np.max(arr)), 6),
        "mean": round(float(np.mean(arr)), 6),
    }


def classify_stability_regimes(gaps: np.ndarray) -> Dict[str, np.ndarray]:
    strong = gaps > 0.02
    near_crit = (gaps >= UNRESOLVED_TOL) & (gaps <= 0.02)
    unresolved = np.abs(gaps) < UNRESOLVED_TOL
    unstable = gaps <= -UNRESOLVED_TOL

    require(
        int(np.sum(strong) + np.sum(near_crit) + np.sum(unresolved) + np.sum(unstable)) == int(gaps.size),
        "4-category stability partition failed mutual exclusivity / exhaustiveness",
    )

    bin_98_99 = (gaps > 0.01) & (gaps <= 0.02)
    bin_99_999 = (gaps > 1e-3) & (gaps <= 0.01)
    bin_999_9999 = (gaps > 1e-4) & (gaps <= 1e-3)
    bin_9999_1 = (gaps >= UNRESOLVED_TOL) & (gaps <= 1e-4)
    require(
        int(np.sum(bin_98_99) + np.sum(bin_99_999) + np.sum(bin_999_9999) + np.sum(bin_9999_1))
        == int(np.sum(near_crit)),
        "near_critical_stable sub-bin partition mismatch",
    )

    return {
        "strong_margin_stable": strong,
        "near_critical_stable": near_crit,
        "all_stable": strong | near_crit,
        "numerically_unresolved": unresolved,
        "unstable": unstable,
        "bin_0p98_to_0p99": bin_98_99,
        "bin_0p99_to_0p999": bin_99_999,
        "bin_0p999_to_0p9999": bin_999_9999,
        "bin_0p9999_to_1": bin_9999_1,
    }


def run_experiment(
    out_dir: str = DEFAULT_OUT_DIR,
    num_games: int = 1000,
    seed: int = 20261210,
) -> Dict[str, Any]:
    t0 = time.time()
    out_path = pathlib.Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Run GAME-03A's 4-layer deterministic self-audit gate first
    audit_checks = g03a.verify_normal_form_engine_self_audit(device=device)
    print(f"[GAME-03S STAGE B] device={device} | 4-Layer Engine Self-Audit PASS | games_per_cond={num_games}")

    conditions: List[Tuple[str, int, int, float]] = []
    for fam in ("independent_random", "common_payoff"):
        for n in (2, 3, 4):
            for m in (2, 3):
                for beta in (3.0, 10.0, 18.0):
                    conditions.append((fam, n, m, beta))
    for fam in ("potential", "zero_sum"):
        for m in (2, 3):
            for beta in (3.0, 10.0, 18.0):
                conditions.append((fam, 2, m, beta))

    dynamics_list = g03a.CANONICAL_DYNAMICS
    condition_records: List[Dict[str, Any]] = []

    pooled: Dict[Tuple[str, str], Dict[str, Any]] = {
        (f, d_name): {
            "N_generated": 0,
            "N_solver_success": 0,
            "N_solver_failure": 0,
            "strong_margin_stable": 0,
            "near_critical_stable": 0,
            "numerically_unresolved": 0,
            "unstable": 0,
            "bin_0p98_to_0p99": 0,
            "bin_0p99_to_0p999": 0,
            "bin_0p999_to_0p9999": 0,
            "bin_0p9999_to_1": 0,
            "all_stable_anom": [],
            "all_stable_semi": [],
            "strong_anom": [],
            "strong_semi": [],
            "near_crit_anom": [],
            "near_crit_semi": [],
            "near_crit_g100": [],
            "spg_gap_over_smin_semi": [],
            "spg_gap_over_smin_all_stable": [],
        }
        for f in ("independent_random", "common_payoff", "potential", "zero_sum")
        for d_name in dynamics_list
    }

    for cond_idx, (fam, n, m, beta) in enumerate(conditions):
        U_m, Q_delta = g03a.build_block_tangent_basis(n=n, m=m, device=device)
        cond_seed = seed + 1009 * cond_idx + 97 * n + 31 * m
        A = g03a.sample_payoff_tensors(
            family=fam, batch_size=num_games, n=n, m=m, seed=cond_seed, device=device
        )
        p_star, _, fp_err, logit_res_norm, solver_diag = g03a.solve_qre_batched(
            A=A, beta=beta, U_m=U_m, Q_delta=Q_delta, seed_offset=cond_idx
        )
        conv_mask_t = (fp_err < 1e-6) & (logit_res_norm < 1e-5)
        conv_idx = torch.nonzero(conv_mask_t, as_tuple=False).squeeze(-1)
        n_gen = int(num_games)
        n_succ = int(conv_idx.numel())
        n_fail = n_gen - n_succ

        p_conv = p_star[conv_idx]
        _, Dg_conv = g03a.eval_expected_payoff_and_jacobian(A[conv_idx], p_conv)
        S_tan, S_half, B_tan = g03a.build_tangent_operators_batched(p_conv, Dg_conv, U_m, Q_delta)

        p_conv_np = p_conv.detach().cpu().numpy()
        if n_succ > 0:
            min_mode_p = np.min(p_conv_np, axis=(1, 2))
            max_player_slack = np.max(1.0 - np.max(p_conv_np, axis=2), axis=1)
            semi_sat_np = (min_mode_p < 1e-3) & (max_player_slack >= 1e-3)
        else:
            semi_sat_np = np.zeros((0,), dtype=bool)

        dyn_out: Dict[str, Any] = {}
        for cdyn in dynamics_list:
            gaps, _, s_min = compute_balanced_gap_and_smin_batched(
                p_conv=p_conv,
                S_tan=S_tan,
                S_half=S_half,
                B_tan=B_tan,
                U_m=U_m,
                beta=beta,
                cdyn=cdyn,
            )
            regs = classify_stability_regimes(gaps)
            J_tan, _ = g03a.tangent_jacobian_and_whitened_H(
                S_tan=S_tan, S_half=S_half, B_tan=B_tan, beta=beta, dyn_name=cdyn
            )

            all_st_mask = regs["all_stable"]
            all_st_indices = np.nonzero(all_st_mask)[0]
            g100_full = np.zeros((n_succ,), dtype=np.float64)
            if all_st_indices.size > 0:
                idx_t = torch.tensor(all_st_indices, dtype=torch.long, device=device)
                g100_full[all_st_indices] = batched_transient_gain_only(J_tan[idx_t], horizon=HORIZON_G100)

            anom_full = g100_full > 5.0
            st_mask = regs["strong_margin_stable"]
            nc_mask = regs["near_critical_stable"]

            tbl_all = raw_2x2_contingency_and_uncorrected_rr(anom_full[all_st_mask], semi_sat_np[all_st_mask])
            tbl_strong = raw_2x2_contingency_and_uncorrected_rr(anom_full[st_mask], semi_sat_np[st_mask])
            tbl_nc = raw_2x2_contingency_and_uncorrected_rr(anom_full[nc_mask], semi_sat_np[nc_mask])

            spg_ratio_info: Dict[str, Any] = {}
            if cdyn == "entropy_regularized_softmax_pg":
                valid_semi_st = all_st_mask & semi_sat_np & (s_min > 0.0)
                valid_all_st = all_st_mask & (s_min > 0.0)
                ratios_semi = gaps[valid_semi_st] / s_min[valid_semi_st]
                ratios_all = gaps[valid_all_st] / s_min[valid_all_st]
                spg_ratio_info = {
                    "one_minus_rho_over_lambda_min_S_semi_stable": summarize_1d_distribution(ratios_semi),
                    "one_minus_rho_over_lambda_min_S_all_stable": summarize_1d_distribution(ratios_all),
                    "near_critical_G100_plus_distribution": summarize_1d_distribution(g100_full[nc_mask]),
                    "near_critical_anomaly_rate_G100_gt_5": (
                        round(float(np.mean(anom_full[nc_mask])), 6) if int(np.sum(nc_mask)) > 0 else "NA_EMPTY_COHORT"
                    ),
                }
                pooled[(fam, cdyn)]["spg_gap_over_smin_semi"].append(ratios_semi)
                pooled[(fam, cdyn)]["spg_gap_over_smin_all_stable"].append(ratios_all)

            pk = (fam, cdyn)
            pooled[pk]["N_generated"] += n_gen
            pooled[pk]["N_solver_success"] += n_succ
            pooled[pk]["N_solver_failure"] += n_fail
            for rk in (
                "strong_margin_stable",
                "near_critical_stable",
                "numerically_unresolved",
                "unstable",
                "bin_0p98_to_0p99",
                "bin_0p99_to_0p999",
                "bin_0p999_to_0p9999",
                "bin_0p9999_to_1",
            ):
                pooled[pk][rk] += int(np.sum(regs[rk]))
            pooled[pk]["all_stable_anom"].append(anom_full[all_st_mask])
            pooled[pk]["all_stable_semi"].append(semi_sat_np[all_st_mask])
            pooled[pk]["strong_anom"].append(anom_full[st_mask])
            pooled[pk]["strong_semi"].append(semi_sat_np[st_mask])
            pooled[pk]["near_crit_anom"].append(anom_full[nc_mask])
            pooled[pk]["near_crit_semi"].append(semi_sat_np[nc_mask])
            pooled[pk]["near_crit_g100"].append(g100_full[nc_mask])

            dyn_out[cdyn] = {
                "N_generated": n_gen,
                "N_solver_success": n_succ,
                "N_solver_failure": n_fail,
                "regime_counts": {
                    "strong_margin_stable_rho_lt_0p98": int(np.sum(st_mask)),
                    "near_critical_stable_0p98_le_rho_lt_1": int(np.sum(nc_mask)),
                    "all_stable_rho_lt_1": int(np.sum(all_st_mask)),
                    "numerically_unresolved_abs_1_minus_rho_lt_1e13": int(np.sum(regs["numerically_unresolved"])),
                    "unstable_rho_gt_1": int(np.sum(regs["unstable"])),
                    "near_critical_subbins": {
                        "rho_0p98_to_0p99": int(np.sum(regs["bin_0p98_to_0p99"])),
                        "rho_0p99_to_0p999": int(np.sum(regs["bin_0p99_to_0p999"])),
                        "rho_0p999_to_0p9999": int(np.sum(regs["bin_0p999_to_0p9999"])),
                        "rho_0p9999_to_1": int(np.sum(regs["bin_0p9999_to_1"])),
                    },
                },
                "unfiltered_all_stable_2x2": tbl_all,
                "strong_margin_stable_2x2": tbl_strong,
                "near_critical_stable_2x2": tbl_nc,
                "near_critical_G100_plus_distribution": summarize_1d_distribution(g100_full[nc_mask]),
                **(spg_ratio_info if spg_ratio_info else {}),
            }

        condition_records.append(
            {
                "cond_index": cond_idx,
                "family": fam,
                "n": n,
                "m": m,
                "beta": beta,
                "N_generated": n_gen,
                "N_solver_success": n_succ,
                "N_solver_failure": n_fail,
                "N_semiboundary_among_solver_success": int(np.sum(semi_sat_np)),
                "solver_diagnostics": solver_diag,
                "dynamics": dyn_out,
            }
        )

    pooled_summary: Dict[str, Any] = {}
    for (fam, cdyn), acc in pooled.items():
        all_anom = np.concatenate(acc["all_stable_anom"]) if acc["all_stable_anom"] else np.zeros((0,), dtype=bool)
        all_semi = np.concatenate(acc["all_stable_semi"]) if acc["all_stable_semi"] else np.zeros((0,), dtype=bool)
        str_anom = np.concatenate(acc["strong_anom"]) if acc["strong_anom"] else np.zeros((0,), dtype=bool)
        str_semi = np.concatenate(acc["strong_semi"]) if acc["strong_semi"] else np.zeros((0,), dtype=bool)
        nc_anom = np.concatenate(acc["near_crit_anom"]) if acc["near_crit_anom"] else np.zeros((0,), dtype=bool)
        nc_semi = np.concatenate(acc["near_crit_semi"]) if acc["near_crit_semi"] else np.zeros((0,), dtype=bool)
        nc_g100 = np.concatenate(acc["near_crit_g100"]) if acc["near_crit_g100"] else np.zeros((0,), dtype=np.float64)

        key_str = f"{fam}__{cdyn}"
        entry: Dict[str, Any] = {
            "family": fam,
            "dynamics": cdyn,
            "N_generated": acc["N_generated"],
            "N_solver_success": acc["N_solver_success"],
            "N_solver_failure": acc["N_solver_failure"],
            "regime_counts": {
                "strong_margin_stable_rho_lt_0p98": acc["strong_margin_stable"],
                "near_critical_stable_0p98_le_rho_lt_1": acc["near_critical_stable"],
                "all_stable_rho_lt_1": acc["strong_margin_stable"] + acc["near_critical_stable"],
                "numerically_unresolved": acc["numerically_unresolved"],
                "unstable_rho_gt_1": acc["unstable"],
                "near_critical_subbins": {
                    "rho_0p98_to_0p99": acc["bin_0p98_to_0p99"],
                    "rho_0p99_to_0p999": acc["bin_0p99_to_0p999"],
                    "rho_0p999_to_0p9999": acc["bin_0p999_to_0p9999"],
                    "rho_0p9999_to_1": acc["bin_0p9999_to_1"],
                },
            },
            "unfiltered_all_stable_2x2": raw_2x2_contingency_and_uncorrected_rr(all_anom, all_semi),
            "strong_margin_stable_2x2": raw_2x2_contingency_and_uncorrected_rr(str_anom, str_semi),
            "near_critical_stable_2x2": raw_2x2_contingency_and_uncorrected_rr(nc_anom, nc_semi),
            "near_critical_G100_plus_distribution": summarize_1d_distribution(nc_g100),
        }
        if cdyn == "entropy_regularized_softmax_pg":
            r_semi = (
                np.concatenate(acc["spg_gap_over_smin_semi"])
                if acc["spg_gap_over_smin_semi"]
                else np.zeros((0,), dtype=np.float64)
            )
            r_all = (
                np.concatenate(acc["spg_gap_over_smin_all_stable"])
                if acc["spg_gap_over_smin_all_stable"]
                else np.zeros((0,), dtype=np.float64)
            )
            entry["spg_one_minus_rho_over_lambda_min_S_semi_stable"] = summarize_1d_distribution(r_semi)
            entry["spg_one_minus_rho_over_lambda_min_S_all_stable"] = summarize_1d_distribution(r_all)

        pooled_summary[key_str] = entry
        rc = entry["regime_counts"]
        u2 = entry["unfiltered_all_stable_2x2"]
        print(
            f"  [POOLED {key_str:46s}] solved={acc['N_solver_success']:5d} | "
            f"strong={rc['strong_margin_stable_rho_lt_0p98']:5d}, near_crit={rc['near_critical_stable_0p98_le_rho_lt_1']:5d}, "
            f"unres={rc['numerically_unresolved']:2d}, unst={rc['unstable_rho_gt_1']:5d} | "
            f"AllStable RR={u2['risk_ratio_uncorrected']}, RD={u2['risk_difference']}"
        )

    payload = {
        "experiment_id": "GAME03S_STAGE_B_UNFILTERED_48K_POPULATION_ANALYSIS",
        "device": str(device),
        "t4_cusolver_cpu_fallback_installed": True,
        "unresolved_spectral_gap_tolerance": UNRESOLVED_TOL,
        "transient_gain_horizon": HORIZON_G100,
        "haldane_anscombe_used_as_representative_rr": False,
        "self_audit_checks": audit_checks,
        "total_elapsed_sec": round(time.time() - t0, 3),
        "pooled_family_dynamics_summary": pooled_summary,
        "condition_grid_results": condition_records,
    }

    dest = out_path / "game03s_stageB_population.json"
    dest.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[GAME-03S STAGE B] Completed in {payload['total_elapsed_sec']}s -> saved {dest}")
    return payload


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Project JANUS Sprint 03 Wave 2 - GAME-03S Stage B Population")
    parser.add_argument("--out-dir", type=str, default=DEFAULT_OUT_DIR)
    parser.add_argument("--num-games", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=20261210)
    args, _ = parser.parse_known_args(argv)
    return args


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    run_experiment(out_dir=args.out_dir, num_games=args.num_games, seed=args.seed)
    return 0


if __name__ == "__main__":
    sys.exit(main())
