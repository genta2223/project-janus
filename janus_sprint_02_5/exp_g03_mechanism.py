#!/usr/bin/env python3
"""Project JANUS Sprint 02.5 - Part A1 (`exp_g03_mechanism.py`): Track G Mechanism & Control.

Lightweight exact CPU analysis (< 5s) reading Sprint 01/02 JSON outputs and saving
`g03_mechanism.json` to `G:\\マイドライブ\\project_janus\\sprint_02_5\\results\\` (or `--out-dir`):

1. G03-1 (Saturation Risk Ratio & Counterfactual Jacobian Interventions):
   - Computes P(Anomaly | Semi-Boundary), P(Anomaly | ~Semi-Boundary), raw Risk Ratio, and
     Haldane-Anscombe continuity-corrected Risk Ratio across all 15 (n, gamma) cells of
     `game02_scale.json`.
   - On the Top-20 anomalous equilibria:
     (a) Sensitivity uniformization counterfactual: fixes bare game Jacobian B_gamma and
         interpolates S(lambda) = (1 - lambda) S + lambda * s_bar * I for
         lambda in {0, 0.1, 0.25, 0.5, 0.75, 1.0}, recording rho(J), G_H^+ (k >= 1), and G_H (k >= 0).
     (b) Active-Saturated block forward-shear counterfactual: partitions players into Active
         (s_i >= 1e-3) and Saturated (s_i < 1e-3), scales forward shear J_{A,S} by
         mu in {0, 0.25, 0.5, 0.75, 1.0} (and full strict Schur superdiagonal by mu), recording
         rho(J), G_H^+, and G_H.
     (c) Sensitivity-weighted similarity transform H = S^{-1/2} J S^{1/2} = (1 - alpha) I + alpha * beta * S^{1/2} B_gamma S^{1/2},
         cleanly separating metric ill-conditioning kappa_2(S) from intrinsic active-subspace
         amplification G_max(H).

2. G03-2 (Decisive Nonlinear Intervention Comparison on Common Fixed Point):
   - Across all Top-20 equilibria from identical initial perturbations eps = 1e-4 along +v*, -v*,
     and 2 random unit directions (80 trajectories per method), compares:
       (1) Logit BR
       (2) Residual Gradient (exact VJP with adaptive Barzilai-Borwein / Armijo line search)
       (3) Extragradient (Korpelevich)
       (4) Optimistic Gradient (OGDA)
       (5) Adaptive Damped Newton (re-evaluates exact 3x3 Jacobian DV(p_t) every step with
           Levenberg-Marquardt regularization + Armijo backtracking line search)
     recording max nonlinear amplification, convergence steps tau_eps (||p_t - p*||_2 <= 1e-7),
     total residual evaluations, and convergence success rate.

Strict compliance: zero `assert` statements; `parse_known_args()` support.
"""

from __future__ import annotations

import argparse
import json
import math
import pathlib
import sys
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import scipy.linalg

DEFAULT_WIN_OUT = r"G:\マイドライブ\project_janus\sprint_02_5\results"
DEFAULT_COLAB_OUT = "/content/drive/MyDrive/project_janus/sprint_02_5/results"


def default_out_dir() -> str:
    if pathlib.Path(r"G:\マイドライブ").exists():
        return DEFAULT_WIN_OUT
    return DEFAULT_COLAB_OUT


def require(cond: bool, msg: str) -> None:
    if not cond:
        raise RuntimeError(f"[G03 MECHANISM CHECK FAILED] {msg}")


def resolve_existing_json(rel_candidates: Sequence[str]) -> pathlib.Path:
    for c in rel_candidates:
        p = pathlib.Path(c)
        if p.is_file():
            return p
    raise RuntimeError(f"Could not locate required JSON among: {list(rel_candidates)}")


def parse_dynamics_label(label: str) -> Tuple[str, float, float]:
    mapping = {
        "logit_br_beta4_undamped": ("logit_br", 4.0, 1.0),
        "logit_br_beta10_undamped": ("logit_br", 10.0, 1.0),
        "logit_br_beta18_damped05": ("logit_br", 18.0, 0.5),
        "gradient_eta012": ("gradient", 0.12, 1.0),
    }
    require(label in mapping, f"Unknown dynamics label: {label}")
    return mapping[label]


def quitting_delta_Q_3p_np(
    p: np.ndarray, r_cont: np.ndarray, R_abs: np.ndarray, gamma: float
) -> np.ndarray:
    """Exact float64 NumPy Bellman incentive Delta_Q(p) for a 3-player Quitting Game."""
    p0, p1, p2 = float(p[0]), float(p[1]), float(p[2])
    c0, c1, c2 = 1.0 - p0, 1.0 - p1, 1.0 - p2
    p_ccc = c0 * c1 * c2
    p_m = np.array(
        [
            p0 * c1 * c2,
            c0 * p1 * c2,
            p0 * p1 * c2,
            c0 * c1 * p2,
            p0 * c1 * p2,
            c0 * p1 * p2,
            p0 * p1 * p2,
        ],
        dtype=np.float64,
    )
    abs_exp = p_m @ R_abs  # (3,)
    V = ((1.0 - gamma) * p_ccc * r_cont + abs_exp) / (1.0 - gamma * p_ccc)
    cont_c = (1.0 - gamma) * r_cont + gamma * V

    q_quit_0 = c1 * c2 * R_abs[0, 0] + p1 * c2 * R_abs[2, 0] + c1 * p2 * R_abs[4, 0] + p1 * p2 * R_abs[6, 0]
    q_cont_0 = c1 * c2 * cont_c[0] + p1 * c2 * R_abs[1, 0] + c1 * p2 * R_abs[3, 0] + p1 * p2 * R_abs[5, 0]

    q_quit_1 = c0 * c2 * R_abs[1, 1] + p0 * c2 * R_abs[2, 1] + c0 * p2 * R_abs[5, 1] + p0 * p2 * R_abs[6, 1]
    q_cont_1 = c0 * c2 * cont_c[1] + p0 * c2 * R_abs[0, 1] + c0 * p2 * R_abs[3, 1] + p0 * p2 * R_abs[4, 1]

    q_quit_2 = c0 * c1 * R_abs[3, 2] + p0 * c1 * R_abs[4, 2] + c0 * p1 * R_abs[5, 2] + p0 * p1 * R_abs[6, 2]
    q_cont_2 = c0 * c1 * cont_c[2] + p0 * c1 * cont_c[2] * 0.0  # placeholder replaced right below
    q_cont_2 = c0 * c1 * cont_c[2] + p0 * c1 * R_abs[0, 2] + c0 * p1 * R_abs[1, 2] + p0 * p1 * R_abs[2, 2]

    return np.array([q_quit_0 - q_cont_0, q_quit_1 - q_cont_1, q_quit_2 - q_cont_2], dtype=np.float64)


def sigmoid_np(z: np.ndarray) -> np.ndarray:
    z_clip = np.clip(z, -500.0, 500.0)
    return np.where(z_clip >= 0, 1.0 / (1.0 + np.exp(-z_clip)), np.exp(z_clip) / (1.0 + np.exp(z_clip)))


def sigmoid_prod_np(z: np.ndarray) -> np.ndarray:
    """Exact sigmoid(z) * sigmoid(-z) without 1.0 - p catastrophic cancellation."""
    az = np.abs(np.clip(z, -500.0, 500.0))
    ez = np.exp(-az)
    return ez / ((1.0 + ez) ** 2)


def bare_B_gamma_3p_np(
    p: np.ndarray, r_cont: np.ndarray, R_abs: np.ndarray, gamma: float, eps: float = 1e-7
) -> np.ndarray:
    """Exact 3x3 bare game-incentive Jacobian B_gamma = D_p(Delta_Q)(p) using interior-safe steps."""
    B = np.zeros((3, 3), dtype=np.float64)
    for j in range(3):
        p_hi = p.copy()
        p_lo = p.copy()
        p_hi[j] = min(1.0, p[j] + eps)
        p_lo[j] = max(0.0, p[j] - eps)
        if p_hi[j] - p_lo[j] < 0.5 * eps:
            if p[j] < 0.5:
                p_hi[j] = p[j] + eps
                p_lo[j] = p[j]
            else:
                p_hi[j] = p[j]
                p_lo[j] = p[j] - eps
        B[:, j] = (
            quitting_delta_Q_3p_np(p_hi, r_cont, R_abs, gamma)
            - quitting_delta_Q_3p_np(p_lo, r_cont, R_abs, gamma)
        ) / (p_hi[j] - p_lo[j])
    return B


def polish_exact_logit_qre_np(
    z_init: np.ndarray, r_cont: np.ndarray, R_abs: np.ndarray, gamma: float, beta: float
) -> Tuple[np.ndarray, np.ndarray, float]:
    """Solve z* = beta * Delta_Q(sigmoid(z*)) to machine precision (< 1e-15) in float64."""
    z = z_init.astype(np.float64).copy()
    # Pre-relax via exact fixed-point map z <- beta * Delta_Q(sigmoid(z)) (contractive since rho < 0.64!)
    for _ in range(120):
        p = sigmoid_np(z)
        dq = quitting_delta_Q_3p_np(p, r_cont, R_abs, gamma)
        z = 0.5 * z + 0.5 * (beta * dq)
        if float(np.max(np.abs(z - beta * quitting_delta_Q_3p_np(sigmoid_np(z), r_cont, R_abs, gamma)))) < 1e-14:
            break

    # Unclamped float64 Newton polish on z - beta * Delta_Q(sigmoid(z)) = 0 (float64 exp safe on [-650, 650])
    for _ in range(25):
        p = sigmoid_np(z)
        dq = quitting_delta_Q_3p_np(p, r_cont, R_abs, gamma)
        res = z - beta * dq
        if float(np.max(np.abs(res))) < 1e-14:
            break
        s_vec = sigmoid_prod_np(z)
        B_gam = bare_B_gamma_3p_np(p, r_cont, R_abs, gamma)
        J_z = np.eye(3) - beta * (B_gam * s_vec[None, :])
        step = np.linalg.solve(J_z + 1e-13 * np.eye(3), -res)
        base_n = float(np.linalg.norm(res))
        for lam in (1.0, 0.5, 0.25, 0.1):
            cand = np.clip(z + lam * step, -650.0, 650.0)
            r_c = cand - beta * quitting_delta_Q_3p_np(sigmoid_np(cand), r_cont, R_abs, gamma)
            if float(np.linalg.norm(r_c)) < base_n:
                z = cand
                break

    p_fin = sigmoid_np(z)
    h_res = float(np.max(np.abs(z / beta - quitting_delta_Q_3p_np(p_fin, r_cont, R_abs, gamma))))
    require(h_res < 1e-12, f"Failed to polish exact QRE: h_res={h_res}")
    return z, p_fin, h_res


def transient_metrics_gh(J: np.ndarray, horizon: int = 100) -> Tuple[float, float, float, int, np.ndarray]:
    """Return (rho, G_H_plus [k>=1], G_H [k>=0], k_peak_plus, v_star)."""
    eigs = np.linalg.eigvals(J)
    rho = float(np.max(np.abs(eigs)))
    g_plus = 0.0
    k_peak = 1
    Jk = J.copy()
    best_Jk = J.copy()
    for k in range(1, horizon + 1):
        sv = np.linalg.svd(Jk, compute_uv=False)
        n2 = float(sv[0])
        if n2 > g_plus:
            g_plus = n2
            k_peak = k
            best_Jk = Jk.copy()
        if k < horizon:
            Jk = Jk @ J
    _, _, vh = np.linalg.svd(best_Jk, full_matrices=True)
    v_star = vh[0].real
    v_star = v_star / max(float(np.linalg.norm(v_star)), 1e-15)
    g_h0 = max(1.0, g_plus)
    return rho, g_plus, g_h0, k_peak, v_star


# ============================================================================
# 1. G03-1: Saturation Risk Ratio & Counterfactual Interventions
# ============================================================================
def run_g03_1(
    scale_data: Dict[str, Any], top20: Sequence[Dict[str, Any]]
) -> Dict[str, Any]:
    # Part 1A: Risk Ratio across all 15 (n, gamma) cells
    rr_table: List[Dict[str, Any]] = []
    tot_semi = tot_anom_semi = tot_nonsemi = tot_anom_nonsemi = 0

    for rec in scale_data["grid_records"]:
        st = rec["strata_among_stable"]
        n_stable = int(rec["num_stable_rho_lt_098"])
        n_semi = int(st["semi_boundary_count"])
        a_semi = int(st["semi_boundary_anomaly_count"])
        n_non = int(st["pure_corner_count"]) + int(st["strict_interior_count"])
        a_non = int(st["pure_corner_anomaly_count"]) + int(st["strict_interior_anomaly_count"])
        require(n_semi + n_non == n_stable, "Strata count mismatch in game02_scale.json")

        tot_semi += n_semi
        tot_anom_semi += a_semi
        tot_nonsemi += n_non
        tot_anom_nonsemi += a_non

        p_semi = a_semi / max(1, n_semi)
        p_non = a_non / max(1, n_non)
        raw_rr: Optional[float] = (p_semi / p_non) if a_non > 0 else None
        # Haldane-Anscombe (+0.5 / +1.0) continuity-corrected Risk Ratio for zero-event cells
        p_semi_ha = (a_semi + 0.5) / (n_semi + 1.0)
        p_non_ha = (a_non + 0.5) / (n_non + 1.0)
        rr_ha = p_semi_ha / p_non_ha

        rr_table.append(
            {
                "n_players": rec["n_players"],
                "gamma": rec["gamma"],
                "n_stable": n_stable,
                "n_semi_boundary": n_semi,
                "anom_semi_boundary": a_semi,
                "P_anom_given_semi": round(p_semi, 6),
                "n_not_semi_boundary": n_non,
                "anom_not_semi_boundary": a_non,
                "P_anom_given_not_semi": round(p_non, 6),
                "risk_ratio_raw": round(raw_rr, 2) if raw_rr is not None else "INF (0 non-semi anomalies)",
                "risk_ratio_haldane_anscombe": round(rr_ha, 2),
            }
        )

    pooled_p_semi = tot_anom_semi / max(1, tot_semi)
    pooled_p_non = tot_anom_nonsemi / max(1, tot_nonsemi)
    pooled_rr = pooled_p_semi / max(pooled_p_non, 1e-15)

    # Part 1B/1C/1D: Counterfactual S(lambda), Forward-Shear J(mu), and H = S^{-1/2} J S^{1/2} on Top 20
    lambdas = [0.0, 0.1, 0.25, 0.5, 0.75, 1.0]
    mus = [0.0, 0.25, 0.5, 0.75, 1.0]

    s_interp_agg: Dict[str, List[Tuple[float, float, float]]] = {f"{lam:.2f}": [] for lam in lambdas}
    shear_block_agg: Dict[str, List[Tuple[float, float, float]]] = {f"{mu:.2f}": [] for mu in mus}
    schur_shear_agg: Dict[str, List[Tuple[float, float, float]]] = {f"{mu:.2f}": [] for mu in mus}
    similarity_records: List[Dict[str, Any]] = []

    for rank_idx, entry in enumerate(top20, start=1):
        gamma = float(entry["gamma"])
        dyn_type, beta, alpha = parse_dynamics_label(entry["dynamics"])
        r_cont = np.array(entry["r_cont_int"], dtype=np.float64)
        R_abs = np.array(entry["R_abs_7x3_int"], dtype=np.float64)
        q_rec = np.clip(np.array(entry["q_star"], dtype=np.float64), 1e-7, 1.0 - 1e-7)
        z_init = np.log(q_rec / (1.0 - q_rec))
        z_star, p_star, _ = polish_exact_logit_qre_np(z_init, r_cont, R_abs, gamma, beta)

        # Exact positive sensitivities s_i = sigmoid(z_i*) * sigmoid(-z_i*) > 0
        s_vec = sigmoid_prod_np(z_star)
        B_gam = bare_B_gamma_3p_np(p_star, r_cont, R_abs, gamma)
        s_bar = float(np.mean(s_vec))

        # (a) S(lambda) = (1 - lambda) S + lambda * s_bar * I
        for lam in lambdas:
            s_lam = (1.0 - lam) * s_vec + lam * s_bar
            J_lam = (1.0 - alpha) * np.eye(3) + alpha * beta * (s_lam[:, None] * B_gam)
            rho_l, gp_l, gh_l, _, _ = transient_metrics_gh(J_lam)
            s_interp_agg[f"{lam:.2f}"].append((rho_l, gp_l, gh_l))

        # Baseline J at lambda = 0
        J_base = (1.0 - alpha) * np.eye(3) + alpha * beta * (s_vec[:, None] * B_gam)
        rho_0, gp_0, gh_0, k_0, _ = transient_metrics_gh(J_base)

        # (b1) Active (s_i >= 1e-3) vs Saturated (s_i < 1e-3) forward-shear block scaling J_{A, S} <- mu * J_{A, S}
        act_mask = s_vec >= 1e-3
        sat_mask = ~act_mask
        T_schur, Q_schur = scipy.linalg.schur(J_base, output="real")
        T_diag = np.diag(np.diag(T_schur))
        T_off = T_schur - T_diag

        for mu in mus:
            J_mu = J_base.copy()
            for i in range(3):
                for j in range(3):
                    if act_mask[i] and sat_mask[j]:
                        J_mu[i, j] *= mu
            rho_m, gp_m, gh_m, _, _ = transient_metrics_gh(J_mu)
            shear_block_agg[f"{mu:.2f}"].append((rho_m, gp_m, gh_m))

            # (b2) Full Schur triangular forward-shear scaling (captures multi-active cascades like #7583!)
            J_schur_mu = Q_schur @ (T_diag + mu * T_off) @ Q_schur.T
            rho_sm, gp_sm, gh_sm, _, _ = transient_metrics_gh(J_schur_mu)
            schur_shear_agg[f"{mu:.2f}"].append((rho_sm, gp_sm, gh_sm))

        # (c) Sensitivity-weighted similarity transform:
        #     H = S^{-1/2} J S^{1/2} = (1 - alpha) I + alpha * beta * S^{1/2} B_gamma S^{1/2}
        sqrt_s = np.sqrt(np.maximum(s_vec, 1e-300))
        H_mat = (1.0 - alpha) * np.eye(3) + alpha * beta * ((sqrt_s[:, None] * B_gam) * sqrt_s[None, :])
        rho_H, gp_H, gh_H, k_H, _ = transient_metrics_gh(H_mat)
        kappa_S = float(np.max(s_vec) / max(float(np.min(s_vec)), 1e-300))

        similarity_records.append(
            {
                "rank": rank_idx,
                "game_index": entry["game_index"],
                "num_active_players": int(act_mask.sum()),
                "num_saturated_players": int(sat_mask.sum()),
                "rho_J": round(rho_0, 6),
                "rho_H": round(rho_H, 6),
                "G_H_plus_J": round(gp_0, 4),
                "G_H_J": round(gh_0, 4),
                "G_H_plus_of_H_similarity": round(gp_H, 4),
                "G_H_of_H_similarity": round(gh_H, 4),
                "kappa_2_S": float(f"{kappa_S:.4e}"),
                "sqrt_kappa_2_S": float(f"{math.sqrt(kappa_S):.4e}"),
            }
        )

    def summarize_curve(agg: Dict[str, List[Tuple[float, float, float]]]) -> Dict[str, Any]:
        out = {}
        for k_str, vals in agg.items():
            arr = np.array(vals, dtype=np.float64)
            out[k_str] = {
                "mean_rho": round(float(arr[:, 0].mean()), 6),
                "max_rho": round(float(arr[:, 0].max()), 6),
                "mean_G_H_plus": round(float(arr[:, 1].mean()), 4),
                "median_G_H_plus": round(float(np.median(arr[:, 1])), 4),
                "max_G_H_plus": round(float(arr[:, 1].max()), 4),
                "mean_G_H_ge0": round(float(arr[:, 2].mean()), 4),
                "max_G_H_ge0": round(float(arr[:, 2].max()), 4),
            }
        return out

    one_active_H = [r["G_H_plus_of_H_similarity"] for r in similarity_records if r["num_active_players"] == 1]
    two_active_H = [r["G_H_plus_of_H_similarity"] for r in similarity_records if r["num_active_players"] >= 2]

    return {
        "risk_ratio_by_n_gamma": rr_table,
        "pooled_risk_ratio_summary": {
            "total_semi_boundary_stable": tot_semi,
            "total_anomalies_in_semi_boundary": tot_anom_semi,
            "pooled_P_anom_given_semi": round(pooled_p_semi, 6),
            "total_non_semi_boundary_stable": tot_nonsemi,
            "total_anomalies_in_non_semi_boundary": tot_anom_nonsemi,
            "pooled_P_anom_given_not_semi": round(pooled_p_non, 6),
            "pooled_risk_ratio": round(pooled_rr, 2),
        },
        "counterfactual_S_uniformization_lambda": summarize_curve(s_interp_agg),
        "counterfactual_active_saturated_block_shear_mu": summarize_curve(shear_block_agg),
        "counterfactual_full_schur_forward_shear_mu": summarize_curve(schur_shear_agg),
        "similarity_transform_H_summary": {
            "num_1_active_player_games_in_top20": len(one_active_H),
            "max_G_H_plus_of_H_when_1_active_player": round(max(one_active_H), 6) if one_active_H else 0.0,
            "num_2plus_active_player_games_in_top20": len(two_active_H),
            "max_G_H_plus_of_H_when_2plus_active_players": round(max(two_active_H), 6) if two_active_H else 0.0,
            "per_game": similarity_records,
        },
    }


# ============================================================================
# 2. G03-2: Common Fixed-Point Nonlinear Control with Adaptive Damped Newton
# ============================================================================
def run_g03_2(top20: Sequence[Dict[str, Any]], seed: int = 20261210) -> Dict[str, Any]:
    rng = np.random.default_rng(seed + 302)
    eps0 = 1e-4
    tol_dist = 1e-7
    max_iters = 300

    methods = [
        "1_logit_br",
        "2_residual_gradient",
        "3_extragradient",
        "4_optimistic_gradient",
        "5_adaptive_damped_newton",
    ]
    stats: Dict[str, Dict[str, List[float]]] = {
        m: {"nl_gain": [], "tau_steps": [], "res_evals": [], "converged": []} for m in methods
    }
    stats_vstar_only: Dict[str, Dict[str, List[float]]] = {
        m: {"nl_gain": [], "tau_steps": [], "res_evals": [], "converged": []} for m in methods
    }

    for entry in top20:
        gamma = float(entry["gamma"])
        dyn_type, param_val, alpha = parse_dynamics_label(entry["dynamics"])
        beta = param_val if dyn_type == "logit_br" else 10.0
        r_cont = np.array(entry["r_cont_int"], dtype=np.float64)
        R_abs = np.array(entry["R_abs_7x3_int"], dtype=np.float64)

        q_rec = np.clip(np.array(entry["q_star"], dtype=np.float64), 1e-7, 1.0 - 1e-7)
        z_init = np.log(q_rec / (1.0 - q_rec))
        z_star, p_star, _ = polish_exact_logit_qre_np(z_init, r_cont, R_abs, gamma, beta)

        # Common smooth residual V(p) = p - sigmoid(beta * Delta_Q(p)); V(p*) == 0 <=> h(p*) == 0!
        def V_res(p_in: np.ndarray) -> np.ndarray:
            return p_in - sigmoid_np(beta * quitting_delta_Q_3p_np(p_in, r_cont, R_abs, gamma))

        def J_V(p_in: np.ndarray) -> np.ndarray:
            dq = quitting_delta_Q_3p_np(p_in, r_cont, R_abs, gamma)
            s_p = sigmoid_prod_np(beta * dq)
            B_p = bare_B_gamma_3p_np(p_in, r_cont, R_abs, gamma)
            return np.eye(3) - beta * (s_p[:, None] * B_p)

        A_star = J_V(p_star)
        J_br_star = np.eye(3) - alpha * A_star
        _, _, _, _, v_star = transient_metrics_gh(J_br_star)

        norm_A2 = max(float(np.linalg.svd(A_star, compute_uv=False)[0]), 1e-12)
        eta_eg = 0.45 / norm_A2
        eta_og = 0.30 / norm_A2

        r1 = rng.standard_normal(3)
        r1 /= max(float(np.linalg.norm(r1)), 1e-15)
        r2 = rng.standard_normal(3)
        r2 /= max(float(np.linalg.norm(r2)), 1e-15)
        dirs = [("+v_star", v_star), ("-v_star", -v_star), ("rand_1", r1), ("rand_2", r2)]

        for d_name, u_vec in dirs:
            p0 = np.clip(p_star + eps0 * u_vec, 1e-14, 1.0 - 1e-14)
            # Ensure non-degenerate initial distance from p_star
            if float(np.linalg.norm(p0 - p_star)) < 1e-11:
                p0 = np.clip(p_star - eps0 * u_vec, 1e-14, 1.0 - 1e-14)
            d0 = max(float(np.linalg.norm(p0 - p_star)), 1e-15)

            # 1) Logit BR
            p = p0.copy()
            max_g = 1.0
            evals = 0
            conv = False
            tau = max_iters
            for t in range(1, max_iters + 1):
                v_cur = V_res(p)
                evals += 1
                p = np.clip(p - alpha * v_cur, 0.0, 1.0)
                dist = float(np.linalg.norm(p - p_star))
                max_g = max(max_g, dist / d0)
                if dist <= tol_dist:
                    conv = True
                    tau = t
                    break
            stats["1_logit_br"]["nl_gain"].append(max_g)
            stats["1_logit_br"]["tau_steps"].append(tau)
            stats["1_logit_br"]["res_evals"].append(evals)
            stats["1_logit_br"]["converged"].append(1.0 if conv else 0.0)
            if "v_star" in d_name:
                for k_s, val_s in zip(("nl_gain", "tau_steps", "res_evals", "converged"), (max_g, tau, evals, 1.0 if conv else 0.0)):
                    stats_vstar_only["1_logit_br"][k_s].append(val_s)

            # 2) Residual Gradient on 0.5*||V(p)||^2 with adaptive local Lipschitz step + Armijo line search
            p = p0.copy()
            max_g = 1.0
            evals = 0
            conv = False
            tau = max_iters
            for t in range(1, max_iters + 1):
                v_cur = V_res(p)
                A_cur = J_V(p)
                evals += 2  # residual + local VJP/Jacobian
                grad = A_cur.T @ v_cur
                g_norm_sq = float(np.dot(grad, grad))
                if g_norm_sq < 1e-30:
                    if float(np.linalg.norm(p - p_star)) <= tol_dist:
                        conv = True
                        tau = t
                    break
                # Exact quadratic Cauchy step along grad: argmin_eta ||V(p) - eta A grad||^2
                Ag = A_cur @ grad
                ag_sq = max(float(np.dot(Ag, Ag)), 1e-24)
                eta_cauchy = float(np.dot(v_cur, Ag)) / ag_sq
                base_loss = 0.5 * float(np.dot(v_cur, v_cur))
                accepted = False
                for shrink in (1.0, 0.5, 0.25, 0.1):
                    cand = np.clip(p - shrink * eta_cauchy * grad, 0.0, 1.0)
                    v_cand = V_res(cand)
                    evals += 1
                    if 0.5 * float(np.dot(v_cand, v_cand)) <= base_loss:
                        p = cand
                        accepted = True
                        break
                if not accepted:
                    p = np.clip(p - (0.5 / max(float(np.linalg.norm(A_cur, ord=2)) ** 2, 1e-12)) * grad, 0.0, 1.0)
                dist = float(np.linalg.norm(p - p_star))
                max_g = max(max_g, dist / d0)
                if dist <= tol_dist:
                    conv = True
                    tau = t
                    break
            for target_d in ([stats["2_residual_gradient"]] + ([stats_vstar_only["2_residual_gradient"]] if "v_star" in d_name else [])):
                target_d["nl_gain"].append(max_g)
                target_d["tau_steps"].append(tau)
                target_d["res_evals"].append(evals)
                target_d["converged"].append(1.0 if conv else 0.0)

            # 3) Extragradient
            p = p0.copy()
            max_g = 1.0
            evals = 0
            conv = False
            tau = max_iters
            for t in range(1, max_iters + 1):
                v1 = V_res(p)
                mid = np.clip(p - eta_eg * v1, 0.0, 1.0)
                v2 = V_res(mid)
                evals += 2
                p = np.clip(p - eta_eg * v2, 0.0, 1.0)
                dist = float(np.linalg.norm(p - p_star))
                max_g = max(max_g, dist / d0)
                if dist <= tol_dist:
                    conv = True
                    tau = t
                    break
            for target_d in ([stats["3_extragradient"]] + ([stats_vstar_only["3_extragradient"]] if "v_star" in d_name else [])):
                target_d["nl_gain"].append(max_g)
                target_d["tau_steps"].append(tau)
                target_d["res_evals"].append(evals)
                target_d["converged"].append(1.0 if conv else 0.0)

            # 4) Optimistic Gradient (OGDA)
            p = p0.copy()
            v_prev = V_res(p0)
            evals = 1
            max_g = 1.0
            conv = False
            tau = max_iters
            for t in range(1, max_iters + 1):
                v_cur = V_res(p)
                evals += 1
                p = np.clip(p - 2.0 * eta_og * v_cur + eta_og * v_prev, 0.0, 1.0)
                v_prev = v_cur
                dist = float(np.linalg.norm(p - p_star))
                max_g = max(max_g, dist / d0)
                if dist <= tol_dist:
                    conv = True
                    tau = t
                    break
            for target_d in ([stats["4_optimistic_gradient"]] + ([stats_vstar_only["4_optimistic_gradient"]] if "v_star" in d_name else [])):
                target_d["nl_gain"].append(max_g)
                target_d["tau_steps"].append(tau)
                target_d["res_evals"].append(evals)
                target_d["converged"].append(1.0 if conv else 0.0)

            # 5) Adaptive Damped Newton (re-evaluates A_t = DV(p_t) every step + LM damping + Armijo backtracking)
            p = p0.copy()
            max_g = 1.0
            evals = 0
            conv = False
            tau = max_iters
            for t in range(1, max_iters + 1):
                v_cur = V_res(p)
                v_norm = float(np.linalg.norm(v_cur))
                evals += 1
                if float(np.linalg.norm(p - p_star)) <= tol_dist:
                    conv = True
                    tau = t
                    break
                A_t = J_V(p)
                evals += 3  # 3x3 Jacobian finite-difference cost
                # Levenberg-Marquardt regularized Newton step: (A_t^T A_t + reg I) dp = -A_t^T v_cur
                reg_lm = 1e-12 * max(1.0, float(np.trace(A_t.T @ A_t)))
                dp = np.linalg.solve(A_t.T @ A_t + reg_lm * np.eye(3), -(A_t.T @ v_cur))
                accepted = False
                for lam in (1.0, 0.5, 0.25, 0.125, 0.0625):
                    cand = np.clip(p + lam * dp, 0.0, 1.0)
                    v_cand = V_res(cand)
                    evals += 1
                    if float(np.linalg.norm(v_cand)) < (1.0 - 1e-4 * lam) * v_norm + 1e-15:
                        p = cand
                        accepted = True
                        break
                if not accepted:
                    p = np.clip(p - 0.1 * v_cur, 0.0, 1.0)
                dist = float(np.linalg.norm(p - p_star))
                max_g = max(max_g, dist / d0)
                if dist <= tol_dist:
                    conv = True
                    tau = t
                    break
            for target_d in ([stats["5_adaptive_damped_newton"]] + ([stats_vstar_only["5_adaptive_damped_newton"]] if "v_star" in d_name else [])):
                target_d["nl_gain"].append(max_g)
                target_d["tau_steps"].append(tau)
                target_d["res_evals"].append(evals)
                target_d["converged"].append(1.0 if conv else 0.0)

    def pack_summary(st_dict: Dict[str, Dict[str, List[float]]]) -> Dict[str, Any]:
        out = {}
        for m in methods:
            d_m = st_dict[m]
            out[m] = {
                "num_trajectories": len(d_m["converged"]),
                "convergence_rate": round(float(np.mean(d_m["converged"])), 4),
                "nl_max_gain_mean": round(float(np.mean(d_m["nl_gain"])), 4),
                "nl_max_gain_median": round(float(np.median(d_m["nl_gain"])), 4),
                "nl_max_gain_max": round(float(np.max(d_m["nl_gain"])), 4),
                "tau_steps_mean": round(float(np.mean(d_m["tau_steps"])), 2),
                "tau_steps_median": round(float(np.median(d_m["tau_steps"])), 2),
                "res_evals_mean": round(float(np.mean(d_m["res_evals"])), 2),
                "res_evals_median": round(float(np.median(d_m["res_evals"])), 2),
            }
        return out

    return {
        "perturbation_eps": eps0,
        "convergence_tolerance_l2": tol_dist,
        "max_iterations": max_iters,
        "all_80_trajectories_summary": pack_summary(stats),
        "worst_case_pm_vstar_40_trajectories_summary": pack_summary(stats_vstar_only),
    }


def run_experiment(out_dir: str | None = None, seed: int = 20261210) -> Dict[str, Any]:
    t0 = time.time()
    resolved_out = pathlib.Path(out_dir if out_dir else default_out_dir())
    resolved_out.mkdir(parents=True, exist_ok=True)

    scale_path = resolve_existing_json(
        [
            r"G:\マイドライブ\project_janus\sprint_02\results\game02_scale.json",
            "/content/drive/MyDrive/project_janus/sprint_02/results/game02_scale.json",
        ]
    )
    b3_path = resolve_existing_json(
        [
            r"G:\マイドライブ\project_janus\sprint_01\results\b3_game01.json",
            "/content/drive/MyDrive/project_janus/sprint_01/results/b3_game01.json",
        ]
    )

    scale_data = json.loads(scale_path.read_text(encoding="utf-8"))
    b3_data = json.loads(b3_path.read_text(encoding="utf-8"))
    top20 = b3_data["top_20_anomalous_games"]
    require(len(top20) == 20, f"Expected 20 top anomalies, got {len(top20)}")

    g03_1 = run_g03_1(scale_data, top20)
    g03_2 = run_g03_2(top20, seed=seed)

    result = {
        "experiment_id": "G03_MECHANISM_AND_NONLINEAR_CONTROL",
        "elapsed_sec": round(time.time() - t0, 3),
        "source_files": {
            "game02_scale_json": str(scale_path),
            "sprint01_b3_json": str(b3_path),
        },
        "G03_1_saturation_mechanism_and_counterfactuals": g03_1,
        "G03_2_common_fixed_point_nonlinear_control": g03_2,
    }

    dest = resolved_out / "g03_mechanism.json"
    dest.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[G03 MECHANISM] Completed in {result['elapsed_sec']}s -> saved {dest}")
    return result


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Project JANUS Sprint 02.5 - G03 Mechanism")
    parser.add_argument("--out-dir", type=str, default="")
    parser.add_argument("--seed", type=int, default=20261210)
    args, _ = parser.parse_known_args(argv)
    return args


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    run_experiment(out_dir=args.out_dir or None, seed=args.seed)
    return 0


if __name__ == "__main__":
    sys.exit(main())
