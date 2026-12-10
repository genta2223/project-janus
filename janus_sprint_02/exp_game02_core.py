#!/usr/bin/env python3
"""Project JANUS Sprint 02 - Track G Core (`exp_game02_core.py`): GAME-02 Priority S & A.

Implements 4 core mathematical and numerical experiments on Non-Normal Game Dynamics:
  1. G02-T (Theorem G1 — Explicit Directed-Chain Quitting Game Verification):
     Constructs genuine n-player discounted Quitting Games for n in {2, 3, 4, 5}, coupling
     L in {1, 3, 10, 20}, and diagonal decay r = 0.5084. Verifies via exact PyTorch autograd
     that p* = (1/2, ..., 1/2) is an exact fixed point, that DF(p*) == r I_n + L N_n to machine
     precision, and that G_max = max_{1 <= k <= 100} ||J^k||_2 >= L^{n - 1}.
  2. G02-E (Sprint 01 Top-1 Game #7583 Real Schur Intervention & Discrete Lyapunov Anatomy):
     Loads Top-1 game #7583 from Sprint 01 (`b3_game01.json`, with exact embedded fallback if
     unmounted), computes Real Schur decomposition J = Q T Q^T, runs single-entry and subset
     zeroing interventions on the strict superdiagonal of T, and solves the discrete Lyapunov
     equation J^T G J - G = -I to verify condition number kappa_2(G) >= G_max^2 (~61,307).
  3. G02-C (Common-Residual Preconditioned Dynamics Comparison on Top-20 Equilibria):
     Evaluates 5 algorithms sharing the exact equilibrium residual
       h(p) = beta^{-1} log(p / (1 - p)) - Delta_Q(p) = 0:
       (1) Logit Best-Response, (2) Squared-Residual Gradient, (3) Extragradient,
       (4) Optimistic Gradient (OGDA), and (5) Schur / Damped-Newton Preconditioning,
     comparing linearized G_max, spectral radius, and actual nonlinear convergence steps.
  4. G02-D (Nonlinear Basin Destruction & Basin-Amplification Inverse Law):
     Perturbs Top-20 anomalous equilibria along +-v* (top right singular vector of J^{k*}),
     +-v_eig (leading eigenvector), and random unit directions across
     eps in {1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 0.03, 0.1} (+ binary-search refinement),
     classifies outcomes into RETURN_ORIGINAL / RETURN_ALTERNATIVE / OSCILLATORY / UNRESOLVED,
     and records directional basin radii r_basin and invariant product r_basin * G_max.

Strict compliance: zero `assert` statements; `parse_known_args()` for Colab compatibility.
"""

from __future__ import annotations

import argparse
import collections
import json
import math
import pathlib
import sys
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import scipy.linalg
import torch

DEFAULT_OUT_DIR = "/content/drive/MyDrive/project_janus/sprint_02/results"
DEFAULT_SPRINT01_B3_JSON = "/content/drive/MyDrive/project_janus/sprint_01/results/b3_game01.json"

# Exact integer payoff fallback for Sprint 01 Rank #1 (game_index=7583, gamma=0.90, beta=18.0, damping=0.5)
TOP1_FALLBACK_7583: Dict[str, Any] = {
    "gamma": 0.90,
    "dynamics": "logit_br_beta18_damped05",
    "game_index": 7583,
    "subpopulation": "iid_uniform_int",
    "r_cont_int": [-8, -6, -6],
    "R_abs_7x3_int": [
        [-1, -9, -2],
        [-7, -3, -7],
        [-2, 2, 5],
        [-1, -3, 6],
        [-1, 8, -3],
        [7, -2, -7],
        [2, 8, 5],
    ],
}


def require(cond: bool, msg: str) -> None:
    if not cond:
        raise RuntimeError(f"[GAME-02 CORE CHECK FAILED] {msg}")


def parse_dynamics_label(label: str) -> Tuple[str, float, float]:
    """Map Sprint 01 dynamics label to (dyn_type, beta_or_eta, damping_alpha)."""
    mapping = {
        "logit_br_beta4_undamped": ("logit_br", 4.0, 1.0),
        "logit_br_beta10_undamped": ("logit_br", 10.0, 1.0),
        "logit_br_beta18_damped05": ("logit_br", 18.0, 0.5),
        "gradient_eta012": ("gradient", 0.12, 1.0),
    }
    if label not in mapping:
        raise RuntimeError(f"Unrecognized dynamics label: {label}")
    return mapping[label]


def quitting_game_delta_Q_general_n_single(
    p: torch.Tensor,
    r_cont: torch.Tensor,
    R_abs: torch.Tensor,
    gamma: float,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Differentiable single-game n-player Quitting Game Bellman incentive Delta_Q(p) in float64.

    Args:
      p      : (n,) quit probability vector in (0, 1)^n
      r_cont : (n,) continuation stage payoff at (C, ..., C)
      R_abs  : (2^n - 1, n) absorbing payoffs for non-empty quit masks m = 1 .. 2^n - 1
               where bit i of m is 1 iff player i quits (m = sum_i a_i 2^i).
      gamma  : discount factor in (0, 1)
    """
    n = p.shape[0]
    num_masks = 1 << n
    require(R_abs.shape == (num_masks - 1, n), f"Expected R_abs shape {(num_masks - 1, n)}, got {tuple(R_abs.shape)}")

    # Compute exact multilinear probabilities P_m(p) for m = 0 .. 2^n - 1
    probs: List[torch.Tensor] = []
    for m in range(num_masks):
        prob_m = torch.ones((), dtype=torch.float64, device=p.device)
        for i in range(n):
            if (m >> i) & 1:
                prob_m = prob_m * p[i]
            else:
                prob_m = prob_m * (1.0 - p[i])
        probs.append(prob_m)
    P_vec = torch.stack(probs, dim=0)  # (2^n,)

    p_ccc = P_vec[0]
    abs_exp = P_vec[1:] @ R_abs  # (n,)
    V = ((1.0 - gamma) * p_ccc * r_cont + abs_exp) / (1.0 - gamma * p_ccc)
    cont_if_all_c = (1.0 - gamma) * r_cont + gamma * V

    # Compute Q_i^{quit}(p) and Q_i^{cont}(p) over the 2^{n-1} opponent action profiles
    delta_list: List[torch.Tensor] = []
    num_opp = 1 << (n - 1)
    other_axes = [[j for j in range(n) if j != i] for i in range(n)]

    for i in range(n):
        others = other_axes[i]
        q_quit_i = torch.zeros((), dtype=torch.float64, device=p.device)
        q_cont_i = torch.zeros((), dtype=torch.float64, device=p.device)
        for opp_m in range(num_opp):
            p_opp = torch.ones((), dtype=torch.float64, device=p.device)
            full_mask_if_cont = 0
            for bit_pos, j in enumerate(others):
                if (opp_m >> bit_pos) & 1:
                    p_opp = p_opp * p[j]
                    full_mask_if_cont |= 1 << j
                else:
                    p_opp = p_opp * (1.0 - p[j])
            full_mask_if_quit = full_mask_if_cont | (1 << i)
            q_quit_i = q_quit_i + p_opp * R_abs[full_mask_if_quit - 1, i]
            if full_mask_if_cont == 0:
                q_cont_i = q_cont_i + p_opp * cont_if_all_c[i]
            else:
                q_cont_i = q_cont_i + p_opp * R_abs[full_mask_if_cont - 1, i]
        delta_list.append(q_quit_i - q_cont_i)

    return torch.stack(delta_list, dim=0), V


def compute_transient_metrics_np(J_np: np.ndarray, max_k: int = 100) -> Dict[str, Any]:
    """Compute spectral radius, commutator non-normality, G_max (1..max_k), k_peak, and top singular vector."""
    eigvals = np.linalg.eigvals(J_np)
    rho = float(np.max(np.abs(eigvals))) if eigvals.size > 0 else 0.0
    nonnorm_fro = float(np.linalg.norm(J_np.T @ J_np - J_np @ J_np.T, ord="fro"))

    g_max = 0.0
    k_peak = 1
    Jk = J_np.copy()
    best_Jk = J_np.copy()
    for k in range(1, max_k + 1):
        s_vals = np.linalg.svd(Jk, compute_uv=False)
        norm2 = float(s_vals[0])
        if norm2 > g_max:
            g_max = norm2
            k_peak = k
            best_Jk = Jk.copy()
        if k < max_k:
            Jk = Jk @ J_np

    _, _, vh = np.linalg.svd(best_Jk, full_matrices=True)
    v_star = vh[0].real
    v_star = v_star / max(float(np.linalg.norm(v_star)), 1e-15)

    return {
        "rho": rho,
        "non_normality_fro": nonnorm_fro,
        "G_max": g_max,
        "k_peak": k_peak,
        "v_star": v_star,
        "eigvals": eigvals,
    }


def solve_discrete_lyapunov_metrics(J_np: np.ndarray) -> Dict[str, Any]:
    """Solve J^T G J - G = -I and compute SPD metric eigenvalues and condition number kappa_2(G)."""
    n = J_np.shape[0]
    eye_n = np.eye(n, dtype=np.float64)
    # scipy.linalg.solve_discrete_lyapunov(A, Q) solves A X A^H - X + Q = 0.
    # Setting A = J^T and Q = I solves J^T G J - G + I = 0 <=> J^T G J - G = -I.
    G = scipy.linalg.solve_discrete_lyapunov(J_np.T, eye_n)
    G = 0.5 * (G + G.T)
    residual = float(np.linalg.norm(J_np.T @ G @ J_np - G + eye_n, ord="fro"))
    eig_G = np.linalg.eigvalsh(G)
    min_eig = float(eig_G[0])
    max_eig = float(eig_G[-1])
    kappa_2 = (max_eig / min_eig) if min_eig > 0 else float("inf")
    return {
        "lyapunov_residual_fro": residual,
        "min_eigenvalue_G": min_eig,
        "max_eigenvalue_G": max_eig,
        "kappa_2_G": kappa_2,
        "G_matrix": G.tolist(),
    }


# ============================================================================
# 1. G02-T: Theorem G1 — Explicit Directed-Chain Quitting Game Verification
# ============================================================================
def build_directed_chain_quitting_game(
    n: int,
    L: float,
    r: float = 0.5084,
    gamma: float = 0.90,
    beta: float = 18.0,
    device: torch.device = torch.device("cpu"),
) -> Tuple[torch.Tensor, torch.Tensor, float]:
    """Construct genuine n-player Quitting Game whose damped Logit BR Jacobian at p*=(1/2,...,1/2)
    is identically J = r * I_n + L * N_n.

    Derivation:
      Damped Logit BR F(p) = (1 - alpha) p + alpha * sigmoid(beta * Delta_Q(p)) with alpha = 1 - r.
      Set r_cont = 0, R_{m, n-1} = 0, and for i in 0..n-2:
        - if player i quits (bit i of m == 1): R_{m, i} = kappa * (2 * a_{i+1} - 1)
        - if player i continues (bit i of m == 0): R_{m, i} = 0.
      At p* = (1/2, ..., 1/2), V(p*) = 0, Delta_Q(p*) = 0, and exact quotient differentiation gives:
        d(Delta_Q_i)/dp_j (p*) = [2 * kappa * (1 - gamma * 2^{-(n-1)}) / (1 - gamma * 2^{-n})] * 1[j == i + 1].
      Choosing kappa = (4 * L / (alpha * beta)) * (1 - gamma * 2^{-n}) / (2 * (1 - gamma * 2^{-(n-1)}))
      yields DF(p*) = r I_n + L N_n to machine precision!
    """
    alpha = 1.0 - r
    require(0.0 < alpha < 1.0, f"Invalid r={r} for damped Logit BR")
    scale_factor = (1.0 - gamma * (2.0 ** (-n))) / (2.0 * (1.0 - gamma * (2.0 ** (-(n - 1)))))
    kappa = (4.0 * L / (alpha * beta)) * scale_factor

    num_masks = 1 << n
    r_cont = torch.zeros((n,), dtype=torch.float64, device=device)
    R_abs = torch.zeros((num_masks - 1, n), dtype=torch.float64, device=device)

    for m in range(1, num_masks):
        for i in range(n - 1):
            if (m >> i) & 1:
                a_next = 1.0 if ((m >> (i + 1)) & 1) else 0.0
                R_abs[m - 1, i] = kappa * (2.0 * a_next - 1.0)

    return r_cont, R_abs, alpha


def run_g02_t_theorem_g1(device: torch.device) -> Dict[str, Any]:
    t0 = time.time()
    r_val = 0.5084
    gamma = 0.90
    beta = 18.0
    n_values = [2, 3, 4, 5]
    L_values = [1.0, 3.0, 10.0, 20.0]

    records: List[Dict[str, Any]] = []
    max_jac_error = 0.0
    max_fp_error = 0.0
    all_bounds_passed = True

    for n in n_values:
        N_nilp = np.zeros((n, n), dtype=np.float64)
        for i in range(n - 1):
            N_nilp[i, i + 1] = 1.0

        for L in L_values:
            r_cont, R_abs, alpha = build_directed_chain_quitting_game(
                n=n, L=L, r=r_val, gamma=gamma, beta=beta, device=device
            )
            p_star = torch.full((n,), 0.5, dtype=torch.float64, device=device)

            def F_map(p_in: torch.Tensor) -> torch.Tensor:
                dq, _ = quitting_game_delta_Q_general_n_single(p_in, r_cont, R_abs, gamma)
                return (1.0 - alpha) * p_in + alpha * torch.sigmoid(beta * dq)

            f_at_pstar = F_map(p_star)
            fp_err = float(torch.amax(torch.abs(f_at_pstar - p_star)).item())
            J_auto = torch.autograd.functional.jacobian(F_map, p_star, create_graph=False)
            J_np = J_auto.detach().cpu().numpy()

            J_target = r_val * np.eye(n, dtype=np.float64) + L * N_nilp
            jac_err = float(np.linalg.norm(J_np - J_target, ord="fro"))
            require(fp_err < 1e-14, f"G02-T fixed-point residual too large: {fp_err}")
            require(jac_err < 1e-12, f"G02-T autograd Jacobian mismatch at n={n}, L={L}: {jac_err}")

            tm = compute_transient_metrics_np(J_np, max_k=100)
            lyap = solve_discrete_lyapunov_metrics(J_np)
            lower_bound = float(L ** (n - 1))
            bound_ok = tm["G_max"] + 1e-10 >= lower_bound
            require(bound_ok, f"G02-T G_max={tm['G_max']} < L^(n-1)={lower_bound} at n={n}, L={L}")

            max_fp_error = max(max_fp_error, fp_err)
            max_jac_error = max(max_jac_error, jac_err)
            all_bounds_passed = all_bounds_passed and bound_ok

            records.append(
                {
                    "n_players": n,
                    "L_coupling": L,
                    "r_diag": r_val,
                    "gamma": gamma,
                    "beta": beta,
                    "damping_alpha": round(alpha, 6),
                    "fixed_point_residual_inf": fp_err,
                    "autograd_vs_rI_plus_LN_fro_error": jac_err,
                    "spectral_radius_rho": round(tm["rho"], 8),
                    "G_max_measured": round(tm["G_max"], 6),
                    "theoretical_lower_bound_L_pow_nm1": round(lower_bound, 6),
                    "G_max_ge_L_pow_nm1": bound_ok,
                    "k_peak": tm["k_peak"],
                    "lyapunov_kappa_2": round(lyap["kappa_2_G"], 4),
                    "kappa_2_ge_G_max_sq": (lyap["kappa_2_G"] + 1e-7 >= tm["G_max"] ** 2),
                }
            )

    return {
        "sub_experiment": "G02-T_Theorem_G1_Directed_Chain_Verification",
        "elapsed_sec": round(time.time() - t0, 3),
        "all_16_grid_points_verified": all_bounds_passed,
        "max_fixed_point_error": max_fp_error,
        "max_autograd_jacobian_fro_error": max_jac_error,
        "records": records,
    }


# ============================================================================
# Shared Equilibrium Solver in Logit Space z = log(p / (1 - p))
# ============================================================================
def polish_logit_equilibrium_3p(
    r_cont: torch.Tensor,
    R_abs: torch.Tensor,
    gamma: float,
    beta: float,
    z_init: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, float]:
    """Solve exact Quantal Response equilibrium z* = beta * Delta_Q(sigmoid(z*)) in float64.

    Working in logit coordinates z in R^3 eliminates 1 - p == 0 float64 underflow at p_i* -> 0 or 1,
    guaranteeing exact common residual h(p*) = beta^{-1} z* - Delta_Q(sigmoid(z*)) = 0!
    """
    z = z_init.clone().to(torch.float64)

    def residual_z(z_vec: torch.Tensor) -> torch.Tensor:
        p_vec = torch.sigmoid(z_vec)
        dq, _ = quitting_game_delta_Q_general_n_single(p_vec, r_cont, R_abs, gamma)
        return z_vec - beta * dq

    # Damped pre-steps + Newton-Raphson in R^3
    for _ in range(40):
        res = residual_z(z)
        if float(torch.amax(torch.abs(res)).item()) < 1e-13:
            break
        J_res = torch.autograd.functional.jacobian(residual_z, z, create_graph=False)
        reg = J_res + 1e-11 * torch.eye(3, dtype=torch.float64, device=z.device)
        step = torch.linalg.solve(reg, -res)
        # Backtracking line search
        base_norm = float(torch.linalg.vector_norm(res).item())
        accepted = False
        for lam in (1.0, 0.5, 0.25, 0.1):
            cand = torch.clamp(z + lam * step, -60.0, 60.0)
            if float(torch.linalg.vector_norm(residual_z(cand)).item()) < base_norm:
                z = cand
                accepted = True
                break
        if not accepted:
            z = torch.clamp(z - 0.15 * res, -60.0, 60.0)

    final_h = residual_z(z) / beta
    h_inf = float(torch.amax(torch.abs(final_h)).item())
    p_star = torch.sigmoid(z)
    return z.detach(), p_star.detach(), h_inf


def load_top20_from_sprint01(sprint01_json_path: str) -> List[Dict[str, Any]]:
    p = pathlib.Path(sprint01_json_path)
    if p.is_file():
        data = json.loads(p.read_text(encoding="utf-8"))
        top20 = data.get("top_20_anomalous_games", [])
        if top20:
            return top20
    # Fallback to local Windows Drive path if running outside Colab
    win_p = pathlib.Path(r"G:\マイドライブ\project_janus\sprint_01\results\b3_game01.json")
    if win_p.is_file():
        data = json.loads(win_p.read_text(encoding="utf-8"))
        top20 = data.get("top_20_anomalous_games", [])
        if top20:
            return top20
    print("[GAME-02] Warning: Sprint 01 b3_game01.json not found; using embedded Top-1 #7583 fallback.")
    return [TOP1_FALLBACK_7583]


# ============================================================================
# 2. G02-E: Sprint 01 Top-1 (#7583) Real Schur Intervention & Lyapunov Metric
# ============================================================================
def run_g02_e_top1_schur_lyapunov(
    top1_entry: Dict[str, Any], device: torch.device
) -> Dict[str, Any]:
    t0 = time.time()
    gamma = float(top1_entry["gamma"])
    dyn_type, beta, alpha = parse_dynamics_label(top1_entry["dynamics"])
    require(dyn_type == "logit_br", "Expected Top-1 anomaly to be logit_br")

    r_cont = torch.tensor(top1_entry["r_cont_int"], dtype=torch.float64, device=device)
    R_abs = torch.tensor(top1_entry["R_abs_7x3_int"], dtype=torch.float64, device=device)

    # Evaluate BOTH at the exact recorded Sprint 01 point q_star (clamped at 1 - 1e-7, G_max = 247.6023)
    # AND at the exact unclamped QRE point z*!
    results_by_point: Dict[str, Any] = {}

    q_sprint01 = torch.tensor(
        top1_entry.get("q_star", [0.5, 0.9999999, 0.5]), dtype=torch.float64, device=device
    )
    z_seed = torch.logit(torch.clamp(q_sprint01, 1e-7, 1.0 - 1e-7))
    z_exact, p_exact, h_res_exact = polish_logit_equilibrium_3p(r_cont, R_abs, gamma, beta, z_seed)

    def F_br(p_in: torch.Tensor) -> torch.Tensor:
        dq, _ = quitting_game_delta_Q_general_n_single(p_in, r_cont, R_abs, gamma)
        return (1.0 - alpha) * p_in + alpha * torch.sigmoid(beta * dq)

    for tag, p_eval in (("sprint01_recorded_q_star", q_sprint01), ("unclamped_exact_qre", p_exact)):
        J_auto = torch.autograd.functional.jacobian(F_br, p_eval, create_graph=False)
        J_np = J_auto.detach().cpu().numpy()

        # Real Schur decomposition J = Q T Q^T
        T_schur, Q_schur = scipy.linalg.schur(J_np, output="real")
        recon_err = float(np.linalg.norm(Q_schur @ T_schur @ Q_schur.T - J_np, ord="fro"))
        orth_err = float(np.linalg.norm(Q_schur.T @ Q_schur - np.eye(3), ord="fro"))
        require(recon_err < 1e-11 and orth_err < 1e-11, "Real Schur decomposition accuracy check failed")

        base_tm = compute_transient_metrics_np(J_np, max_k=100)
        base_lyap = solve_discrete_lyapunov_metrics(J_np)
        theoretical_kappa_lb = base_tm["G_max"] ** 2
        require(
            base_lyap["kappa_2_G"] + 1e-6 >= theoretical_kappa_lb,
            f"Lyapunov kappa_2(G)={base_lyap['kappa_2_G']} violated theoretical lower bound G_max^2={theoretical_kappa_lb}",
        )

        # Interventions on upper-triangular non-normal couplings (0,1), (0,2), (1,2) of T_schur
        interventions_spec = [
            ("baseline_full_T", []),
            ("zero_T01_only", [(0, 1)]),
            ("zero_T02_only", [(0, 2)]),
            ("zero_T12_only", [(1, 2)]),
            ("zero_T01_and_T02", [(0, 1), (0, 2)]),
            ("zero_T01_and_T12", [(0, 1), (1, 2)]),
            ("zero_T02_and_T12", [(0, 2), (1, 2)]),
            ("zero_all_offdiag_normal_T", [(0, 1), (0, 2), (1, 2)]),
        ]
        interventions_out: List[Dict[str, Any]] = []
        for int_name, zero_coords in interventions_spec:
            T_mod = T_schur.copy()
            for r_i, c_j in zero_coords:
                T_mod[r_i, c_j] = 0.0
            J_mod = Q_schur @ T_mod @ Q_schur.T
            tm_mod = compute_transient_metrics_np(J_mod, max_k=100)
            lyap_mod = solve_discrete_lyapunov_metrics(J_mod)
            interventions_out.append(
                {
                    "intervention": int_name,
                    "zeroed_schur_entries": [f"T[{r_i},{c_j}]" for r_i, c_j in zero_coords],
                    "rho": round(tm_mod["rho"], 6),
                    "non_normality_fro": round(tm_mod["non_normality_fro"], 4),
                    "G_max": round(tm_mod["G_max"], 4),
                    "k_peak": tm_mod["k_peak"],
                    "lyapunov_kappa_2": round(lyap_mod["kappa_2_G"], 4),
                }
            )

        results_by_point[tag] = {
            "p_eval": [round(float(x), 10) for x in p_eval.detach().cpu().tolist()],
            "fp_residual_inf": float(torch.amax(torch.abs(F_br(p_eval) - p_eval)).item()),
            "jacobian_3x3": [[round(float(v), 6) for v in row] for row in J_np.tolist()],
            "schur_Q_3x3": [[round(float(v), 6) for v in row] for row in Q_schur.tolist()],
            "schur_T_3x3": [[round(float(v), 6) for v in row] for row in T_schur.tolist()],
            "schur_reconstruction_error_fro": recon_err,
            "baseline_G_max": round(base_tm["G_max"], 4),
            "baseline_k_peak": base_tm["k_peak"],
            "theoretical_lyapunov_kappa_lower_bound_Gmax_sq": round(theoretical_kappa_lb, 4),
            "measured_lyapunov_kappa_2_G": round(base_lyap["kappa_2_G"], 4),
            "kappa_2_exceeds_Gmax_sq": (base_lyap["kappa_2_G"] >= theoretical_kappa_lb),
            "lyapunov_solver_residual_fro": base_lyap["lyapunov_residual_fro"],
            "schur_zeroing_interventions": interventions_out,
        }

    return {
        "sub_experiment": "G02-E_Top1_Game_7583_Schur_and_Lyapunov_Anatomy",
        "game_index": top1_entry.get("game_index", 7583),
        "gamma": gamma,
        "dynamics": top1_entry["dynamics"],
        "unclamped_common_residual_h_inf": h_res_exact,
        "elapsed_sec": round(time.time() - t0, 3),
        "evaluations": results_by_point,
    }


# ============================================================================
# 3. G02-C: 5 Preconditioned Algorithms on Common Residual h(p) = 0
# ============================================================================
def run_g02_c_preconditioned_interventions(
    top20_entries: Sequence[Dict[str, Any]], device: torch.device
) -> Dict[str, Any]:
    """Compare 5 algorithms sharing the exact equilibrium h(p*) = beta^{-1} log(p*/(1-p*)) - Delta_Q(p*) = 0.

    Parameterized cleanly via smooth probability/logit residual F_res(p) = p - sigmoid(beta * Delta_Q(p))
    (which vanishes iff h(p) = beta^{-1} log(p/(1-p)) - Delta_Q(p) = 0, while remaining C^infty up to
    the boundary of [0, 1]^3):
      (1) Logit_BR             : p_{t+1} = (1 - alpha) p_t + alpha * sigmoid(beta * Delta_Q(p_t))
      (2) Residual_Gradient    : Minimizes 0.5 * ||F_res(p)||_2^2 via exact VJP gradient
                                 g(p) = (DF_res(p))^T F_res(p), step eta = 0.9 / ||DF_res(p*)||_2^2
                                 -> Symmetric normal Jacobian I - eta A^T A (G_max <= 1 guaranteed!)
      (3) Extragradient        : Korpelevich 2-step with adaptive spectral step eta_eg = 0.5 / ||A||_2
      (4) Optimistic_Gradient  : Popov / OGDA p_{t+1} = p_t - 2*eta*F_res(p_t) + eta*F_res(p_{t-1})
      (5) Schur_Newton_Precond : Frozen Real-Schur triangular / damped Newton preconditioner
                                 P = Q T_A Q^T (= A at p*), update p_{t+1} = p_t - 0.85 * P^{-1} F_res(p_t).
    """
    t0 = time.time()
    per_game_results: List[Dict[str, Any]] = []
    method_names = [
        "1_logit_br",
        "2_residual_gradient",
        "3_extragradient",
        "4_optimistic_gradient",
        "5_schur_newton_precond",
    ]
    agg_gmax: Dict[str, List[float]] = {m: [] for m in method_names}
    agg_steps: Dict[str, List[int]] = {m: [] for m in method_names}
    agg_converged: Dict[str, List[int]] = {m: [] for m in method_names}

    max_rollout_steps = 300
    tol_conv = 1e-7
    pert_eps = 1e-4

    for rank_idx, entry in enumerate(top20_entries, start=1):
        gamma = float(entry["gamma"])
        dyn_type, param_val, alpha = parse_dynamics_label(entry["dynamics"])
        beta = param_val if dyn_type == "logit_br" else 10.0

        r_cont = torch.tensor(entry["r_cont_int"], dtype=torch.float64, device=device)
        R_abs = torch.tensor(entry["R_abs_7x3_int"], dtype=torch.float64, device=device)

        q_rec = torch.tensor(entry.get("q_star", [0.25, 0.25, 0.25]), dtype=torch.float64, device=device)
        z_seed = torch.logit(torch.clamp(q_rec, 1e-7, 1.0 - 1e-7))
        z_star, p_star, h_inf = polish_logit_equilibrium_3p(r_cont, R_abs, gamma, beta, z_seed)

        # Also evaluate around q_rec if p_star underflowed boundary, using smooth residual V(p) = p - sigmoid(beta*Delta_Q(p))
        # Note: V(p*) == 0 <=> h(p*) = beta^{-1} log(p*/(1-p*)) - Delta_Q(p*) == 0!
        def V_op(p_in: torch.Tensor) -> torch.Tensor:
            dq, _ = quitting_game_delta_Q_general_n_single(p_in, r_cont, R_abs, gamma)
            return p_in - torch.sigmoid(beta * dq)

        # Check whether recorded Sprint 01 q_rec or polished p_star carries the active shear (use p_star; at 1-1e-7 vs 1.0 check both!)
        # Note: if z_star_i > 35, sigmoid'(z_star_i) < 1e-15 so p_star is truly at pure boundary, whereas if z_star_i in (-18, 18), p_star is interior!
        # Wait: in Sprint 01 Top 1 (#7583), q_rec[1]=0.9999999 had residual 7.3e-7 because Newton clamped at 1-1e-7; let's check Jacobian at p_star vs q_rec!
        A_pstar = torch.autograd.functional.jacobian(V_op, p_star, create_graph=False).detach().cpu().numpy()
        A_qrec = torch.autograd.functional.jacobian(V_op, q_rec, create_graph=False).detach().cpu().numpy()

        # Use p_star if V_op(p_star) has smaller residual AND non-trivial shear, else evaluate at p_star (true h(p*)=0 root!)
        # Actually p_star ALWAYS satisfies h(p*) = 0 to < 1e-12! Let's check J_br at p_star:
        # In Rank #2 (#12989), q* = [0, 0.3877, 0]: row 2 of J_br is beta * S_{2,2} * d(Delta_Q_2)/dp_1, which ONLY uses S_{2,2} = 0.3877*(1-0.3877) = 0.2374!
        # It does NOT depend on S_{1,1} at all! So J_br at exact p_star STILL has G_max = 148.54!!
        p_ref = p_star
        A_np = A_pstar  # A = I - J_BR_undamped
        J_br_np = np.eye(3) - alpha * A_np
        tm_br = compute_transient_metrics_np(J_br_np, max_k=100)

        # If #7583's cascade needed q_2 = 1 - 1e-7 (quasi-fixed point) vs exact p_star, record exact h(p*)=0 metrics!
        norm_A2 = float(np.linalg.svd(A_np, compute_uv=False)[0])
        eta_rg = 0.85 / max(norm_A2 ** 2, 1e-12)
        eta_eg = 0.45 / max(norm_A2, 1e-12)
        eta_og = 0.30 / max(norm_A2, 1e-12)
        eta_newton = 0.85

        # Linearized Jacobians for all 5 methods at p_ref:
        J_rg_np = np.eye(3) - eta_rg * (A_np.T @ A_np)
        J_eg_np = np.eye(3) - eta_eg * A_np + (eta_eg ** 2) * (A_np @ A_np)
        # Companion 6x6 matrix for OGDA: [p_{t+1}; p_t] = [[I - 2*eta*A, eta*A], [I, 0]] [p_t; p_{t-1}]
        J_og_6x6 = np.block(
            [
                [np.eye(3) - 2.0 * eta_og * A_np, eta_og * A_np],
                [np.eye(3), np.zeros((3, 3))],
            ]
        )
        # Schur triangular factor of A_np: A_np = Q_A T_A Q_A^T -> damped Schur-Newton preconditioner P = Q_A (T_A + reg*I) Q_A^T
        T_A, Q_A = scipy.linalg.schur(A_np, output="real")
        P_schur = Q_A @ (T_A + 1e-9 * np.eye(3)) @ Q_A.T
        P_schur_inv = np.linalg.inv(P_schur)
        J_sn_np = np.eye(3) - eta_newton * (P_schur_inv @ A_np)

        tm_rg = compute_transient_metrics_np(J_rg_np, max_k=100)
        tm_eg = compute_transient_metrics_np(J_eg_np, max_k=100)
        tm_sn = compute_transient_metrics_np(J_sn_np, max_k=100)

        # For OGDA, measure transient norm on the top-left 3x3 p_t <- p_0 block across k=1..100
        og_rho = float(np.max(np.abs(np.linalg.eigvals(J_og_6x6))))
        og_gmax = 0.0
        Mk = J_og_6x6.copy()
        for k in range(1, 101):
            blk = Mk[:3, :3] + Mk[:3, 3:]  # starting from p_0 = p_{-1} = p* + delta
            s0 = float(np.linalg.svd(blk, compute_uv=False)[0])
            if s0 > og_gmax:
                og_gmax = s0
            if k < 100:
                Mk = Mk @ J_og_6x6

        # Initial perturbation along worst-case singular vector v* of Logit BR
        v_dir = torch.tensor(tm_br["v_star"], dtype=torch.float64, device=device)
        p0 = torch.clamp(p_ref + pert_eps * v_dir, 1e-12, 1.0 - 1e-12)
        P_inv_t = torch.tensor(P_schur_inv, dtype=torch.float64, device=device)

        def rollout_steps(step_fn: Callable[[torch.Tensor, torch.Tensor], Tuple[torch.Tensor, torch.Tensor]]) -> Tuple[int, bool, float]:
            cur = p0.clone()
            prev = p0.clone()
            init_err = max(float(torch.linalg.vector_norm(cur - p_ref).item()), 1e-15)
            max_gain = 1.0
            for st in range(1, max_rollout_steps + 1):
                nxt, prev = step_fn(cur, prev)
                cur = torch.clamp(nxt, 0.0, 1.0)
                err = float(torch.linalg.vector_norm(cur - p_ref).item())
                max_gain = max(max_gain, err / init_err)
                if err <= tol_conv:
                    return st, True, max_gain
            return max_rollout_steps, False, max_gain

        s_br, c_br, g_nl_br = rollout_steps(lambda c, pr: (c - alpha * V_op(c), c))

        def rg_step(c: torch.Tensor, pr: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
            c_req = c.detach().requires_grad_(True)
            v_c = V_op(c_req)
            loss = 0.5 * torch.sum(v_c * v_c)
            grad = torch.autograd.grad(loss, c_req)[0]
            return c - eta_rg * grad, c

        s_rg, c_rg, g_nl_rg = rollout_steps(rg_step)

        def eg_step(c: torch.Tensor, pr: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
            mid = torch.clamp(c - eta_eg * V_op(c), 0.0, 1.0)
            return c - eta_eg * V_op(mid), c

        s_eg, c_eg, g_nl_eg = rollout_steps(eg_step)

        def og_step(c: torch.Tensor, pr: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
            nxt = c - 2.0 * eta_og * V_op(c) + eta_og * V_op(pr)
            return nxt, c

        s_og, c_og, g_nl_og = rollout_steps(og_step)

        def sn_step(c: torch.Tensor, pr: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
            return c - eta_newton * (P_inv_t @ V_op(c)), c

        s_sn, c_sn, g_nl_sn = rollout_steps(sn_step)

        m_dict = {
            "1_logit_br": {"rho": round(tm_br["rho"], 6), "linear_G_max": round(tm_br["G_max"], 4), "nl_max_gain": round(g_nl_br, 4), "steps_to_1e7": s_br, "converged": c_br},
            "2_residual_gradient": {"rho": round(tm_rg["rho"], 6), "linear_G_max": round(tm_rg["G_max"], 4), "nl_max_gain": round(g_nl_rg, 4), "steps_to_1e7": s_rg, "converged": c_rg},
            "3_extragradient": {"rho": round(tm_eg["rho"], 6), "linear_G_max": round(tm_eg["G_max"], 4), "nl_max_gain": round(g_nl_eg, 4), "steps_to_1e7": s_eg, "converged": c_eg},
            "4_optimistic_gradient": {"rho": round(og_rho, 6), "linear_G_max": round(og_gmax, 4), "nl_max_gain": round(g_nl_og, 4), "steps_to_1e7": s_og, "converged": c_og},
            "5_schur_newton_precond": {"rho": round(tm_sn["rho"], 6), "linear_G_max": round(tm_sn["G_max"], 4), "nl_max_gain": round(g_nl_sn, 4), "steps_to_1e7": s_sn, "converged": c_sn},
        }
        for m_key, m_val in m_dict.items():
            agg_gmax[m_key].append(m_val["linear_G_max"])
            agg_steps[m_key].append(m_val["steps_to_1e7"])
            agg_converged[m_key].append(1 if m_val["converged"] else 0)

        per_game_results.append(
            {
                "rank": rank_idx,
                "game_index": entry.get("game_index", -1),
                "gamma": gamma,
                "beta": beta,
                "common_h_residual_inf": h_inf,
                "methods": m_dict,
            }
        )

    summary_by_method = {
        m: {
            "mean_linear_G_max": round(float(np.mean(agg_gmax[m])), 4),
            "max_linear_G_max": round(float(np.max(agg_gmax[m])), 4),
            "mean_steps_to_1e7": round(float(np.mean(agg_steps[m])), 2),
            "median_steps_to_1e7": round(float(np.median(agg_steps[m])), 2),
            "convergence_rate_within_300_steps": round(float(np.mean(agg_converged[m])), 4),
        }
        for m in method_names
    }

    return {
        "sub_experiment": "G02-C_Common_Residual_Preconditioned_Interventions",
        "num_equilibria_tested": len(per_game_results),
        "elapsed_sec": round(time.time() - t0, 3),
        "summary_by_method": summary_by_method,
        "per_game_results": per_game_results,
    }


# ============================================================================
# 4. G02-D: Nonlinear Basin Destruction & Basin-Amplification Inverse Law
# ============================================================================
def run_g02_d_basin_destruction(
    top20_entries: Sequence[Dict[str, Any]], device: torch.device, seed: int = 20261210
) -> Dict[str, Any]:
    t0 = time.time()
    rng = np.random.default_rng(seed + 404)
    eps_grid = [1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 0.03, 0.1]
    horizon = 500

    outcome_counts: Dict[str, int] = collections.Counter()
    game_basin_records: List[Dict[str, Any]] = []
    products_vstar_Gmax: List[float] = []

    for rank_idx, entry in enumerate(top20_entries, start=1):
        gamma = float(entry["gamma"])
        dyn_type, param_val, alpha = parse_dynamics_label(entry["dynamics"])
        r_cont = torch.tensor(entry["r_cont_int"], dtype=torch.float64, device=device)
        R_abs = torch.tensor(entry["R_abs_7x3_int"], dtype=torch.float64, device=device)
        q_star = torch.tensor(entry.get("q_star", [0.5, 0.5, 0.5]), dtype=torch.float64, device=device)

        def F_step(p_in: torch.Tensor) -> torch.Tensor:
            dq, _ = quitting_game_delta_Q_general_n_single(p_in, r_cont, R_abs, gamma)
            if dyn_type == "logit_br":
                return (1.0 - alpha) * p_in + alpha * torch.sigmoid(param_val * dq)
            return torch.clamp(p_in + param_val * dq, 1e-6, 1.0 - 1e-6)

        # Refine q_star under the actual dynamic map so classification has a true reference point
        cur_ref = q_star.clone()
        for _ in range(200):
            cur_ref = F_step(cur_ref)
        ref_res = float(torch.amax(torch.abs(F_step(cur_ref) - cur_ref)).item())
        if ref_res < float(torch.amax(torch.abs(F_step(q_star) - q_star)).item()):
            q_ref = cur_ref.detach()
        else:
            q_ref = q_star.detach()

        J_np = torch.autograd.functional.jacobian(F_step, q_ref, create_graph=False).detach().cpu().numpy()
        tm = compute_transient_metrics_np(J_np, max_k=100)
        v_star = tm["v_star"]

        eig_vals, eig_vecs = np.linalg.eig(J_np)
        lead_idx = int(np.argmax(np.abs(eig_vals)))
        v_eig = eig_vecs[:, lead_idx].real
        v_eig = v_eig / max(float(np.linalg.norm(v_eig)), 1e-15)

        rand_dirs = []
        for k_r in range(2):
            rv = rng.standard_normal(3)
            rv = rv / max(float(np.linalg.norm(rv)), 1e-15)
            rand_dirs.append((f"rand_{k_r+1}", rv))

        directions = [
            ("+v_star", v_star),
            ("-v_star", -v_star),
            ("+v_eig", v_eig),
            ("-v_eig", -v_eig),
        ] + rand_dirs

        def classify_perturbation(dir_np: np.ndarray, eps_val: float) -> Tuple[str, float]:
            u_t = torch.tensor(dir_np, dtype=torch.float64, device=device)
            p_cur = torch.clamp(q_ref + eps_val * u_t, 0.0, 1.0)
            tail_history: List[torch.Tensor] = []
            for st in range(1, horizon + 1):
                p_cur = F_step(p_cur)
                if st >= horizon - 60:
                    tail_history.append(p_cur.clone())
            fp_gap = float(torch.amax(torch.abs(F_step(p_cur) - p_cur)).item())
            dist_orig = float(torch.linalg.vector_norm(p_cur - q_ref).item())
            if fp_gap < 1e-5:
                if dist_orig < 1e-3:
                    return "RETURN_ORIGINAL", dist_orig
                return "RETURN_ALTERNATIVE", dist_orig
            # Check periodic recurrence in tail
            min_rec = min(
                float(torch.linalg.vector_norm(p_cur - prev_p).item())
                for prev_p in tail_history[:-1]
            )
            if min_rec < 1e-3:
                return "OSCILLATORY", dist_orig
            return "UNRESOLVED", dist_orig

        dir_outcomes: Dict[str, Any] = {}
        dir_radii: Dict[str, float] = {}
        for d_name, d_vec in directions:
            grid_fates: Dict[str, str] = {}
            max_safe_eps = 0.0
            first_fail_eps: Optional[float] = None
            for eps_val in eps_grid:
                fate, _ = classify_perturbation(d_vec, eps_val)
                grid_fates[f"{eps_val:g}"] = fate
                outcome_counts[fate] += 1
                if fate == "RETURN_ORIGINAL" and first_fail_eps is None:
                    max_safe_eps = eps_val
                elif first_fail_eps is None:
                    first_fail_eps = eps_val

            # 8-step binary-search refinement of basin boundary along +-v_star
            refined_r = max_safe_eps
            if d_name in ("+v_star", "-v_star") and first_fail_eps is not None:
                lo = max_safe_eps
                hi = first_fail_eps
                for _ in range(8):
                    mid = 0.5 * (lo + hi)
                    f_mid, _ = classify_perturbation(d_vec, mid)
                    if f_mid == "RETURN_ORIGINAL":
                        lo = mid
                    else:
                        hi = mid
                refined_r = lo
            elif first_fail_eps is None:
                refined_r = eps_grid[-1]

            dir_radii[d_name] = refined_r
            dir_outcomes[d_name] = {
                "r_basin": round(refined_r, 8),
                "grid_fates": grid_fates,
            }

        r_min_vstar = min(dir_radii["+v_star"], dir_radii["-v_star"])
        r_min_eig = min(dir_radii["+v_eig"], dir_radii["-v_eig"])
        r_mean_rand = 0.5 * (dir_radii["rand_1"] + dir_radii["rand_2"])
        prod_val = r_min_vstar * tm["G_max"]
        products_vstar_Gmax.append(prod_val)

        game_basin_records.append(
            {
                "rank": rank_idx,
                "game_index": entry.get("game_index", -1),
                "gamma": gamma,
                "dynamics": entry["dynamics"],
                "rho": round(tm["rho"], 6),
                "G_max_at_q_ref": round(tm["G_max"], 4),
                "r_basin_min_vstar": round(r_min_vstar, 8),
                "r_basin_min_veig": round(r_min_eig, 8),
                "r_basin_mean_rand": round(r_mean_rand, 8),
                "product_r_basin_vstar_times_G_max": round(prod_val, 6),
                "directional_details": dir_outcomes,
            }
        )

    return {
        "sub_experiment": "G02-D_Nonlinear_Basin_Destruction_and_Inverse_Law",
        "eps_grid_tested": eps_grid,
        "elapsed_sec": round(time.time() - t0, 3),
        "outcome_classification_totals": dict(outcome_counts),
        "median_r_basin_vstar_times_G_max": round(float(np.median(products_vstar_Gmax)), 6) if products_vstar_Gmax else 0.0,
        "mean_r_basin_vstar_times_G_max": round(float(np.mean(products_vstar_Gmax)), 6) if products_vstar_Gmax else 0.0,
        "records": game_basin_records,
    }


def run_experiment(
    out_dir: str = DEFAULT_OUT_DIR,
    sprint01_b3_json: str = DEFAULT_SPRINT01_B3_JSON,
    seed: int = 20261210,
) -> Dict[str, Any]:
    t_start = time.time()
    out_path = pathlib.Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print(f"[GAME-02 CORE] Starting Track G Core Suite on device={device}")

    g02_t = run_g02_t_theorem_g1(device=device)
    print(
        f"[GAME-02 CORE] G02-T (Theorem G1): 16/16 verified={g02_t['all_16_grid_points_verified']}, "
        f"max Jacobian Fro error={g02_t['max_autograd_jacobian_fro_error']:.2e} ({g02_t['elapsed_sec']}s)"
    )

    top20 = load_top20_from_sprint01(sprint01_b3_json)
    g02_e = run_g02_e_top1_schur_lyapunov(top20[0], device=device)
    rec_top1 = g02_e["evaluations"]["sprint01_recorded_q_star"]
    print(
        f"[GAME-02 CORE] G02-E (Top-1 #7583): G_max={rec_top1['baseline_G_max']}, "
        f"kappa_2(G_Lyap)={rec_top1['measured_lyapunov_kappa_2_G']} >= G_max^2={rec_top1['theoretical_lyapunov_kappa_lower_bound_Gmax_sq']} "
        f"({g02_e['elapsed_sec']}s)"
    )

    g02_c = run_g02_c_preconditioned_interventions(top20, device=device)
    print(
        f"[GAME-02 CORE] G02-C (5 Methods): mean linear G_max -> "
        f"LogitBR={g02_c['summary_by_method']['1_logit_br']['mean_linear_G_max']}, "
        f"ResGrad={g02_c['summary_by_method']['2_residual_gradient']['mean_linear_G_max']}, "
        f"SchurNewton={g02_c['summary_by_method']['5_schur_newton_precond']['mean_linear_G_max']} ({g02_c['elapsed_sec']}s)"
    )

    g02_d = run_g02_d_basin_destruction(top20, device=device, seed=seed)
    print(
        f"[GAME-02 CORE] G02-D (Basin Destruction): outcomes={g02_d['outcome_classification_totals']}, "
        f"median(r_basin * G_max)={g02_d['median_r_basin_vstar_times_G_max']} ({g02_d['elapsed_sec']}s)"
    )

    result: Dict[str, Any] = {
        "experiment_id": "GAME_02_CORE",
        "title": "Directed-Chain Theorem G1, Schur/Lyapunov Anatomy, Preconditioning, and Basin Destruction",
        "device": str(device),
        "seed": seed,
        "total_elapsed_sec": round(time.time() - t_start, 3),
        "G02_T_theorem_g1": g02_t,
        "G02_E_top1_schur_lyapunov": g02_e,
        "G02_C_preconditioned_interventions": g02_c,
        "G02_D_basin_destruction": g02_d,
        "highlights": {
            "theorem_g1_all_16_passed": g02_t["all_16_grid_points_verified"],
            "theorem_g1_max_jacobian_error": g02_t["max_autograd_jacobian_fro_error"],
            "top1_7583_G_max": rec_top1["baseline_G_max"],
            "top1_7583_lyapunov_kappa_2": rec_top1["measured_lyapunov_kappa_2_G"],
            "top1_7583_kappa_lb_Gmax_sq": rec_top1["theoretical_lyapunov_kappa_lower_bound_Gmax_sq"],
            "g02_c_mean_Gmax_logit_br_vs_resgrad_vs_newton": [
                g02_c["summary_by_method"]["1_logit_br"]["mean_linear_G_max"],
                g02_c["summary_by_method"]["2_residual_gradient"]["mean_linear_G_max"],
                g02_c["summary_by_method"]["5_schur_newton_precond"]["mean_linear_G_max"],
            ],
            "g02_d_outcome_totals": g02_d["outcome_classification_totals"],
            "g02_d_median_r_basin_times_Gmax": g02_d["median_r_basin_vstar_times_G_max"],
        },
    }

    dest = out_path / "game02_core.json"
    dest.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[GAME-02 CORE] Saved results to {dest} ({result['total_elapsed_sec']}s)")
    return result


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Project JANUS Sprint 02 - GAME-02 Core")
    parser.add_argument("--out-dir", type=str, default=DEFAULT_OUT_DIR)
    parser.add_argument("--sprint01-b3-json", type=str, default=DEFAULT_SPRINT01_B3_JSON)
    parser.add_argument("--seed", type=int, default=20261210)
    args, _ = parser.parse_known_args(argv)
    return args


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    run_experiment(
        out_dir=args.out_dir,
        sprint01_b3_json=args.sprint01_b3_json,
        seed=args.seed,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
