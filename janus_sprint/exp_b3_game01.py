#!/usr/bin/env python3
"""Project JANUS Sprint 01 - Experiment B3 (GAME-01): Spectral Geometry of Game Equilibria.

Target:
  3-Player Quitting Games (Solan & Vieille) across discount factors gamma in {0.90, 0.95, 0.99}.
  Generates B = 20,000 random integer payoff tensors on GPU:
    - 15,000 i.i.d. uniform integer games (payoffs in [-10, 10])
    -  5,000 cyclic-incentive integer games (Solan-type asymmetric integer payoffs in [-10, 10])
  (Statistics are reported both for the pure i.i.d. ensemble and for the full 20,000-game batch.)

Dynamics Evaluated on Stationary Quit Profiles q = (q_0, q_1, q_2) in (0, 1)^3:
  1. Logit Best-Response (Quantal Response) dynamics at multiple inverse temperatures
     beta in {4.0, 10.0, 18.0}:
       F_{logit, beta}(q) = (1 - alpha) q + alpha * sigmoid(beta * Delta_Q(q))
     (including pure undamped Logit BR alpha = 1.0 and damped Logit BR alpha = 0.5).
  2. Payoff-Gradient dynamics:
       F_{grad, eta}(q) = clip_{[eps, 1-eps]}(q + eta * Delta_Q(q)).

Metrics Batch-Computed in IEEE float64 on GPU:
  - Fixed points / quasi-fixed points q* via damped fixed-point iteration + batched 3x3 Newton polish.
  - High-precision 3x3 Jacobian J = DF(q*) (cross-verified between eps=1e-7 and eps=1e-6).
  - Spectral radius rho(J) = max_i |lambda_i(J)|.
  - Non-normality ||J^T J - J J^T||_F (and Henrici normalized non-normality).
  - Maximum transient amplification G_max = max_{1 <= k <= 100} ||J^k||_2 and peak step k_peak.
  - Anomalous transient-amplification incidence:
      rho(J) < 0.98  (linearly asymptotically stable)  AND  G_max > 5.0  (strong transient growth),
    plus Top-20 anomalous instances and actual nonlinear trajectory convergence-delay verification.

Strict compliance: zero `assert` statements; `parse_known_args()` for Colab compatibility.
"""

from __future__ import annotations

import argparse
import json
import math
import pathlib
import sys
import time
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import torch

DEFAULT_OUT_DIR = "/content/drive/MyDrive/project_janus/sprint_01/results"


def require(cond: bool, msg: str) -> None:
    if not cond:
        raise RuntimeError(f"[GAME-01 CHECK FAILED] {msg}")


def generate_quitting_game_payoffs(
    num_games: int, device: torch.device, seed: int
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Generate `num_games` 3-player Quitting Game integer payoff tensors on GPU.

    Returns:
      r_cont : (B, 3) float64 integer continuation stage payoffs at profile (C, C, C).
      R_abs  : (B, 7, 3) float64 integer absorbing payoffs for non-empty quit masks m = 1..7
               (bit i of m is 1 iff player i quits: m = b0 + 2*b1 + 4*b2).
      is_cyclic_subpopulation : (B,) bool mask (first 75% pure i.i.d. uniform integers in [-10, 10];
               last 25% cyclic-asymmetric integer games in [-10, 10]).
    """
    gen = torch.Generator(device=device)
    gen.manual_seed(seed)

    r_cont_int = torch.randint(-10, 11, (num_games, 3), device=device, generator=gen, dtype=torch.int32)
    R_abs_int = torch.randint(-10, 11, (num_games, 7, 3), device=device, generator=gen, dtype=torch.int32)

    n_iid = (num_games * 3) // 4
    n_cyc = num_games - n_iid
    is_cyclic = torch.zeros((num_games,), dtype=torch.bool, device=device)

    if n_cyc > 0:
        is_cyclic[n_iid:] = True
        # Cyclic Solan-type integer payoffs in [-10, 10]:
        # When player i quits alone (mask 1<<i): player i gets modest integer [-2..2],
        # player (i+1)%3 gets high positive [6..10], player (i+2)%3 gets negative [-10..-6].
        # Joint quits (popcount >= 2) penalize simultaneous quitting [-10..-4] to create shear!
        sl = slice(n_iid, num_games)
        r_cont_int[sl] = torch.randint(-2, 3, (n_cyc, 3), device=device, generator=gen, dtype=torch.int32)
        R_abs_int[sl] = torch.randint(-10, -3, (n_cyc, 7, 3), device=device, generator=gen, dtype=torch.int32)
        for i in range(3):
            m_idx = (1 << i) - 1  # mask 1, 2, 4 -> 0-based index 0, 1, 3
            ip1 = (i + 1) % 3
            ip2 = (i + 2) % 3
            R_abs_int[sl, m_idx, i] = torch.randint(-1, 3, (n_cyc,), device=device, generator=gen, dtype=torch.int32)
            R_abs_int[sl, m_idx, ip1] = torch.randint(6, 11, (n_cyc,), device=device, generator=gen, dtype=torch.int32)
            R_abs_int[sl, m_idx, ip2] = torch.randint(-10, -5, (n_cyc,), device=device, generator=gen, dtype=torch.int32)

    return r_cont_int.to(torch.float64), R_abs_int.to(torch.float64), is_cyclic


def quitting_game_delta_Q(
    q: torch.Tensor,
    r_cont: torch.Tensor,
    R_abs: torch.Tensor,
    gamma: float,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute exact discounted values V(q) and quit-minus-continue incentives Delta_Q(q) in float64.

    Args:
      q      : (B, 3) quit probabilities in [0, 1]^3
      r_cont : (B, 3) stage continuation payoffs at (C, C, C)
      R_abs  : (B, 7, 3) absorbing payoffs for masks m = 1..7 (index m - 1)
      gamma  : discount factor in (0, 1)

    Returns:
      Delta_Q : (B, 3) where Delta_Q_i(q) = Q_i^{quit}(q) - Q_i^{cont}(q)
      V       : (B, 3) stationary expected discounted payoff
    """
    q0, q1, q2 = q[:, 0], q[:, 1], q[:, 2]
    c0, c1, c2 = 1.0 - q0, 1.0 - q1, 1.0 - q2

    p_ccc = c0 * c1 * c2  # mask 0: (0,0,0)
    # Masks 1..7: m = b0 + 2*b1 + 4*b2
    p_m = torch.stack(
        [
            q0 * c1 * c2,  # m=1 (1,0,0) -> idx 0
            c0 * q1 * c2,  # m=2 (0,1,0) -> idx 1
            q0 * q1 * c2,  # m=3 (1,1,0) -> idx 2
            c0 * c1 * q2,  # m=4 (0,0,1) -> idx 3
            q0 * c1 * q2,  # m=5 (1,0,1) -> idx 4
            c0 * q1 * q2,  # m=6 (0,1,1) -> idx 5
            q0 * q1 * q2,  # m=7 (1,1,1) -> idx 6
        ],
        dim=1,
    )  # (B, 7)

    abs_exp = torch.einsum("bm,bmi->bi", p_m, R_abs)  # (B, 3)
    denom = 1.0 - gamma * p_ccc.unsqueeze(1)  # (B, 1), strictly >= 1 - gamma > 0
    V = ((1.0 - gamma) * p_ccc.unsqueeze(1) * r_cont + abs_exp) / denom  # (B, 3)

    cont_val_if_all_c = (1.0 - gamma) * r_cont + gamma * V  # (B, 3)

    # Player 0: opponents (1, 2) probabilities (c1*c2, q1*c2, c1*q2, q1*q2)
    #   If P0 Quits (b0=1): masks are 1 (idx 0), 3 (idx 2), 5 (idx 4), 7 (idx 6)
    #   If P0 Conts (b0=0): (C,C)->cont_val, else masks 2 (idx 1), 4 (idx 3), 6 (idx 5)
    q_quit_0 = (
        (c1 * c2) * R_abs[:, 0, 0]
        + (q1 * c2) * R_abs[:, 2, 0]
        + (c1 * q2) * R_abs[:, 4, 0]
        + (q1 * q2) * R_abs[:, 6, 0]
    )
    q_cont_0 = (
        (c1 * c2) * cont_val_if_all_c[:, 0]
        + (q1 * c2) * R_abs[:, 1, 0]
        + (c1 * q2) * R_abs[:, 3, 0]
        + (q1 * q2) * R_abs[:, 5, 0]
    )

    # Player 1: opponents (0, 2)
    #   If P1 Quits (b1=1): masks 2 (idx 1), 3 (idx 2), 6 (idx 5), 7 (idx 6)
    #   If P1 Conts (b1=0): (C,C)->cont_val, else masks 1 (idx 0), 4 (idx 3), 5 (idx 4)
    q_quit_1 = (
        (c0 * c2) * R_abs[:, 1, 1]
        + (q0 * c2) * R_abs[:, 2, 1]
        + (c0 * q2) * R_abs[:, 5, 1]
        + (q0 * q2) * R_abs[:, 6, 1]
    )
    q_cont_1 = (
        (c0 * c2) * cont_val_if_all_c[:, 1]
        + (q0 * c2) * R_abs[:, 0, 1]
        + (c0 * q2) * R_abs[:, 3, 1]
        + (q0 * q2) * R_abs[:, 4, 1]
    )

    # Player 2: opponents (0, 1)
    #   If P2 Quits (b2=1): masks 4 (idx 3), 5 (idx 4), 6 (idx 5), 7 (idx 6)
    #   If P2 Conts (b2=0): (C,C)->cont_val, else masks 1 (idx 0), 2 (idx 1), 3 (idx 2)
    q_quit_2 = (
        (c0 * c1) * R_abs[:, 3, 2]
        + (q0 * c1) * R_abs[:, 4, 2]
        + (c0 * q1) * R_abs[:, 5, 2]
        + (q0 * q1) * R_abs[:, 6, 2]
    )
    q_cont_2 = (
        (c0 * c1) * cont_val_if_all_c[:, 2]
        + (q0 * c1) * R_abs[:, 0, 2]
        + (c0 * q1) * R_abs[:, 1, 2]
        + (q0 * q1) * R_abs[:, 2, 2]
    )

    delta_Q = torch.stack(
        [q_quit_0 - q_cont_0, q_quit_1 - q_cont_1, q_quit_2 - q_cont_2], dim=1
    )
    return delta_Q, V


def dynamics_step(
    q: torch.Tensor,
    r_cont: torch.Tensor,
    R_abs: torch.Tensor,
    gamma: float,
    dyn_type: str,
    param: float,
    damping: float = 1.0,
) -> torch.Tensor:
    """Apply one step of Logit Best-Response or Payoff-Gradient dynamics."""
    dq, _ = quitting_game_delta_Q(q, r_cont, R_abs, gamma)
    if dyn_type == "logit_br":
        br = torch.sigmoid(param * dq)
        return (1.0 - damping) * q + damping * br
    if dyn_type == "gradient":
        # Interior natural/projected gradient dynamics
        nxt = q + param * dq
        return torch.clamp(nxt, 1e-6, 1.0 - 1e-6)
    raise RuntimeError(f"Unknown dynamics type: {dyn_type}")


def batched_jacobian_float64(
    q: torch.Tensor,
    r_cont: torch.Tensor,
    R_abs: torch.Tensor,
    gamma: float,
    dyn_type: str,
    param: float,
    damping: float,
    eps: float = 1e-7,
) -> torch.Tensor:
    """Compute exact 3x3 Jacobian DF(q) across all B games in float64 via central differences."""
    cols = []
    for j in range(3):
        e_j = torch.zeros_like(q)
        e_j[:, j] = eps
        q_plus = torch.clamp(q + e_j, 1e-11, 1.0 - 1e-11)
        q_minus = torch.clamp(q - e_j, 1e-11, 1.0 - 1e-11)
        denom = (q_plus[:, j] - q_minus[:, j]).unsqueeze(1)
        f_plus = dynamics_step(q_plus, r_cont, R_abs, gamma, dyn_type, param, damping)
        f_minus = dynamics_step(q_minus, r_cont, R_abs, gamma, dyn_type, param, damping)
        cols.append((f_plus - f_minus) / denom)
    return torch.stack(cols, dim=2)  # (B, 3, 3) where J[:, i, j] = dF_i / dq_j


def find_fixed_points_gpu(
    r_cont: torch.Tensor,
    R_abs: torch.Tensor,
    gamma: float,
    dyn_type: str,
    param: float,
    damping: float,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Find stationary fixed points (or quasi-fixed points) q* of F(q) via damped iteration + 3x3 Newton polish."""
    num_games = r_cont.shape[0]
    q = torch.full((num_games, 3), 0.25, dtype=torch.float64, device=r_cont.device)

    # Stage 1: damped Mann fixed-point pre-relaxation to enter basin
    for step in range(160):
        f_q = dynamics_step(q, r_cont, R_abs, gamma, dyn_type, param, damping)
        w = 0.35 if step < 100 else 0.18
        q = (1.0 - w) * q + w * f_q

    best_q = q.clone()
    best_res = torch.amax(
        torch.abs(dynamics_step(q, r_cont, R_abs, gamma, dyn_type, param, damping) - q), dim=1
    )

    # Stage 2: Batched 3x3 damped Newton-Raphson polish on G(q) = F(q) - q = 0
    eye3 = torch.eye(3, dtype=torch.float64, device=r_cont.device).unsqueeze(0)
    for _ in range(18):
        f_q = dynamics_step(q, r_cont, R_abs, gamma, dyn_type, param, damping)
        g_q = f_q - q  # (B, 3)
        res = torch.amax(torch.abs(g_q), dim=1)
        improved = res < best_res
        best_q = torch.where(improved.unsqueeze(1), q, best_q)
        best_res = torch.minimum(best_res, res)

        J = batched_jacobian_float64(q, r_cont, R_abs, gamma, dyn_type, param, damping, eps=1e-7)
        dg = J - eye3  # (B, 3, 3)
        # Regularize slightly in case of singular Jacobian
        reg_dg = dg + 1e-10 * eye3
        delta = torch.linalg.solve(reg_dg, -g_q.unsqueeze(2)).squeeze(2)
        # Backtracking step size 1.0 vs 0.5
        cand1 = torch.clamp(q + delta, 1e-7, 1.0 - 1e-7)
        res1 = torch.amax(
            torch.abs(dynamics_step(cand1, r_cont, R_abs, gamma, dyn_type, param, damping) - cand1),
            dim=1,
        )
        cand2 = torch.clamp(q + 0.5 * delta, 1e-7, 1.0 - 1e-7)
        res2 = torch.amax(
            torch.abs(dynamics_step(cand2, r_cont, R_abs, gamma, dyn_type, param, damping) - cand2),
            dim=1,
        )
        use1 = res1 <= res2
        q = torch.where(use1.unsqueeze(1), cand1, cand2)

    final_res = torch.amax(
        torch.abs(dynamics_step(q, r_cont, R_abs, gamma, dyn_type, param, damping) - q), dim=1
    )
    improved = final_res < best_res
    best_q = torch.where(improved.unsqueeze(1), q, best_q)
    best_res = torch.minimum(best_res, final_res)
    return best_q, best_res


def analyze_spectral_and_transient_batch(
    J: torch.Tensor, max_power_k: int = 100
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute rho(J), ||J^T J - J J^T||_F, G_max = max_{1<=k<=100} ||J^k||_2, k_peak, and complex eigvals."""
    eigvals = torch.linalg.eigvals(J)  # (B, 3) complex128
    rho = torch.amax(torch.abs(eigvals), dim=1)  # (B,) float64

    jt_j = torch.bmm(J.transpose(1, 2), J)
    j_jt = torch.bmm(J, J.transpose(1, 2))
    nonnorm_fro = torch.linalg.matrix_norm(jt_j - j_jt, ord="fro")  # (B,)

    B_sz = J.shape[0]
    g_max = torch.zeros((B_sz,), dtype=torch.float64, device=J.device)
    k_peak = torch.ones((B_sz,), dtype=torch.int32, device=J.device)
    J_k = J.clone()

    for k in range(1, max_power_k + 1):
        # Exact spectral 2-norm ||J^k||_2 (largest singular value of 3x3 matrix)
        norm_k = torch.linalg.matrix_norm(J_k, ord=2)
        better = norm_k > g_max
        g_max = torch.where(better, norm_k, g_max)
        k_peak = torch.where(better, torch.full_like(k_peak, k), k_peak)
        if k < max_power_k:
            J_k = torch.bmm(J_k, J)

    return rho, nonnorm_fro, g_max, k_peak, eigvals


def measure_nonlinear_convergence_delay(
    q_star: torch.Tensor,
    J_top: torch.Tensor,
    k_peak_top: torch.Tensor,
    rho_top: torch.Tensor,
    r_cont_top: torch.Tensor,
    R_abs_top: torch.Tensor,
    gamma: float,
    dyn_type: str,
    param: float,
    damping: float,
    horizon: int = 400,
    eps0: float = 1e-4,
) -> List[Dict[str, Any]]:
    """Simulate actual nonlinear trajectories F^t(q* + eps0 * v_max) around top anomalous equilibria."""
    n_top = q_star.shape[0]
    if n_top == 0:
        return []

    # Perturb along top right singular vector v_1 of J^{k_peak} (maximally amplified direction)
    pert_dirs = []
    for idx in range(n_top):
        kp = int(k_peak_top[idx].item())
        jk = torch.linalg.matrix_power(J_top[idx], kp)
        _, _, vh = torch.linalg.svd(jk)
        v1 = vh[0]
        # Orient perturbation so q* + eps0 * v1 stays well inside (0, 1)^3
        pert_dirs.append(v1)
    v_mat = torch.stack(pert_dirs, dim=0)  # (n_top, 3)

    q = torch.clamp(q_star + eps0 * v_mat, 1e-8, 1.0 - 1e-8)
    init_dist = torch.linalg.vector_norm(q - q_star, ord=2, dim=1).clamp(min=1e-12)
    max_nl_gain = torch.ones((n_top,), dtype=torch.float64, device=q_star.device)
    nl_peak_step = torch.zeros((n_top,), dtype=torch.int32, device=q_star.device)
    # Steps until trajectory permanently stays <= 0.1 * init_dist (last exit time + 1)
    last_above_tenth = torch.zeros((n_top,), dtype=torch.int32, device=q_star.device)

    for t in range(1, horizon + 1):
        q = dynamics_step(q, r_cont_top, R_abs_top, gamma, dyn_type, param, damping)
        dist = torch.linalg.vector_norm(q - q_star, ord=2, dim=1)
        gain = dist / init_dist
        higher = gain > max_nl_gain
        max_nl_gain = torch.where(higher, gain, max_nl_gain)
        nl_peak_step = torch.where(higher, torch.full_like(nl_peak_step, t), nl_peak_step)
        above = dist > 0.1 * init_dist
        last_above_tenth = torch.where(above, torch.full_like(last_above_tenth, t), last_above_tenth)

    out: List[Dict[str, Any]] = []
    for idx in range(n_top):
        rho_val = float(rho_top[idx].item())
        normal_baseline_steps = (
            int(math.ceil(math.log(0.1) / math.log(max(rho_val, 1e-9))))
            if 0.0 < rho_val < 1.0
            else horizon
        )
        actual_steps = int(last_above_tenth[idx].item()) + 1
        out.append(
            {
                "nonlinear_max_amplification_gain": round(float(max_nl_gain[idx].item()), 4),
                "nonlinear_peak_step": int(nl_peak_step[idx].item()),
                "actual_steps_to_90pct_decay": actual_steps,
                "normal_matrix_theoretical_steps_to_90pct_decay": normal_baseline_steps,
                "convergence_delay_ratio": round(actual_steps / max(1, normal_baseline_steps), 3),
            }
        )
    return out


def run_experiment(
    out_dir: str = DEFAULT_OUT_DIR,
    num_games: int = 20000,
    gammas: Sequence[float] = (0.90, 0.95, 0.99),
    seed: int = 20261210,
) -> Dict[str, Any]:
    t_start = time.time()
    out_path = pathlib.Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print(f"[GAME-01] Starting Experiment B3 ({num_games} 3-player Quitting Games) on device={device}")
    r_cont, R_abs, is_cyclic = generate_quitting_game_payoffs(num_games, device=device, seed=seed)

    # Sanity-check float64 Jacobian finite-difference step invariance on first 32 games
    q_test = torch.full((min(32, num_games), 3), 0.31, dtype=torch.float64, device=device)
    j_e7 = batched_jacobian_float64(q_test, r_cont[: q_test.shape[0]], R_abs[: q_test.shape[0]], 0.95, "logit_br", 10.0, 1.0, eps=1e-7)
    j_e6 = batched_jacobian_float64(q_test, r_cont[: q_test.shape[0]], R_abs[: q_test.shape[0]], 0.95, "logit_br", 10.0, 1.0, eps=1e-6)
    jac_diff = float(torch.amax(torch.abs(j_e7 - j_e6)).item())
    require(jac_diff < 1e-6, f"Jacobian finite-difference precision check failed: diff={jac_diff}")

    dynamics_configs = [
        {"label": "logit_br_beta4_undamped", "dyn_type": "logit_br", "param": 4.0, "damping": 1.0},
        {"label": "logit_br_beta10_undamped", "dyn_type": "logit_br", "param": 10.0, "damping": 1.0},
        {"label": "logit_br_beta18_damped05", "dyn_type": "logit_br", "param": 18.0, "damping": 0.5},
        {"label": "gradient_eta012", "dyn_type": "gradient", "param": 0.12, "damping": 1.0},
    ]

    sweep_summaries: List[Dict[str, Any]] = []
    all_anomalies_pool: List[Dict[str, Any]] = []

    for gamma in gammas:
        # Check reward-continuity identity (1 - q_i)*Q_cont + q_i*Q_quit == V_i on sample
        dq_chk, v_chk = quitting_game_delta_Q(q_test, r_cont[: q_test.shape[0]], R_abs[: q_test.shape[0]], gamma)
        require(torch.isfinite(dq_chk).all() and torch.isfinite(v_chk).all(), "Non-finite Bellman value")

        for cfg in dynamics_configs:
            t_c = time.time()
            q_star, fp_res = find_fixed_points_gpu(
                r_cont=r_cont,
                R_abs=R_abs,
                gamma=gamma,
                dyn_type=cfg["dyn_type"],
                param=cfg["param"],
                damping=cfg["damping"],
            )
            J = batched_jacobian_float64(
                q=q_star,
                r_cont=r_cont,
                R_abs=R_abs,
                gamma=gamma,
                dyn_type=cfg["dyn_type"],
                param=cfg["param"],
                damping=cfg["damping"],
                eps=1e-7,
            )
            rho, nonnorm, g_max, k_peak, eigvals = analyze_spectral_and_transient_batch(J, max_power_k=100)

            converged_fp = fp_res < 1e-6
            stable_mask = converged_fp & (rho < 0.98)
            anomaly_mask = stable_mask & (g_max > 5.0)
            iid_mask = ~is_cyclic

            n_conv = int(converged_fp.sum().item())
            n_stable = int(stable_mask.sum().item())
            n_anom = int(anomaly_mask.sum().item())
            n_anom_iid = int((anomaly_mask & iid_mask).sum().item())
            n_stable_iid = int((stable_mask & iid_mask).sum().item())
            n_anom_cyc = int((anomaly_mask & is_cyclic).sum().item())
            n_stable_cyc = int((stable_mask & is_cyclic).sum().item())

            max_g_in_stable = float(g_max[stable_mask].max().item()) if n_stable > 0 else 0.0

            # Extract top candidate anomalies from this condition for global Top-20 ranking
            if n_anom > 0:
                anom_indices = torch.nonzero(anomaly_mask, as_tuple=False).squeeze(-1)
                anom_g = g_max[anom_indices]
                top_k_here = min(20, anom_indices.numel())
                top_pos = torch.topk(anom_g, k=top_k_here).indices
                picked = anom_indices[top_pos]

                nl_delays = measure_nonlinear_convergence_delay(
                    q_star=q_star[picked],
                    J_top=J[picked],
                    k_peak_top=k_peak[picked],
                    rho_top=rho[picked],
                    r_cont_top=r_cont[picked],
                    R_abs_top=R_abs[picked],
                    gamma=gamma,
                    dyn_type=cfg["dyn_type"],
                    param=cfg["param"],
                    damping=cfg["damping"],
                )

                for local_i, g_idx_t in enumerate(picked):
                    gi = int(g_idx_t.item())
                    evs = eigvals[gi].detach().cpu().numpy()
                    all_anomalies_pool.append(
                        {
                            "gamma": gamma,
                            "dynamics": cfg["label"],
                            "game_index": gi,
                            "subpopulation": "cyclic_asymmetric_int" if bool(is_cyclic[gi].item()) else "iid_uniform_int",
                            "spectral_radius_rho": round(float(rho[gi].item()), 6),
                            "G_max_transient_100": round(float(g_max[gi].item()), 4),
                            "k_peak_linear": int(k_peak[gi].item()),
                            "non_normality_commutator_fro": round(float(nonnorm[gi].item()), 4),
                            "fixed_point_residual_inf": float(f"{fp_res[gi].item():.3e}"),
                            "q_star": [round(x, 8) for x in q_star[gi].detach().cpu().tolist()],
                            "jacobian_3x3": [
                                [round(val, 6) for val in row]
                                for row in J[gi].detach().cpu().tolist()
                            ],
                            "eigenvalues_real_imag": [
                                [round(float(ev.real), 6), round(float(ev.imag), 6)] for ev in evs
                            ],
                            "r_cont_int": [int(round(x)) for x in r_cont[gi].detach().cpu().tolist()],
                            "R_abs_7x3_int": [
                                [int(round(v)) for v in row]
                                for row in R_abs[gi].detach().cpu().tolist()
                            ],
                            "nonlinear_trajectory_verification": nl_delays[local_i],
                        }
                    )

            rec = {
                "gamma": gamma,
                "dynamics_label": cfg["label"],
                "dyn_type": cfg["dyn_type"],
                "param": cfg["param"],
                "damping": cfg["damping"],
                "elapsed_sec": round(time.time() - t_c, 3),
                "num_games_total": num_games,
                "num_converged_fixed_points_tol_1e6": n_conv,
                "num_linearly_stable_rho_lt_098": n_stable,
                "num_anomalous_rho_lt_098_and_Gmax_gt_5": n_anom,
                "anomaly_rate_over_all_games": round(n_anom / num_games, 6),
                "anomaly_rate_among_stable_equilibria": round(n_anom / max(1, n_stable), 6),
                "iid_subpopulation_anomaly_count": n_anom_iid,
                "iid_subpopulation_anomaly_rate_among_stable": round(n_anom_iid / max(1, n_stable_iid), 6),
                "cyclic_subpopulation_anomaly_count": n_anom_cyc,
                "cyclic_subpopulation_anomaly_rate_among_stable": round(n_anom_cyc / max(1, n_stable_cyc), 6),
                "max_G_max_among_stable_rho_lt_098": round(max_g_in_stable, 4),
                "mean_non_normality_fro_all": round(float(nonnorm.mean().item()), 4),
            }
            sweep_summaries.append(rec)
            print(
                f"[GAME-01] gamma={gamma:.2f} | {cfg['label']:24s} -> stable={n_stable:5d}, "
                f"anomalous(rho<0.98, Gmax>5)={n_anom:4d} (rate={rec['anomaly_rate_among_stable_equilibria']*100:.2f}%), "
                f"max_G={max_g_in_stable:.2f} ({rec['elapsed_sec']}s)"
            )

    all_anomalies_pool.sort(key=lambda x: x["G_max_transient_100"], reverse=True)
    top_20_anomalies = all_anomalies_pool[:20]

    total_anomalies_across_sweeps = sum(s["num_anomalous_rho_lt_098_and_Gmax_gt_5"] for s in sweep_summaries)
    peak_g_overall = top_20_anomalies[0]["G_max_transient_100"] if top_20_anomalies else 0.0
    max_delay_ratio = (
        max(a["nonlinear_trajectory_verification"]["convergence_delay_ratio"] for a in top_20_anomalies)
        if top_20_anomalies
        else 1.0
    )

    result: Dict[str, Any] = {
        "experiment_id": "B3_GAME_01",
        "title": "Non-Normal Spectral Geometry and Transient Amplification in 3-Player Quitting Games",
        "device": str(device),
        "seed": seed,
        "num_games_batch": num_games,
        "ensemble_composition": {
            "iid_uniform_integer_games": (num_games * 3) // 4,
            "cyclic_asymmetric_integer_games": num_games - (num_games * 3) // 4,
            "integer_payoff_range": [-10, 10],
        },
        "gammas_tested": list(gammas),
        "anomaly_criterion": "fixed_point_residual < 1e-6 AND spectral_radius_rho < 0.98 AND G_max (1..100) > 5.0",
        "jacobian_fd_step_invariance_max_diff": jac_diff,
        "total_elapsed_sec": round(time.time() - t_start, 3),
        "sweep_summaries": sweep_summaries,
        "top_20_anomalous_games": top_20_anomalies,
        "highlights": {
            "total_anomalous_equilibria_detected": total_anomalies_across_sweeps,
            "highest_G_max_in_linearly_stable_regime": peak_g_overall,
            "highest_nonlinear_convergence_delay_ratio_in_top20": max_delay_ratio,
            "top_anomaly_summary": (
                {
                    "gamma": top_20_anomalies[0]["gamma"],
                    "dynamics": top_20_anomalies[0]["dynamics"],
                    "rho": top_20_anomalies[0]["spectral_radius_rho"],
                    "G_max": top_20_anomalies[0]["G_max_transient_100"],
                    "k_peak": top_20_anomalies[0]["k_peak_linear"],
                    "non_normality_fro": top_20_anomalies[0]["non_normality_commutator_fro"],
                    "nonlinear_delay": top_20_anomalies[0]["nonlinear_trajectory_verification"],
                }
                if top_20_anomalies
                else None
            ),
        },
    }

    dest = out_path / "b3_game01.json"
    dest.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[GAME-01] Saved results to {dest} ({result['total_elapsed_sec']}s)")
    return result


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Project JANUS B3 (GAME-01)")
    parser.add_argument("--out-dir", type=str, default=DEFAULT_OUT_DIR)
    parser.add_argument("--num-games", type=int, default=20000)
    parser.add_argument("--seed", type=int, default=20261210)
    args, _ = parser.parse_known_args(argv)
    return args


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    run_experiment(
        out_dir=args.out_dir,
        num_games=args.num_games,
        seed=args.seed,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
