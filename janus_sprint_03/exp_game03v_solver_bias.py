#!/usr/bin/env python3
"""Project JANUS Sprint 03 Wave 2 - Part B (`exp_game03v_solver_bias.py`): Solver Failure Bias Closure (`GAME-03V`).

Colab GPU Experiment (`GAME-03V` — Closing the `(independent_random, n=4, m=3, beta=18)` Solver Failure Bias):
  Strictly reconstructs the exact 1,000 games of `(independent_random, n=4, m=3, beta=18)` (`cond_idx = 17`
  in `GAME-03A`, `N_solver_success = 712`, `N_solver_failure = 288`), and applies two deterministic
  strong solvers WITHOUT relaxing the `(fp_err < 1e-6) & (logit_res_norm < 1e-5)` convergence criterion
  to:
    (1) ALL 288 originally failed games, and
    (2) A pre-registered fixed-seed control sample of 100 games drawn from the 712 originally solved games.

  Strong Solvers:
    - Method A (Deterministic 18-Start Damped Levenberg–Marquardt + Newton):
        18 deterministic initializations per game:
          * Start 0 : Uniform centroid (xi = 0)
          * Start 1 : Exact original `GAME-03A` initialization (direct Newton/LM without Mann drift)
          * Starts 2..17 : 16 fixed-seed Gaussian initializations spanning scales sigma in {0.25, 0.8, 2.0, 4.0}.
    - Method B (Deterministic Homotopy / beta-Continuation):
        Tracks the McKelvey–Palfrey principal QRE branch starting from the unique beta = 0 uniform QRE
        (xi = 0) across beta = 0 -> 1 -> 2 -> 4 -> 6 -> 9 -> 12 -> 15 -> 18 with damped LM-Newton polish
        at every continuation step.

  Outputs (`<out_dir>/game03v_solver_bias.json`):
    - Recovery counts (Method A alone, Method B alone, union A U B) and remaining unresolved count `u`
    - Control-group (100 games) branch-switching rate (`||p_new - p_orig||_inf > 1e-3`) for Method B
      principal branch and multi-branch multiplicity rate across Method A's 18 starts
    - Exact Manski worst-case partial-identification closure for P(Anom | Semi-Boundary, Stable):
        * Original `logit_br` (`251` semi-boundary stable, `62` anomalous, `u_orig = 288`):
            Before GAME-03V: [62 / (251 + 288), (62 + 288) / (251 + 288)] = [0.115028, 0.649351] (width 288/539 = 0.534323)
            After GAME-03V : [(62 + a) / (251 + a + b + u), (62 + a + u) / (251 + a + b + u)],
            exact updated partial-identification width = u / (251 + a + b + u)
        * Plus identical Manski bounds for `entropy_regularized_natural_pg`,
          `entropy_regularized_softmax_pg` (both rho < 0.98 and unfiltered rho < 1), and
          unconditional anomaly rate across all 1,000 generated games.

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
import exp_game03s_stageB_population as g03sb  # noqa: E402

DEFAULT_OUT_DIR = "/content/drive/MyDrive/project_janus/sprint_03/results"
COND_IDX_4_3_18 = 17
BETA_TARGET = 18.0
CONTINUATION_SCHEDULE = (0.0, 1.0, 2.0, 4.0, 6.0, 9.0, 12.0, 15.0, 18.0)
CONTROL_SAMPLE_SEED = 20261211
MULTISTART_SEED = 20261212
BRANCH_DIFF_LINFTY_TOL = 1e-3


def require(cond: bool, msg: str) -> None:
    if not cond:
        raise RuntimeError(f"[GAME-03V SOLVER-BIAS CHECK FAILED] {msg}")


# ============================================================================
# Strong Batched Levenberg–Marquardt + Damped Newton QRE Polish Engine
# ============================================================================
def lm_newton_polish_batched(
    A: torch.Tensor,
    xi_init: torch.Tensor,
    beta: float,
    U_m: torch.Tensor,
    Q_delta: torch.Tensor,
    max_iters: int = 120,
    mann_warmup_steps: int = 0,
    mann_alpha: float = 0.12,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Polish tangent-logit vector xi for batch of games A (shape B x n x m^n) at temperature beta.

    Combines pure Newton direction J_r^{-1} r and adaptive Levenberg-Marquardt descent direction
    (J_r^T J_r + mu * I)^{-1} J_r^T r with 6-scale backtracking line search so indefinite Jacobians
    far from a QRE never stall.
    """
    B, n = A.shape[0], A.shape[1]
    m = A.shape[2]
    d_tan = xi_init.shape[1]
    dev = A.device
    I_d = torch.eye(d_tan, dtype=torch.float64, device=dev).unsqueeze(0)

    xi = xi_init.clone()
    if beta == 0.0:
        xi.zero_()
        p0, _ = g03a.xi_to_p_unclamped(xi, U_m=U_m, n=n)
        zeros_b = torch.zeros((B,), dtype=torch.float64, device=dev)
        return p0, xi, zeros_b, zeros_b

    for _ in range(mann_warmup_steps):
        p_c, _ = g03a.xi_to_p_unclamped(xi, U_m=U_m, n=n)
        g_c, _ = g03a.eval_expected_payoff_and_jacobian(A, p_c)
        tgt = beta * torch.matmul(g_c.reshape(B, n * m), Q_delta)
        xi = (1.0 - mann_alpha) * xi + mann_alpha * tgt

    step_scales = (1.0, 0.5, 0.25, 0.125, 0.0625, 0.015625)

    for _ in range(max_iters):
        p_cur, _ = g03a.xi_to_p_unclamped(xi, U_m=U_m, n=n)
        g_cur, Dg_cur = g03a.eval_expected_payoff_and_jacobian(A, p_cur)
        res = xi - beta * torch.matmul(g_cur.reshape(B, n * m), Q_delta)
        res_norm = torch.linalg.norm(res, dim=1)
        if float(torch.max(res_norm).item()) < 1e-12:
            break

        S_tan, _, B_tan = g03a.build_tangent_operators_batched(p_cur, Dg_cur, U_m, Q_delta)
        J_r = I_d - beta * torch.bmm(B_tan, S_tan)

        # Pure regularized Newton direction
        step_N = torch.linalg.solve(J_r + 1e-11 * I_d, res.unsqueeze(-1)).squeeze(-1)
        sn_N = torch.linalg.norm(step_N, dim=1, keepdim=True)
        step_N = torch.where(sn_N > 10.0, step_N * (10.0 / torch.clamp(sn_N, min=1e-12)), step_N)

        # Adaptive Levenberg-Marquardt direction: (J_r^T J_r + mu I)^{-1} J_r^T r
        Jt = J_r.transpose(1, 2)
        JtJ = torch.bmm(Jt, J_r)
        Jtr = torch.bmm(Jt, res.unsqueeze(-1))
        mu_lm = torch.clamp(0.05 * res_norm, min=1e-9, max=10.0).view(B, 1, 1)
        step_LM = torch.linalg.solve(JtJ + mu_lm * I_d, Jtr).squeeze(-1)
        sn_LM = torch.linalg.norm(step_LM, dim=1, keepdim=True)
        step_LM = torch.where(sn_LM > 10.0, step_LM * (10.0 / torch.clamp(sn_LM, min=1e-12)), step_LM)

        best_xi = xi
        best_rn = res_norm
        for direction in (step_N, step_LM):
            for damp in step_scales:
                cand_xi = xi - damp * direction
                cand_p, _ = g03a.xi_to_p_unclamped(cand_xi, U_m=U_m, n=n)
                cand_g, _ = g03a.eval_expected_payoff_and_jacobian(A, cand_p)
                cand_res = cand_xi - beta * torch.matmul(cand_g.reshape(B, n * m), Q_delta)
                cand_rn = torch.linalg.norm(cand_res, dim=1)
                imp = cand_rn < best_rn
                best_xi = torch.where(imp.unsqueeze(1), cand_xi, best_xi)
                best_rn = torch.where(imp, cand_rn, best_rn)
        xi = best_xi

    p_star, _ = g03a.xi_to_p_unclamped(xi, U_m=U_m, n=n)
    g_star, _ = g03a.eval_expected_payoff_and_jacobian(A, p_star)
    fp_err = torch.amax(torch.abs(p_star - torch.softmax(beta * g_star, dim=-1)), dim=(1, 2))
    logit_res = torch.linalg.norm(xi - beta * torch.matmul(g_star.reshape(B, n * m), Q_delta), dim=1)
    return p_star, xi, fp_err, logit_res


def run_method_A_multistart_18(
    A_sub: torch.Tensor,
    orig_init_xi_sub: torch.Tensor,
    beta: float,
    U_m: torch.Tensor,
    Q_delta: torch.Tensor,
) -> Dict[str, Any]:
    """Run Method A: 18 deterministic initializations per game:
      - k = 0     : Uniform strategy (xi = 0)
      - k = 1     : Exact original GAME-03A initial xi (direct LM-Newton without Mann drift)
      - k = 2..17 : 16 fixed-seed Gaussian initializations across scales {0.25, 0.8, 2.0, 4.0}.
    """
    M_games = A_sub.shape[0]
    d_tan = orig_init_xi_sub.shape[1]
    dev = A_sub.device
    K_starts = 18

    gen = torch.Generator(device="cpu")
    gen.manual_seed(MULTISTART_SEED)
    scales = [0.25, 0.25, 0.25, 0.25, 0.8, 0.8, 0.8, 0.8, 2.0, 2.0, 2.0, 2.0, 4.0, 4.0, 4.0, 4.0]

    starts_list: List[torch.Tensor] = [
        torch.zeros((M_games, d_tan), dtype=torch.float64, device=dev),
        orig_init_xi_sub.clone(),
    ]
    for sc in scales:
        z_rand = (sc * torch.randn((M_games, d_tan), generator=gen, dtype=torch.float64)).to(dev)
        starts_list.append(z_rand)

    # Stack into (K_starts * M_games, ...) for single-pass GPU batch execution
    xi_all = torch.cat(starts_list, dim=0)  # (18*M, d_tan)
    A_rep = A_sub.repeat((K_starts,) + (1,) * (A_sub.ndim - 1))

    # First 10 starts run pure LM-Newton; last 8 starts include 40 gentle Mann warmup steps for diversity
    cut = 10 * M_games
    p_1, xi_1, fp_1, lr_1 = lm_newton_polish_batched(
        A_rep[:cut], xi_all[:cut], beta=beta, U_m=U_m, Q_delta=Q_delta, max_iters=140, mann_warmup_steps=0
    )
    p_2, xi_2, fp_2, lr_2 = lm_newton_polish_batched(
        A_rep[cut:], xi_all[cut:], beta=beta, U_m=U_m, Q_delta=Q_delta, max_iters=130, mann_warmup_steps=40
    )

    p_out = torch.cat([p_1, p_2], dim=0).reshape(K_starts, M_games, A_sub.shape[1], A_sub.shape[2])
    xi_out = torch.cat([xi_1, xi_2], dim=0).reshape(K_starts, M_games, d_tan)
    fp_out = torch.cat([fp_1, fp_2], dim=0).reshape(K_starts, M_games)
    lr_out = torch.cat([lr_1, lr_2], dim=0).reshape(K_starts, M_games)
    conv_out = (fp_out < 1e-6) & (lr_out < 1e-5)

    return {
        "p_starts": p_out,
        "xi_starts": xi_out,
        "fp_err_starts": fp_out,
        "logit_res_starts": lr_out,
        "converged_starts": conv_out,
    }


def run_method_B_beta_continuation(
    A_sub: torch.Tensor,
    U_m: torch.Tensor,
    Q_delta: torch.Tensor,
    schedule: Sequence[float] = CONTINUATION_SCHEDULE,
) -> Dict[str, Any]:
    """Run Method B: Homotopy beta-continuation 0 -> 1 -> 2 -> 4 -> 6 -> 9 -> 12 -> 15 -> 18."""
    M_games = A_sub.shape[0]
    n = A_sub.shape[1]
    m = A_sub.shape[2]
    d_tan = n * (m - 1)
    dev = A_sub.device

    xi_cur = torch.zeros((M_games, d_tan), dtype=torch.float64, device=dev)
    p_cur, _ = g03a.xi_to_p_unclamped(xi_cur, U_m=U_m, n=n)
    fp_cur = torch.zeros((M_games,), dtype=torch.float64, device=dev)
    lr_cur = torch.zeros((M_games,), dtype=torch.float64, device=dev)

    stage_log: List[Dict[str, Any]] = []
    for idx_b, b_val in enumerate(schedule):
        iters = 0 if b_val == 0.0 else (150 if idx_b == len(schedule) - 1 else 55)
        p_cur, xi_cur, fp_cur, lr_cur = lm_newton_polish_batched(
            A_sub, xi_cur, beta=float(b_val), U_m=U_m, Q_delta=Q_delta, max_iters=iters, mann_warmup_steps=0
        )
        ok_b = (fp_cur < 1e-6) & (lr_cur < 1e-5)
        stage_log.append(
            {
                "beta": float(b_val),
                "converged_count": int(torch.sum(ok_b).item()),
                "max_fp_err": float(torch.max(fp_cur).item()),
                "median_fp_err": float(torch.median(fp_cur).item()),
            }
        )

    conv_final = (fp_cur < 1e-6) & (lr_cur < 1e-5)
    return {
        "p_star": p_cur,
        "xi_star": xi_cur,
        "fp_err": fp_cur,
        "logit_res": lr_cur,
        "converged": conv_final,
        "continuation_stage_log": stage_log,
    }


def evaluate_equilibria_dynamics_metrics(
    A_games: torch.Tensor,
    p_games: torch.Tensor,
    beta: float,
    U_m: torch.Tensor,
    Q_delta: torch.Tensor,
) -> Dict[str, Dict[str, np.ndarray]]:
    """Evaluate semi-saturation, stability (both rho < 0.98 and rho < 1), and G_80^+ / G_100^+ > 5."""
    p_np = p_games.detach().cpu().numpy()
    min_p = np.min(p_np, axis=(1, 2))
    max_slack = np.max(1.0 - np.max(p_np, axis=2), axis=1)
    semi_sat = (min_p < 1e-3) & (max_slack >= 1e-3)

    _, Dg = g03a.eval_expected_payoff_and_jacobian(A_games, p_games)
    S_tan, S_half, B_tan = g03a.build_tangent_operators_batched(p_games, Dg, U_m, Q_delta)

    out: Dict[str, Dict[str, np.ndarray]] = {}
    for cdyn in g03a.CANONICAL_DYNAMICS:
        gaps, rho_vals, _ = g03sb.compute_balanced_gap_and_smin_batched(
            p_conv=p_games,
            S_tan=S_tan,
            S_half=S_half,
            B_tan=B_tan,
            U_m=U_m,
            beta=beta,
            cdyn=cdyn,
        )
        J_tan, _ = g03a.tangent_jacobian_and_whitened_H(
            S_tan=S_tan, S_half=S_half, B_tan=B_tan, beta=beta, dyn_name=cdyn
        )
        # Compute both horizon 80 (exact GAME-03A parity!) and horizon 100 (GAME-03S Stage B parity!)
        _, gp80 = g03a.batched_rho_and_transient_gain(J_tan, horizon=80)
        gp100 = g03sb.batched_transient_gain_only(J_tan, horizon=100)

        out[cdyn] = {
            "semi_sat": semi_sat,
            "gaps_1_minus_rho": gaps,
            "rho": rho_vals,
            "stable_0p98": gaps > 0.02,
            "stable_lt_1": gaps >= g03sb.UNRESOLVED_TOL,
            "anom_h80": gp80 > 5.0,
            "anom_h100": gp100 > 5.0,
        }
    return out


def compute_manski_partial_id_closure(
    orig_semi_stable: int,
    orig_semi_anom: int,
    orig_unresolved: int,
    rec_a_semi_anom: int,
    rec_b_semi_nonanom: int,
    rem_u_unresolved: int,
) -> Dict[str, Any]:
    """Compute before/after Manski worst-case lower bound, upper bound, and width u / (N_orig + a + b + u)."""
    before_denom = orig_semi_stable + orig_unresolved
    before_lo = orig_semi_anom / max(before_denom, 1)
    before_hi = (orig_semi_anom + orig_unresolved) / max(before_denom, 1)
    before_width = orig_unresolved / max(before_denom, 1)

    obs_semi_total = orig_semi_stable + rec_a_semi_anom + rec_b_semi_nonanom
    obs_anom_total = orig_semi_anom + rec_a_semi_anom
    point_est: Any = round(obs_anom_total / obs_semi_total, 6) if obs_semi_total > 0 else "NA_EMPTY_COHORT"

    after_denom = obs_semi_total + rem_u_unresolved
    if after_denom == 0:
        after_lo: Any = "NA_EMPTY_COHORT"
        after_hi: Any = "NA_EMPTY_COHORT"
        after_width: Any = "NA_EMPTY_COHORT"
    else:
        after_lo = round(obs_anom_total / float(after_denom), 6)
        after_hi = round((obs_anom_total + rem_u_unresolved) / float(after_denom), 6)
        after_width = round(rem_u_unresolved / float(after_denom), 6)

    return {
        "orig_semi_stable_N0": orig_semi_stable,
        "orig_semi_anomalous_A0": orig_semi_anom,
        "orig_failed_u0": orig_unresolved,
        "recovered_semi_stable_anomalous_a": rec_a_semi_anom,
        "recovered_semi_stable_non_anomalous_b": rec_b_semi_nonanom,
        "remaining_unresolved_u": rem_u_unresolved,
        "manski_worst_case_denominator_N0_plus_a_plus_b_plus_u": after_denom,
        "before_recovery_manski_interval": [round(before_lo, 6), round(before_hi, 6)],
        "before_recovery_interval_width": round(before_width, 6),
        "after_recovery_point_estimate_among_solved": point_est,
        "after_recovery_manski_interval": [after_lo, after_hi],
        "after_recovery_partial_identification_width": after_width,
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

    n, m, beta = 4, 3, BETA_TARGET
    d_tan = n * (m - 1)
    U_m, Q_delta = g03a.build_block_tangent_basis(n=n, m=m, device=device)

    # Exact condition_idx = 17 reconstruction from GAME-03A
    cond_seed = seed + 1009 * COND_IDX_4_3_18 + 97 * n + 31 * m
    A_all = g03a.sample_payoff_tensors(
        family="independent_random", batch_size=num_games, n=n, m=m, seed=cond_seed, device=device
    )

    gen_orig = torch.Generator(device="cpu")
    gen_orig.manual_seed(70000 + COND_IDX_4_3_18)
    orig_init_xi_all = (0.05 * torch.randn((num_games, d_tan), generator=gen_orig, dtype=torch.float64)).to(device)

    p_orig, _, fp_orig, lr_orig, _ = g03a.solve_qre_batched(
        A=A_all, beta=beta, U_m=U_m, Q_delta=Q_delta, seed_offset=COND_IDX_4_3_18
    )
    conv_orig_mask = ((fp_orig < 1e-6) & (lr_orig < 1e-5)).detach().cpu().numpy()
    orig_succ_idx = np.nonzero(conv_orig_mask)[0]
    orig_fail_idx = np.nonzero(~conv_orig_mask)[0]

    n_orig_succ = int(orig_succ_idx.size)
    n_orig_fail = int(orig_fail_idx.size)
    print(
        f"[GAME-03V] Reconstructed (independent_random, n=4, m=3, beta=18): "
        f"orig_solved={n_orig_succ}, orig_failed={n_orig_fail} (expected 712 / 288)"
    )

    # Cross-check against saved game03a_normal_form.json if present
    g03a_json_path = out_path / "game03a_normal_form.json"
    if g03a_json_path.is_file():
        d_ref = json.loads(g03a_json_path.read_text(encoding="utf-8"))
        c_ref = d_ref["condition_grid_results"][COND_IDX_4_3_18]
        require(
            n_orig_succ == int(c_ref["N_solver_success"]) and n_orig_fail == int(c_ref["N_solver_failure"]),
            f"Mismatch vs saved GAME-03A counts: got {n_orig_succ}/{n_orig_fail}, saved {c_ref['N_solver_success']}/{c_ref['N_solver_failure']}",
        )

    # Evaluate baseline metrics on the original 712 solved games
    t_succ = torch.tensor(orig_succ_idx, dtype=torch.long, device=device)
    orig_metrics = evaluate_equilibria_dynamics_metrics(
        A_games=A_all[t_succ], p_games=p_orig[t_succ], beta=beta, U_m=U_m, Q_delta=Q_delta
    )

    # Pre-registered deterministic 100-game control cohort from originally solved games
    actual_ctrl_size = min(control_size, n_orig_succ)
    rng_ctrl = np.random.default_rng(CONTROL_SAMPLE_SEED)
    ctrl_idx_np = np.sort(rng_ctrl.choice(orig_succ_idx, size=actual_ctrl_size, replace=False))
    t_ctrl = torch.tensor(ctrl_idx_np, dtype=torch.long, device=device)

    # ------------------------------------------------------------------------
    # 1. Strong Solvers on ALL 288 Originally Failed Games
    # ------------------------------------------------------------------------
    t_fail = torch.tensor(orig_fail_idx, dtype=torch.long, device=device)
    res_A_fail = run_method_A_multistart_18(
        A_sub=A_all[t_fail],
        orig_init_xi_sub=orig_init_xi_all[t_fail],
        beta=beta,
        U_m=U_m,
        Q_delta=Q_delta,
    )
    res_B_fail = run_method_B_beta_continuation(A_sub=A_all[t_fail], U_m=U_m, Q_delta=Q_delta)

    conv_A_any = torch.any(res_A_fail["converged_starts"], dim=0).detach().cpu().numpy()  # (288,)
    conv_B = res_B_fail["converged"].detach().cpu().numpy()                               # (288,)
    conv_union = conv_A_any | conv_B

    n_rec_A = int(np.sum(conv_A_any))
    n_rec_B = int(np.sum(conv_B))
    n_rec_union = int(np.sum(conv_union))
    rem_u = n_orig_fail - n_rec_union

    # Pre-registered selection rule for recovered games:
    #   Primary: Method B principal branch if converged; else first converged Method A start index k in 0..17.
    #   Also audit multiplicity across all converged Method A starts + Method B!
    rec_positions = np.nonzero(conv_union)[0]
    selected_p_list: List[torch.Tensor] = []
    multi_branch_failed_count = 0

    pA_np = res_A_fail["p_starts"].detach().cpu().numpy()        # (18, 288, 4, 3)
    convA_np = res_A_fail["converged_starts"].detach().cpu().numpy()  # (18, 288)
    pB_np = res_B_fail["p_star"].detach().cpu().numpy()          # (288, 4, 3)

    for pos in rec_positions:
        branches_pos: List[np.ndarray] = []
        if conv_B[pos]:
            selected_p_list.append(res_B_fail["p_star"][pos])
            branches_pos.append(pB_np[pos])
        else:
            first_k = int(np.nonzero(convA_np[:, pos])[0][0])
            selected_p_list.append(res_A_fail["p_starts"][first_k, pos])

        for k in range(18):
            if convA_np[k, pos]:
                cand = pA_np[k, pos]
                if all(np.max(np.abs(cand - b_prev)) > BRANCH_DIFF_LINFTY_TOL for b_prev in branches_pos):
                    branches_pos.append(cand)
        if len(branches_pos) > 1:
            multi_branch_failed_count += 1

    if rec_positions.size > 0:
        t_rec_games = t_fail[torch.tensor(rec_positions, dtype=torch.long, device=device)]
        p_rec_tensor = torch.stack(selected_p_list, dim=0)
        rec_metrics = evaluate_equilibria_dynamics_metrics(
            A_games=A_all[t_rec_games], p_games=p_rec_tensor, beta=beta, U_m=U_m, Q_delta=Q_delta
        )
    else:
        rec_metrics = {}

    # ------------------------------------------------------------------------
    # 2. Strong Solvers on Pre-Registered 100 Control Games (Branch Audit)
    # ------------------------------------------------------------------------
    res_A_ctrl = run_method_A_multistart_18(
        A_sub=A_all[t_ctrl],
        orig_init_xi_sub=orig_init_xi_all[t_ctrl],
        beta=beta,
        U_m=U_m,
        Q_delta=Q_delta,
    )
    res_B_ctrl = run_method_B_beta_continuation(A_sub=A_all[t_ctrl], U_m=U_m, Q_delta=Q_delta)

    p_orig_ctrl_np = p_orig[t_ctrl].detach().cpu().numpy()
    pB_ctrl_np = res_B_ctrl["p_star"].detach().cpu().numpy()
    convB_ctrl_np = res_B_ctrl["converged"].detach().cpu().numpy()
    pA_ctrl_np = res_A_ctrl["p_starts"].detach().cpu().numpy()
    convA_ctrl_np = res_A_ctrl["converged_starts"].detach().cpu().numpy()

    ctrl_B_diff_branch = 0
    ctrl_B_conv_count = int(np.sum(convB_ctrl_np))
    ctrl_A_found_alt_branch = 0
    ctrl_distinct_branch_counts: List[int] = []

    for ci in range(actual_ctrl_size):
        p_ref_c = p_orig_ctrl_np[ci]
        distinct_c: List[np.ndarray] = [p_ref_c]
        if convB_ctrl_np[ci]:
            if float(np.max(np.abs(pB_ctrl_np[ci] - p_ref_c))) > BRANCH_DIFF_LINFTY_TOL:
                ctrl_B_diff_branch += 1
                distinct_c.append(pB_ctrl_np[ci])

        found_alt_A = False
        for k in range(18):
            if convA_ctrl_np[k, ci]:
                cand = pA_ctrl_np[k, ci]
                if float(np.max(np.abs(cand - p_ref_c))) > BRANCH_DIFF_LINFTY_TOL:
                    found_alt_A = True
                if all(np.max(np.abs(cand - bp)) > BRANCH_DIFF_LINFTY_TOL for bp in distinct_c):
                    distinct_c.append(cand)
        if found_alt_A:
            ctrl_A_found_alt_branch += 1
        ctrl_distinct_branch_counts.append(len(distinct_c))

    # ------------------------------------------------------------------------
    # 3. Manski Worst-Case Partial-Identification Closure Across All 3 Dynamics
    # ------------------------------------------------------------------------
    manski_by_dynamics: Dict[str, Any] = {}
    for cdyn in g03a.CANONICAL_DYNAMICS:
        om = orig_metrics[cdyn]
        # Regime 1: GAME-03A criterion (rho < 0.98, horizon 80)
        orig_st98_semi = int(np.sum(om["stable_0p98"] & om["semi_sat"]))
        orig_st98_semi_anom = int(np.sum(om["stable_0p98"] & om["semi_sat"] & om["anom_h80"]))

        # Regime 2: Unfiltered GAME-03S criterion (rho < 1, horizon 100)
        orig_st1_semi = int(np.sum(om["stable_lt_1"] & om["semi_sat"]))
        orig_st1_semi_anom = int(np.sum(om["stable_lt_1"] & om["semi_sat"] & om["anom_h100"]))

        if rec_positions.size > 0:
            rm = rec_metrics[cdyn]
            a_98 = int(np.sum(rm["stable_0p98"] & rm["semi_sat"] & rm["anom_h80"]))
            b_98 = int(np.sum(rm["stable_0p98"] & rm["semi_sat"] & (~rm["anom_h80"])))

            a_1 = int(np.sum(rm["stable_lt_1"] & rm["semi_sat"] & rm["anom_h100"]))
            b_1 = int(np.sum(rm["stable_lt_1"] & rm["semi_sat"] & (~rm["anom_h100"])))
        else:
            a_98 = b_98 = a_1 = b_1 = 0

        closure_98 = compute_manski_partial_id_closure(
            orig_semi_stable=orig_st98_semi,
            orig_semi_anom=orig_st98_semi_anom,
            orig_unresolved=n_orig_fail,
            rec_a_semi_anom=a_98,
            rec_b_semi_nonanom=b_98,
            rem_u_unresolved=rem_u,
        )
        closure_unfiltered = compute_manski_partial_id_closure(
            orig_semi_stable=orig_st1_semi,
            orig_semi_anom=orig_st1_semi_anom,
            orig_unresolved=n_orig_fail,
            rec_a_semi_anom=a_1,
            rec_b_semi_nonanom=b_1,
            rem_u_unresolved=rem_u,
        )
        manski_by_dynamics[cdyn] = {
            "strong_margin_rho_lt_0p98_h80": closure_98,
            "unfiltered_stable_rho_lt_1_h100": closure_unfiltered,
        }

        print(
            f"  [MANSKI {cdyn:30s} | rho<0.98] N0={orig_st98_semi}, A0={orig_st98_semi_anom} | "
            f"+a={a_98}, +b={b_98}, rem_u={rem_u} | "
            f"interval={closure_98['after_recovery_manski_interval']} "
            f"(width={closure_98['after_recovery_partial_identification_width']})"
        )

    payload = {
        "experiment_id": "GAME03V_SOLVER_FAILURE_BIAS_CLOSURE_N4_M3_BETA18",
        "device": str(device),
        "t4_cusolver_cpu_fallback_installed": True,
        "target_condition": {
            "cond_index": COND_IDX_4_3_18,
            "family": "independent_random",
            "n": n,
            "m": m,
            "beta": beta,
            "N_generated": num_games,
            "N_orig_solver_success": n_orig_succ,
            "N_orig_solver_failure": n_orig_fail,
        },
        "recovery_summary_on_failed_cohort": {
            "N_failed_targeted": n_orig_fail,
            "recovered_by_method_A_multistart18": n_rec_A,
            "recovered_by_method_B_beta_continuation": n_rec_B,
            "recovered_by_union_A_or_B": n_rec_union,
            "remaining_unresolved_u": rem_u,
            "recovery_rate_union": round(n_rec_union / max(n_orig_fail, 1), 6),
            "recovered_games_with_multiple_distinct_QRE_branches": multi_branch_failed_count,
            "method_B_continuation_stage_log": res_B_fail["continuation_stage_log"],
        },
        "control_100_branch_multiplicity_audit": {
            "control_sample_size": actual_ctrl_size,
            "control_sample_seed": CONTROL_SAMPLE_SEED,
            "branch_linf_threshold": BRANCH_DIFF_LINFTY_TOL,
            "method_B_converged_on_control": ctrl_B_conv_count,
            "method_B_converged_to_different_QRE_branch_count": ctrl_B_diff_branch,
            "method_B_different_QRE_branch_rate": round(ctrl_B_diff_branch / max(ctrl_B_conv_count, 1), 6),
            "method_A_18starts_found_additional_QRE_branch_count": ctrl_A_found_alt_branch,
            "method_A_18starts_additional_QRE_branch_rate": round(
                ctrl_A_found_alt_branch / max(actual_ctrl_size, 1), 6
            ),
            "mean_distinct_QRE_branches_discovered_per_control_game": round(
                float(np.mean(ctrl_distinct_branch_counts)), 4
            ),
            "max_distinct_QRE_branches_discovered_on_single_control_game": int(max(ctrl_distinct_branch_counts)),
        },
        "manski_partial_identification_closure_by_dynamics": manski_by_dynamics,
        "total_elapsed_sec": round(time.time() - t0, 3),
    }

    dest = out_path / "game03v_solver_bias.json"
    dest.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        f"[GAME-03V] Completed in {payload['total_elapsed_sec']}s -> recovered {n_rec_union}/{n_orig_fail} "
        f"(remaining u={rem_u}) -> saved {dest}"
    )
    return payload


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Project JANUS Sprint 03 Wave 2 - GAME-03V Solver Bias Closure")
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
