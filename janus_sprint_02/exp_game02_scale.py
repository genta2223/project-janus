#!/usr/bin/env python3
"""Project JANUS Sprint 02 - Track G Scale (`exp_game02_scale.py`): GAME-02 Priority B (G02-A/B).

Sweeps n-player Quitting Games across:
  - Player counts    : n in {2, 3, 4}
  - Discount factors : gamma in {0.50, 0.90, 0.95, 0.99, 0.999}
  - Fixed payoff ensemble: 2,000 identical integer payoff tensors per n reused across ALL gamma values
    so gamma-scaling laws of horizon multiplier D_gamma*, bare incentive Jacobian ||B_gamma||_F,
    logit-scaled Jacobian ||beta S B_gamma||_F, spectral radius rho(J), transient amplification G_max,
    and discrete Lyapunov condition number kappa_2(G_Lyap) are measured without sampling drift.

Also stratifies all converged stable equilibria into:
  1. Pure Corner (all n players saturated: min(q_i*, 1 - q_i*) < 1e-3)
  2. Semi-Boundary / Face-Edge (1 .. n-1 players saturated, >= 1 player interior)
  3. Strictly Interior (all n players interior: min(q_i*, 1 - q_i*) >= 1e-3)
and compares anomaly incidence (rho(J) < 0.98 and G_max > 5.0) across strata.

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

DEFAULT_OUT_DIR = "/content/drive/MyDrive/project_janus/sprint_02/results"


def require(cond: bool, msg: str) -> None:
    if not cond:
        raise RuntimeError(f"[GAME-02 SCALE CHECK FAILED] {msg}")


class BatchedQuittingGameEvaluator:
    """Vectorized float64 GPU Bellman evaluator for B parallel n-player Quitting Games."""

    def __init__(self, n: int, device: torch.device) -> None:
        self.n = n
        self.device = device
        self.num_masks = 1 << n
        # Binary mask matrix (2^n, n) in {0.0, 1.0}
        masks_arange = torch.arange(self.num_masks, device=device, dtype=torch.int64).unsqueeze(1)
        bit_shifts = torch.arange(n, device=device, dtype=torch.int64).unsqueeze(0)
        self.bits_bool = ((masks_arange >> bit_shifts) & 1).to(torch.bool)  # (2^n, n)
        self.bits_f64 = self.bits_bool.to(torch.float64)

        # Precompute opponent-mask index tables for each player i in 0..n-1
        self.num_opp = 1 << (n - 1)
        opp_ar = torch.arange(self.num_opp, device=device, dtype=torch.int64).unsqueeze(1)
        opp_sh = torch.arange(n - 1, device=device, dtype=torch.int64).unsqueeze(0)
        self.opp_bits_f64 = ((opp_ar >> opp_sh) & 1).to(torch.float64)  # (2^{n-1}, n-1)

        self.other_cols: List[List[int]] = []
        self.quit_abs_idx: List[torch.Tensor] = []
        self.cont_nonzero_abs_idx: List[torch.Tensor] = []

        for i in range(n):
            others = [j for j in range(n) if j != i]
            self.other_cols.append(others)
            full_if_cont = torch.zeros((self.num_opp,), dtype=torch.int64, device=device)
            for pos, j in enumerate(others):
                bit_col = (opp_ar.squeeze(1) >> pos) & 1
                full_if_cont = full_if_cont | (bit_col << j)
            full_if_quit = full_if_cont | (1 << i)
            # In R_abs (shape B x (2^n - 1) x n), mask m >= 1 lives at index m - 1
            self.quit_abs_idx.append(full_if_quit - 1)  # all >= 0, shape (2^{n-1},)
            # For cont: index 0 of opp_m has full_if_cont == 0 (all continue); opp_m >= 1 has full_if_cont >= 1
            self.cont_nonzero_abs_idx.append(full_if_cont[1:] - 1)  # shape (2^{n-1} - 1,)

    def delta_Q_and_D_gamma(
        self,
        q: torch.Tensor,
        r_cont: torch.Tensor,
        R_abs: torch.Tensor,
        gamma: float,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return (Delta_Q, D_gamma, V) for q of shape (B, n) in float64."""
        # P_all[b, m] = prod_j (q[b,j] if bit_{m,j}==1 else 1 - q[b,j]), shape (B, 2^n)
        q_exp = q.unsqueeze(1)  # (B, 1, n)
        b_f = self.bits_f64.unsqueeze(0)  # (1, 2^n, n)
        factors = b_f * q_exp + (1.0 - b_f) * (1.0 - q_exp)  # (B, 2^n, n)
        P_all = torch.prod(factors, dim=2)  # (B, 2^n)

        p_ccc = P_all[:, 0]  # (B,)
        D_gamma = 1.0 / (1.0 - gamma * p_ccc)  # (B,)
        abs_pay = torch.einsum("bm,bmi->bi", P_all[:, 1:], R_abs)  # (B, n)
        V = D_gamma.unsqueeze(1) * ((1.0 - gamma) * p_ccc.unsqueeze(1) * r_cont + abs_pay)
        cont_all_c = (1.0 - gamma) * r_cont + gamma * V  # (B, n)

        ob_f = self.opp_bits_f64.unsqueeze(0)  # (1, 2^{n-1}, n-1)
        dq_cols: List[torch.Tensor] = []
        for i in range(self.n):
            q_opp = q[:, self.other_cols[i]].unsqueeze(1)  # (B, 1, n-1)
            opp_probs = torch.prod(ob_f * q_opp + (1.0 - ob_f) * (1.0 - q_opp), dim=2)  # (B, 2^{n-1})

            r_quit_i = R_abs[:, self.quit_abs_idx[i], i]  # (B, 2^{n-1})
            q_quit_val = torch.sum(opp_probs * r_quit_i, dim=1)

            r_cont_nz_i = R_abs[:, self.cont_nonzero_abs_idx[i], i]  # (B, 2^{n-1} - 1)
            q_cont_val = opp_probs[:, 0] * cont_all_c[:, i] + torch.sum(
                opp_probs[:, 1:] * r_cont_nz_i, dim=1
            )
            dq_cols.append(q_quit_val - q_cont_val)

        return torch.stack(dq_cols, dim=1), D_gamma, V

    def bare_incentive_jacobian_B_gamma(
        self,
        q: torch.Tensor,
        r_cont: torch.Tensor,
        R_abs: torch.Tensor,
        gamma: float,
        eps: float = 1e-7,
    ) -> torch.Tensor:
        """Compute B_gamma = D_q(Delta_Q)(q) of shape (B, n, n) in float64 using interior-safe differences."""
        cols: List[torch.Tensor] = []
        for j in range(self.n):
            e_j = torch.zeros_like(q)
            e_j[:, j] = eps
            q_hi = torch.clamp(q + e_j, 0.0, 1.0)
            q_lo = torch.clamp(q - e_j, 0.0, 1.0)
            # Ensure non-zero step even if q[:, j] == 0.0 or 1.0
            at_zero = (q_hi[:, j] - q_lo[:, j]) < 0.5 * eps
            if at_zero.any():
                q_hi_fix = torch.where(q[:, j] < 0.5, q[:, j] + eps, q[:, j])
                q_lo_fix = torch.where(q[:, j] >= 0.5, q[:, j] - eps, q[:, j])
                q_hi[:, j] = torch.where(at_zero, q_hi_fix, q_hi[:, j])
                q_lo[:, j] = torch.where(at_zero, q_lo_fix, q_lo[:, j])
            denom = (q_hi[:, j] - q_lo[:, j]).unsqueeze(1)
            dq_hi, _, _ = self.delta_Q_and_D_gamma(q_hi, r_cont, R_abs, gamma)
            dq_lo, _, _ = self.delta_Q_and_D_gamma(q_lo, r_cont, R_abs, gamma)
            cols.append((dq_hi - dq_lo) / denom)
        return torch.stack(cols, dim=2)  # (B, n, n)


def solve_logit_equilibria_batched(
    ev: BatchedQuittingGameEvaluator,
    r_cont: torch.Tensor,
    R_abs: torch.Tensor,
    gamma: float,
    beta: float,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Solve z* = beta * Delta_Q(sigmoid(z*)) in unclamped logit space z in [-55, 55]^n.

    Returns:
      z_star   : (B, n) exact log-odds
      q_star   : (B, n) = sigmoid(z_star)
      fp_res_q : (B,) = ||sigmoid(beta * Delta_Q(q_star)) - q_star||_inf
    """
    B_sz = r_cont.shape[0]
    n = ev.n
    z = torch.full((B_sz, n), -0.8, dtype=torch.float64, device=r_cont.device)

    # Stage 1: Damped Mann relaxation in logit space
    for step in range(150):
        q = torch.sigmoid(z)
        dq, _, _ = ev.delta_Q_and_D_gamma(q, r_cont, R_abs, gamma)
        z_target = torch.clamp(beta * dq, -55.0, 55.0)
        w = 0.30 if step < 90 else 0.15
        z = (1.0 - w) * z + w * z_target

    best_z = z.clone()
    q_cur = torch.sigmoid(z)
    dq_cur, _, _ = ev.delta_Q_and_D_gamma(q_cur, r_cont, R_abs, gamma)
    best_res = torch.amax(torch.abs(torch.sigmoid(beta * dq_cur) - q_cur), dim=1)

    # Stage 2: Batched n x n Newton-Raphson polish on G(z) = z - beta * Delta_Q(sigmoid(z)) = 0
    # Note: D_z G(z) = I_n - beta * B_gamma(q) * diag(s(z)), where s_j(z) = sigmoid(z_j) * sigmoid(-z_j)!
    eye_n = torch.eye(n, dtype=torch.float64, device=r_cont.device).unsqueeze(0)
    for _ in range(20):
        q = torch.sigmoid(z)
        s_vec = torch.sigmoid(z) * torch.sigmoid(-z)  # exact without 1 - q cancellation!
        dq, _, _ = ev.delta_Q_and_D_gamma(q, r_cont, R_abs, gamma)
        g_z = z - beta * dq  # (B, n)

        res_q = torch.amax(torch.abs(torch.sigmoid(beta * dq) - q), dim=1)
        better = res_q < best_res
        best_z = torch.where(better.unsqueeze(1), z, best_z)
        best_res = torch.minimum(best_res, res_q)

        B_gam = ev.bare_incentive_jacobian_B_gamma(q, r_cont, R_abs, gamma, eps=1e-7)
        # D_z G = I - beta * B_gamma * diag(s_vec)
        J_z = eye_n - beta * (B_gam * s_vec.unsqueeze(1))
        reg_Jz = J_z + 1e-9 * eye_n
        delta_z = torch.linalg.solve(reg_Jz, -g_z.unsqueeze(2)).squeeze(2)
        delta_z = torch.clamp(delta_z, -12.0, 12.0)

        cand1 = torch.clamp(z + delta_z, -55.0, 55.0)
        q1 = torch.sigmoid(cand1)
        dq1, _, _ = ev.delta_Q_and_D_gamma(q1, r_cont, R_abs, gamma)
        res1 = torch.amax(torch.abs(torch.sigmoid(beta * dq1) - q1), dim=1)

        cand2 = torch.clamp(z + 0.5 * delta_z, -55.0, 55.0)
        q2 = torch.sigmoid(cand2)
        dq2, _, _ = ev.delta_Q_and_D_gamma(q2, r_cont, R_abs, gamma)
        res2 = torch.amax(torch.abs(torch.sigmoid(beta * dq2) - q2), dim=1)

        z = torch.where((res1 <= res2).unsqueeze(1), cand1, cand2)

    q_fin = torch.sigmoid(z)
    dq_fin, _, _ = ev.delta_Q_and_D_gamma(q_fin, r_cont, R_abs, gamma)
    res_fin = torch.amax(torch.abs(torch.sigmoid(beta * dq_fin) - q_fin), dim=1)
    better = res_fin < best_res
    best_z = torch.where(better.unsqueeze(1), z, best_z)
    best_res = torch.minimum(best_res, res_fin)

    return best_z, torch.sigmoid(best_z), best_res


def batched_discrete_lyapunov_kappa_gpu(J_stable: torch.Tensor) -> Tuple[torch.Tensor, float]:
    """Solve J^T G J - G = -I_n in batch on GPU via (I_{n^2} - J^T kron J^T) vec(G) = vec(I_n)."""
    m_cnt, n, _ = J_stable.shape
    if m_cnt == 0:
        return torch.empty((0,), dtype=torch.float64, device=J_stable.device), 0.0

    # (J^T kron J^T)_{(i,j), (u,v)} = J_{u, i} * J_{v, j}
    JT = J_stable.transpose(1, 2)  # (M, n, n)
    kron_JT = torch.einsum("bui,bvj->bijuv", J_stable, J_stable).reshape(m_cnt, n * n, n * n)
    eye_n2 = torch.eye(n * n, dtype=torch.float64, device=J_stable.device).unsqueeze(0)
    lhs = eye_n2 - kron_JT
    rhs = torch.eye(n, dtype=torch.float64, device=J_stable.device).reshape(1, n * n, 1).expand(m_cnt, n * n, 1)

    vec_G = torch.linalg.solve(lhs, rhs).reshape(m_cnt, n, n)
    G = 0.5 * (vec_G + vec_G.transpose(1, 2))

    # Check Lyapunov residual on first 32 matrices
    chk = min(32, m_cnt)
    eye_n = torch.eye(n, dtype=torch.float64, device=J_stable.device).unsqueeze(0)
    res = torch.linalg.matrix_norm(
        torch.bmm(torch.bmm(JT[:chk], G[:chk]), J_stable[:chk]) - G[:chk] + eye_n, ord="fro"
    )
    max_res = float(res.max().item())

    eigs = torch.linalg.eigvalsh(G)  # ascending (M, n)
    min_eig = torch.clamp(eigs[:, 0], min=1e-18)
    max_eig = eigs[:, -1]
    kappa = max_eig / min_eig
    return kappa, max_res


def run_experiment(
    out_dir: str = DEFAULT_OUT_DIR,
    num_games_per_n: int = 2000,
    player_counts: Sequence[int] = (2, 3, 4),
    gammas: Sequence[float] = (0.50, 0.90, 0.95, 0.99, 0.999),
    beta: float = 10.0,
    damping_alpha: float = 1.0,
    seed: int = 20261210,
) -> Dict[str, Any]:
    t_start = time.time()
    out_path = pathlib.Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print(
        f"[GAME-02 SCALE] Starting n in {list(player_counts)} x gamma in {list(gammas)} "
        f"({num_games_per_n} fixed tensors/n, beta={beta}, alpha={damping_alpha}) on device={device}"
    )

    grid_records: List[Dict[str, Any]] = []

    for n in player_counts:
        gen = torch.Generator(device=device)
        gen.manual_seed(seed + 777 * n)
        num_masks = 1 << n

        # Generate 2,000 fixed integer payoff tensors in [-10, 10] and REUSE across all gamma!
        r_cont = torch.randint(
            -10, 11, (num_games_per_n, n), device=device, generator=gen, dtype=torch.int32
        ).to(torch.float64)
        R_abs = torch.randint(
            -10, 11, (num_games_per_n, num_masks - 1, n), device=device, generator=gen, dtype=torch.int32
        ).to(torch.float64)

        ev = BatchedQuittingGameEvaluator(n=n, device=device)
        eye_n = torch.eye(n, dtype=torch.float64, device=device).unsqueeze(0)

        for gamma in gammas:
            t0 = time.time()
            z_star, q_star, fp_res = solve_logit_equilibria_batched(
                ev=ev, r_cont=r_cont, R_abs=R_abs, gamma=gamma, beta=beta
            )
            _, D_gamma, _ = ev.delta_Q_and_D_gamma(q_star, r_cont, R_abs, gamma)
            B_gamma = ev.bare_incentive_jacobian_B_gamma(q_star, r_cont, R_abs, gamma, eps=1e-7)

            # Exact s_i = sigmoid(z_i*) * sigmoid(-z_i*) avoids 1 - q_i* underflow
            s_vec = torch.sigmoid(z_star) * torch.sigmoid(-z_star)  # (B, n)
            beta_S_B = beta * (s_vec.unsqueeze(2) * B_gamma)  # (B, n, n)
            J = (1.0 - damping_alpha) * eye_n + damping_alpha * beta_S_B

            norm_B = torch.linalg.matrix_norm(B_gamma, ord="fro")
            norm_beta_SB = torch.linalg.matrix_norm(beta_S_B, ord="fro")

            eigvals = torch.linalg.eigvals(J)
            rho = torch.amax(torch.abs(eigvals), dim=1)

            g_max = torch.zeros((num_games_per_n,), dtype=torch.float64, device=device)
            Jk = J.clone()
            for k in range(1, 101):
                nk = torch.linalg.matrix_norm(Jk, ord=2)
                g_max = torch.maximum(g_max, nk)
                if k < 100:
                    Jk = torch.bmm(Jk, J)

            conv_mask = fp_res < 1e-6
            stable_mask = conv_mask & (rho < 0.98)
            anom_mask = stable_mask & (g_max > 5.0)

            # Boundary saturation classification (threshold: min(q_i*, 1 - q_i*) < 1e-3 <=> |z_i*| > 6.9068)
            sat_per_coord = torch.abs(z_star) > 6.9068  # (B, n)
            num_sat_players = sat_per_coord.sum(dim=1)  # 0 .. n
            pure_corner_mask = stable_mask & (num_sat_players == n)
            semi_boundary_mask = stable_mask & (num_sat_players >= 1) & (num_sat_players < n)
            strict_interior_mask = stable_mask & (num_sat_players == 0)

            n_stable = int(stable_mask.sum().item())
            n_anom = int(anom_mask.sum().item())

            if n_stable > 0:
                kappa_lyap, lyap_res = batched_discrete_lyapunov_kappa_gpu(J[stable_mask])
                require(lyap_res < 1e-7, f"Lyapunov GPU residual too high: {lyap_res}")
                median_kappa = float(torch.median(kappa_lyap).item())
                p95_kappa = float(torch.quantile(kappa_lyap, 0.95).item())
                max_kappa = float(kappa_lyap.max().item())

                d_st = D_gamma[stable_mask]
                b_st = norm_B[stable_mask]
                bsb_st = norm_beta_SB[stable_mask]
                g_st = g_max[stable_mask]
                rho_st = rho[stable_mask]

                mean_D = float(d_st.mean().item())
                p95_D = float(torch.quantile(d_st, 0.95).item())
                mean_B = float(b_st.mean().item())
                p95_B = float(torch.quantile(b_st, 0.95).item())
                mean_BSB = float(bsb_st.mean().item())
                max_G = float(g_st.max().item())
                p95_G = float(torch.quantile(g_st, 0.95).item())
                mean_rho = float(rho_st.mean().item())
            else:
                median_kappa = p95_kappa = max_kappa = 0.0
                mean_D = p95_D = mean_B = p95_B = mean_BSB = max_G = p95_G = mean_rho = 0.0

            n_pure = int(pure_corner_mask.sum().item())
            n_semi = int(semi_boundary_mask.sum().item())
            n_int = int(strict_interior_mask.sum().item())

            anom_pure = int((anom_mask & pure_corner_mask).sum().item())
            anom_semi = int((anom_mask & semi_boundary_mask).sum().item())
            anom_int = int((anom_mask & strict_interior_mask).sum().item())

            rec = {
                "n_players": n,
                "gamma": gamma,
                "horizon_ceiling_1_over_1_minus_gamma": round(1.0 / (1.0 - gamma), 3),
                "num_games": num_games_per_n,
                "num_converged_tol_1e6": int(conv_mask.sum().item()),
                "num_stable_rho_lt_098": n_stable,
                "num_anomalous_Gmax_gt_5": n_anom,
                "anomaly_rate_among_stable": round(n_anom / max(1, n_stable), 6),
                "strata_among_stable": {
                    "pure_corner_count": n_pure,
                    "pure_corner_fraction": round(n_pure / max(1, n_stable), 6),
                    "pure_corner_anomaly_count": anom_pure,
                    "semi_boundary_count": n_semi,
                    "semi_boundary_fraction": round(n_semi / max(1, n_stable), 6),
                    "semi_boundary_anomaly_count": anom_semi,
                    "semi_boundary_anomaly_share_of_all_anomalies": round(anom_semi / max(1, n_anom), 6),
                    "strict_interior_count": n_int,
                    "strict_interior_fraction": round(n_int / max(1, n_stable), 6),
                    "strict_interior_anomaly_count": anom_int,
                },
                "scaling_metrics_on_stable": {
                    "mean_D_gamma_star": round(mean_D, 4),
                    "p95_D_gamma_star": round(p95_D, 4),
                    "mean_norm_B_gamma_fro": round(mean_B, 4),
                    "p95_norm_B_gamma_fro": round(p95_B, 4),
                    "mean_norm_beta_S_B_fro": round(mean_BSB, 4),
                    "mean_rho_J": round(mean_rho, 6),
                    "p95_G_max": round(p95_G, 4),
                    "max_G_max": round(max_G, 4),
                    "median_kappa_2_Lyap": round(median_kappa, 4),
                    "p95_kappa_2_Lyap": round(p95_kappa, 4),
                    "max_kappa_2_Lyap": round(max_kappa, 4),
                },
                "elapsed_sec": round(time.time() - t0, 3),
            }
            grid_records.append(rec)
            print(
                f"[GAME-02 SCALE] n={n}, gamma={gamma:<5g} | stable={n_stable:4d}, anom={n_anom:4d} "
                f"({rec['anomaly_rate_among_stable']*100:5.2f}%, semi_share={rec['strata_among_stable']['semi_boundary_anomaly_share_of_all_anomalies']*100:5.1f}%) | "
                f"mean||B||={mean_B:7.2f}, maxG={max_G:8.2f} ({rec['elapsed_sec']}s)"
            )

    result: Dict[str, Any] = {
        "experiment_id": "GAME_02_SCALE",
        "title": "Multi-Player (n=2,3,4) x Discount Horizon (gamma -> 0.999) Scaling of Non-Normal Quitting Equilibria",
        "device": str(device),
        "seed": seed,
        "num_games_per_player_count": num_games_per_n,
        "player_counts": list(player_counts),
        "gammas": list(gammas),
        "beta": beta,
        "damping_alpha": damping_alpha,
        "total_elapsed_sec": round(time.time() - t_start, 3),
        "grid_records": grid_records,
        "highlights": {
            "anomaly_rates_by_n_and_gamma": {
                f"n{r['n_players']}_g{r['gamma']}": r["anomaly_rate_among_stable"] for r in grid_records
            },
            "max_G_max_by_n_and_gamma": {
                f"n{r['n_players']}_g{r['gamma']}": r["scaling_metrics_on_stable"]["max_G_max"]
                for r in grid_records
            },
            "semi_boundary_anomaly_share_by_n_at_g099": {
                f"n{r['n_players']}": r["strata_among_stable"]["semi_boundary_anomaly_share_of_all_anomalies"]
                for r in grid_records
                if abs(r["gamma"] - 0.99) < 1e-9
            },
        },
    }

    dest = out_path / "game02_scale.json"
    dest.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[GAME-02 SCALE] Saved results to {dest} ({result['total_elapsed_sec']}s)")
    return result


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Project JANUS Sprint 02 - GAME-02 Scale")
    parser.add_argument("--out-dir", type=str, default=DEFAULT_OUT_DIR)
    parser.add_argument("--num-games", type=int, default=2000)
    parser.add_argument("--beta", type=float, default=10.0)
    parser.add_argument("--damping", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=20261210)
    args, _ = parser.parse_known_args(argv)
    return args


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    run_experiment(
        out_dir=args.out_dir,
        num_games_per_n=args.num_games,
        beta=args.beta,
        damping_alpha=args.damping,
        seed=args.seed,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
