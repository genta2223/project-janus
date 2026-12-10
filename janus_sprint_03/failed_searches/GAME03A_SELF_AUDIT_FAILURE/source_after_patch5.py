#!/usr/bin/env python3
"""Project JANUS Sprint 03 Wave 1 - Part B (`exp_game03a_normal_form.py`): Normal-Form Universality (`GAME-03A`).

Colab GPU Experiment (`GAME-03A` — Universality of the Saturation–Stability–Shear Trade-off
Beyond Quitting Games):
  Batched GPU sweep (1,000 finite normal-form games per condition in float64) over:
    - Players n in {2, 3, 4} x Actions m in {2, 3} x Inverse temperatures beta in {3, 10, 18}
    - Game families:
        * `independent_random` (all n in {2, 3, 4}, m in {2, 3}, beta in {3, 10, 18})
        * `common_payoff`      (all n in {2, 3, 4}, m in {2, 3}, beta in {3, 10, 18})
        * `potential`          (2-player exact potential games, m in {2, 3}, beta in {3, 10, 18})
        * `zero_sum`           (2-player zero-sum games, m in {2, 3}, beta in {3, 10, 18})
    - Three QRE-consistent dynamics sharing the identical QRE fixed point p* on Delta_m^n:
        1. `logit_br`   : Damped Logit Best Response (eta = 0.5)
        2. `softmax_pg` : Entropy-Regularized Softmax Policy Gradient (tangent velocity ~ S^2 g)
        3. `natural_pg` : Natural Policy Gradient / Multiplicative Weights (tangent velocity ~ S g)

  Exact orthonormal simplex tangent-space Jacobian J in R^{n(m-1) x n(m-1)} (verified against
  central finite differences of each nonlinear simplex update map at startup) measures:
    - Anomaly amplification rate P(G_H^+(J) > 5 | rho(J) < 0.98)
    - Saturation Risk Ratio P(Anom | Sat) / P(Anom | ~Sat) (both semi-saturated & any-saturated)
    - Inverse-free sensitivity-whitened similarity transform H = S_eff^{-1/2} J S_eff^{1/2}
      classifying every anomaly into Metric-type (G_H(H) <= 1.05) vs Coupling-type (G_H(H) > 1.05)
    - Top-20 anomalous equilibria Sensitivity Uniformization Counterfactual S(lambda)
      (testing whether removing boundary saturation lambda: 0 -> 1 destabilizes rho(J) > 1).

Includes Colab T4 cuSOLVER CPU fallback patch on `torch.linalg.solve` at module load.
Strict compliance: zero `assert` statements; `parse_known_args()` support.
"""

from __future__ import annotations

import argparse
import json
import math
import pathlib
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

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

DEFAULT_OUT_DIR = "/content/drive/MyDrive/project_janus/sprint_03/results"
LBR_ETA = 0.5
SPG_ALPHA = 0.5   # step eta_spg = SPG_ALPHA * beta on softmax logits: theta += 0.5 * Sigma(p) * (beta*g - log p)
NPG_ALPHA = 0.25  # step eta_npg = NPG_ALPHA * beta on natural logits: theta += 0.25 * (beta*g - log p)


def require(cond: bool, msg: str) -> None:
    if not cond:
        raise RuntimeError(f"[GAME-03A NORMAL-FORM CHECK FAILED] {msg}")


# ============================================================================
# Orthonormal Simplex Tangent Basis Q_Delta = I_n \otimes U_m
# ============================================================================
def build_helmert_basis(m: int, device: torch.device) -> torch.Tensor:
    """Return U_m in R^{m x (m-1)} with orthonormal columns orthogonal to 1_m."""
    cols: List[List[float]] = []
    for k in range(1, m):
        col = [1.0] * k + [-float(k)] + [0.0] * (m - k - 1)
        norm = math.sqrt(float(k * (k + 1)))
        cols.append([c / norm for c in col])
    U = torch.tensor(cols, dtype=torch.float64, device=device).T  # (m, m-1)
    return U


def build_block_tangent_basis(n: int, m: int, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
    U_m = build_helmert_basis(m, device=device)
    Q_delta = torch.block_diag(*([U_m.contiguous()] * n))  # (n*m, n*(m-1))
    return U_m, Q_delta


# ============================================================================
# Game Family Tensor Sampling & Exact Multilinear Payoff / Cross-Jacobian
# ============================================================================
def sample_payoff_tensors(
    family: str,
    batch_size: int,
    n: int,
    m: int,
    seed: int,
    device: torch.device,
) -> torch.Tensor:
    """Sample payoff tensor A of shape (B, n, m, ..., m) [n action axes of size m] in float64."""
    gen = torch.Generator(device="cpu")
    gen.manual_seed(seed)
    shape_single = (batch_size,) + (m,) * n
    shape_all = (batch_size, n) + (m,) * n

    if family == "independent_random":
        A = torch.randn(shape_all, generator=gen, dtype=torch.float64).to(device)
        return A
    if family == "common_payoff":
        phi = torch.randn(shape_single, generator=gen, dtype=torch.float64).to(device)
        return phi.unsqueeze(1).expand(shape_all).clone()
    if family == "potential":
        require(n == 2, "potential family in GAME-03A is specified for 2-player games")
        phi = torch.randn((batch_size, m, m), generator=gen, dtype=torch.float64).to(device)
        d0 = torch.randn((batch_size, 1, m), generator=gen, dtype=torch.float64).to(device)
        d1 = torch.randn((batch_size, m, 1), generator=gen, dtype=torch.float64).to(device)
        A0 = phi + d0
        A1 = phi + d1
        return torch.stack([A0, A1], dim=1)
    if family == "zero_sum":
        require(n == 2, "zero_sum family in GAME-03A is specified for 2-player games")
        A0 = torch.randn((batch_size, m, m), generator=gen, dtype=torch.float64).to(device)
        return torch.stack([A0, -A0], dim=1)
    raise RuntimeError(f"Unknown game family: {family}")


def eval_expected_payoff_and_jacobian(
    A: torch.Tensor, p: torch.Tensor
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute expected action payoffs g(p) in R^{B x n x m} and D_p g(p) in R^{B x n x m x n x m}.

    Supports n in {2, 3, 4} via exact multilinear einsum contractions with zero batch loops.
    """
    B, n, m = p.shape
    Dg = torch.zeros((B, n, m, n, m), dtype=torch.float64, device=p.device)

    if n == 2:
        p0, p1 = p[:, 0], p[:, 1]
        g0 = torch.einsum("bij,bj->bi", A[:, 0], p1)
        g1 = torch.einsum("bij,bi->bj", A[:, 1], p0)
        Dg[:, 0, :, 1, :] = A[:, 0]
        Dg[:, 1, :, 0, :] = A[:, 1].transpose(1, 2)
        return torch.stack([g0, g1], dim=1), Dg

    if n == 3:
        p0, p1, p2 = p[:, 0], p[:, 1], p[:, 2]
        g0 = torch.einsum("bijk,bj,bk->bi", A[:, 0], p1, p2)
        g1 = torch.einsum("bijk,bi,bk->bj", A[:, 1], p0, p2)
        g2 = torch.einsum("bijk,bi,bj->bk", A[:, 2], p0, p1)

        Dg[:, 0, :, 1, :] = torch.einsum("bijk,bk->bij", A[:, 0], p2)
        Dg[:, 0, :, 2, :] = torch.einsum("bijk,bj->bik", A[:, 0], p1)

        Dg[:, 1, :, 0, :] = torch.einsum("bijk,bk->bji", A[:, 1], p2)
        Dg[:, 1, :, 2, :] = torch.einsum("bijk,bi->bjk", A[:, 1], p0)

        Dg[:, 2, :, 0, :] = torch.einsum("bijk,bj->bki", A[:, 2], p1)
        Dg[:, 2, :, 1, :] = torch.einsum("bijk,bi->bkj", A[:, 2], p0)
        return torch.stack([g0, g1, g2], dim=1), Dg

    if n == 4:
        p0, p1, p2, p3 = p[:, 0], p[:, 1], p[:, 2], p[:, 3]
        g0 = torch.einsum("bijkl,bj,bk,bl->bi", A[:, 0], p1, p2, p3)
        g1 = torch.einsum("bijkl,bi,bk,bl->bj", A[:, 1], p0, p2, p3)
        g2 = torch.einsum("bijkl,bi,bj,bl->bk", A[:, 2], p0, p1, p3)
        g3 = torch.einsum("bijkl,bi,bj,bk->bl", A[:, 3], p0, p1, p2)

        Dg[:, 0, :, 1, :] = torch.einsum("bijkl,bk,bl->bij", A[:, 0], p2, p3)
        Dg[:, 0, :, 2, :] = torch.einsum("bijkl,bj,bl->bik", A[:, 0], p1, p3)
        Dg[:, 0, :, 3, :] = torch.einsum("bijkl,bj,bk->bil", A[:, 0], p1, p2)

        Dg[:, 1, :, 0, :] = torch.einsum("bijkl,bk,bl->bji", A[:, 1], p2, p3)
        Dg[:, 1, :, 2, :] = torch.einsum("bijkl,bi,bl->bjk", A[:, 1], p0, p3)
        Dg[:, 1, :, 3, :] = torch.einsum("bijkl,bi,bk->bjl", A[:, 1], p0, p2)

        Dg[:, 2, :, 0, :] = torch.einsum("bijkl,bj,bl->bki", A[:, 2], p1, p3)
        Dg[:, 2, :, 1, :] = torch.einsum("bijkl,bi,bl->bkj", A[:, 2], p0, p3)
        Dg[:, 2, :, 3, :] = torch.einsum("bijkl,bi,bj->bkl", A[:, 2], p0, p1)

        Dg[:, 3, :, 0, :] = torch.einsum("bijkl,bj,bk->bli", A[:, 3], p1, p2)
        Dg[:, 3, :, 1, :] = torch.einsum("bijkl,bi,bk->blj", A[:, 3], p0, p2)
        Dg[:, 3, :, 2, :] = torch.einsum("bijkl,bi,bj->blk", A[:, 3], p0, p1)
        return torch.stack([g0, g1, g2, g3], dim=1), Dg

    raise RuntimeError(f"Unsupported player count n={n}")


# ============================================================================
# Three Nonlinear Simplex Dynamics & Exact Tangent-Space Jacobians / Whitening
# ============================================================================
def step_nonlinear_dynamics(
    A: torch.Tensor, p: torch.Tensor, beta: float, dyn_name: str
) -> torch.Tensor:
    g, _ = eval_expected_payoff_and_jacobian(A, p)
    if dyn_name == "logit_br":
        q = torch.softmax(beta * g, dim=-1)
        return (1.0 - LBR_ETA) * p + LBR_ETA * q

    log_p = torch.log(torch.clamp(p, min=1e-300))
    v = beta * g - log_p  # dimensionless payoff-minus-entropy residual (constant*1_m at QRE p*)

    if dyn_name == "softmax_pg":
        # Sigma(p) v = p * (v - <p, v>)
        pv = torch.sum(p * v, dim=-1, keepdim=True)
        delta_theta = SPG_ALPHA * p * (v - pv)
        return torch.softmax(log_p + delta_theta, dim=-1)

    if dyn_name == "natural_pg":
        delta_theta = NPG_ALPHA * v
        return torch.softmax(log_p + delta_theta, dim=-1)

    raise RuntimeError(f"Unknown dynamics: {dyn_name}")


def build_tangent_operators_batched(
    p: torch.Tensor,
    Dg: torch.Tensor,
    U_m: torch.Tensor,
    Q_delta: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build block-diagonal tangent Fisher sensitivity S_tan, S_tan^{1/2}, and B_tan in float64.

    Shapes:
      p       : (B, n, m)
      Dg      : (B, n, m, n, m)
      S_tan   : (B, d_tan, d_tan) symmetric PSD block-diagonal
      S_half  : (B, d_tan, d_tan) exact symmetric square root of S_tan (all entries in [-1, 1], inverse-free!)
      B_tan   : (B, d_tan, d_tan) = Q_delta^T Dg Q_delta
    """
    B, n, m = p.shape
    k_sub = m - 1
    d_tan = n * k_sub

    # Sigma_i(p_i) = diag(p_i) - p_i p_i^T -> U_m^T Sigma_i U_m in R^{B x n x (m-1) x (m-1)}
    Sigma = torch.diag_embed(p) - p.unsqueeze(-1) * p.unsqueeze(-2)  # (B, n, m, m)
    S_blocks = torch.einsum("ap,ijac,cq->ijpq", U_m, Sigma, U_m)     # (B, n, k_sub, k_sub)
    S_blocks = 0.5 * (S_blocks + S_blocks.transpose(-1, -2))

    if k_sub == 1:
        S_half_blocks = torch.sqrt(torch.clamp(S_blocks, min=0.0))
    else:
        evals, evecs = torch.linalg.eigh(S_blocks)
        evals_sqrt = torch.sqrt(torch.clamp(evals, min=0.0))
        S_half_blocks = torch.einsum("bnij,bnj,bnkj->bnik", evecs, evals_sqrt, evecs)

    S_tan = torch.zeros((B, d_tan, d_tan), dtype=torch.float64, device=p.device)
    S_half = torch.zeros((B, d_tan, d_tan), dtype=torch.float64, device=p.device)
    for i in range(n):
        sl = slice(i * k_sub, (i + 1) * k_sub)
        S_tan[:, sl, sl] = S_blocks[:, i]
        S_half[:, sl, sl] = S_half_blocks[:, i]

    Dg_flat = Dg.reshape(B, n * m, n * m)
    B_tan = torch.einsum("ab,nbc,cd->nad", Q_delta.T, Dg_flat, Q_delta)
    return S_tan, S_half, B_tan


def tangent_jacobian_and_whitened_H(
    S_tan: torch.Tensor,
    S_half: torch.Tensor,
    B_tan: torch.Tensor,
    beta: float,
    dyn_name: str,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Return (J_tan, H_whitened) in R^{B x d_tan x d_tan} using exact inverse-free similarity formulas."""
    B, d_tan, _ = S_tan.shape
    I_d = torch.eye(d_tan, dtype=torch.float64, device=S_tan.device).unsqueeze(0).expand(B, d_tan, d_tan)

    if dyn_name == "logit_br":
        J = (1.0 - LBR_ETA) * I_d + (LBR_ETA * beta) * torch.bmm(S_tan, B_tan)
        H = (1.0 - LBR_ETA) * I_d + (LBR_ETA * beta) * torch.bmm(torch.bmm(S_half, B_tan), S_half)
        return J, H

    if dyn_name == "natural_pg":
        J = (1.0 - NPG_ALPHA) * I_d + (NPG_ALPHA * beta) * torch.bmm(S_tan, B_tan)
        H = (1.0 - NPG_ALPHA) * I_d + (NPG_ALPHA * beta) * torch.bmm(torch.bmm(S_half, B_tan), S_half)
        return J, H

    if dyn_name == "softmax_pg":
        S2 = torch.bmm(S_tan, S_tan)
        J = I_d - SPG_ALPHA * S_tan + (SPG_ALPHA * beta) * torch.bmm(S2, B_tan)
        # S_eff = S_tan^2 => S_eff^{1/2} = S_tan, so S_eff^{-1/2} J S_eff^{1/2} = I - alpha*S_tan + alpha*beta*S_tan*B_tan*S_tan
        H = I_d - SPG_ALPHA * S_tan + (SPG_ALPHA * beta) * torch.bmm(torch.bmm(S_tan, B_tan), S_tan)
        return J, H

    raise RuntimeError(f"Unknown dynamics: {dyn_name}")


# ============================================================================
# Batched Tangent-Logit QRE Solver (Mann Pre-Relaxation + Damped Newton Polish)
# ============================================================================
def solve_qre_batched(
    A: torch.Tensor,
    beta: float,
    U_m: torch.Tensor,
    Q_delta: torch.Tensor,
    seed_offset: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Find common QRE fixed point p* = softmax(beta * g(p*)) in tangent-logit coordinates xi."""
    B, n = A.shape[0], A.shape[1]
    m = A.shape[2]
    k_sub = m - 1
    d_tan = n * k_sub
    device = A.device

    gen = torch.Generator(device="cpu")
    gen.manual_seed(70000 + seed_offset)
    xi = (0.05 * torch.randn((B, d_tan), generator=gen, dtype=torch.float64)).to(device)
    I_d = torch.eye(d_tan, dtype=torch.float64, device=device).unsqueeze(0)

    def xi_to_p(xi_cur: torch.Tensor) -> torch.Tensor:
        xi_blk = xi_cur.reshape(B, n, k_sub)
        z = torch.einsum("ak,bnk->bna", U_m, xi_blk)
        z = torch.clamp(z, -220.0, 220.0)
        return torch.softmax(z, dim=-1)

    # Stage 1: Damped Mann fixed-point relaxation in tangent logit space
    alpha_mann = 0.35 if beta <= 10.0 else 0.22
    for _ in range(180):
        p_cur = xi_to_p(xi)
        g_cur, _ = eval_expected_payoff_and_jacobian(A, p_cur)
        target_xi = beta * torch.matmul(g_cur.reshape(B, n * m), Q_delta)
        xi = (1.0 - alpha_mann) * xi + alpha_mann * target_xi

    # Stage 2: Batched damped Newton polish on tangent residual r(xi) = xi - beta * Q_delta^T g(p(xi))
    for _ in range(28):
        p_cur = xi_to_p(xi)
        g_cur, Dg_cur = eval_expected_payoff_and_jacobian(A, p_cur)
        res = xi - beta * torch.matmul(g_cur.reshape(B, n * m), Q_delta)
        res_norm = torch.linalg.norm(res, dim=1)
        if float(torch.max(res_norm).item()) < 1e-11:
            break

        S_tan, _, B_tan = build_tangent_operators_batched(p_cur, Dg_cur, U_m, Q_delta)
        J_res = I_d - beta * torch.bmm(B_tan, S_tan) + 1e-11 * I_d
        step = torch.linalg.solve(J_res, res.unsqueeze(-1)).squeeze(-1)
        step_norm = torch.linalg.norm(step, dim=1, keepdim=True)
        step = torch.where(step_norm > 8.0, step * (8.0 / torch.clamp(step_norm, min=1e-12)), step)

        # Backtracking armijo check across step scales {1.0, 0.5, 0.25}
        best_xi = xi
        best_rn = res_norm
        for damp in (1.0, 0.5, 0.25):
            cand_xi = xi - damp * step
            cand_p = xi_to_p(cand_xi)
            cand_g, _ = eval_expected_payoff_and_jacobian(A, cand_p)
            cand_res = cand_xi - beta * torch.matmul(cand_g.reshape(B, n * m), Q_delta)
            cand_rn = torch.linalg.norm(cand_res, dim=1)
            improve = cand_rn < best_rn
            best_xi = torch.where(improve.unsqueeze(1), cand_xi, best_xi)
            best_rn = torch.where(improve, cand_rn, best_rn)
        xi = best_xi

    p_star = xi_to_p(xi)
    g_star, _ = eval_expected_payoff_and_jacobian(A, p_star)
    fp_err = torch.amax(torch.abs(p_star - torch.softmax(beta * g_star, dim=-1)), dim=(1, 2))
    return p_star, fp_err


def verify_normal_form_engine_self_audit(device: torch.device) -> Dict[str, float]:
    """Startup self-audit verifying (1) multilinear D_p g vs FD, (2) all 3 tangent Jacobians vs
    nonlinear simplex map FD at a QRE fixed point, and (3) exact inverse-free H vs S_eff^{-1/2} J S_eff^{1/2}.
    """
    max_dg_err = 0.0
    max_jac_fd_err = 0.0
    max_whiten_err = 0.0
    eps_fd = 1e-6

    for n in (2, 3, 4):
        for m in (2, 3):
            U_m, Q_delta = build_block_tangent_basis(n=n, m=m, device=device)
            A = sample_payoff_tensors("independent_random", batch_size=16, n=n, m=m, seed=500 + 10 * n + m, device=device)
            p_star, fp_err = solve_qre_batched(A, beta=3.0, U_m=U_m, Q_delta=Q_delta, seed_offset=n * 10 + m)
            best_idx = int(torch.argmin(fp_err).item())
            A = A[best_idx:best_idx+1]
            p_star = p_star[best_idx:best_idx+1]
            require(float(fp_err[best_idx].item()) < 1e-9, f"Self-audit QRE failed to converge for (n={n}, m={m}), min_err={float(fp_err[best_idx].item()):.3e}")

            _, Dg = eval_expected_payoff_and_jacobian(A[:1], p_star[:1])
            d_tan = n * (m - 1)

            # Check Dg on tangent perturbations
            for col in range(d_tan):
                dq = Q_delta[:, col].reshape(1, n, m)
                gp, _ = eval_expected_payoff_and_jacobian(A[:1], p_star[:1] + eps_fd * dq)
                gm, _ = eval_expected_payoff_and_jacobian(A[:1], p_star[:1] - eps_fd * dq)
                fd_col = ((gp - gm) / (2.0 * eps_fd)).reshape(-1)
                an_col = (Dg[0].reshape(n * m, n * m) @ Q_delta[:, col])
                max_dg_err = max(max_dg_err, float(torch.linalg.norm(fd_col - an_col).item()))

            S_tan, S_half, B_tan = build_tangent_operators_batched(p_star[:1], Dg, U_m, Q_delta)
            for dyn in ("logit_br", "softmax_pg", "natural_pg"):
                J_an, H_an = tangent_jacobian_and_whitened_H(S_tan, S_half, B_tan, beta=3.0, dyn_name=dyn)
                J_fd_cols: List[torch.Tensor] = []
                for col in range(d_tan):
                    dq = Q_delta[:, col].reshape(1, n, m)
                    fp_plus = step_nonlinear_dynamics(A[:1], p_star[:1] + eps_fd * dq, beta=3.0, dyn_name=dyn)
                    fp_minus = step_nonlinear_dynamics(A[:1], p_star[:1] - eps_fd * dq, beta=3.0, dyn_name=dyn)
                    df_tan = Q_delta.T @ ((fp_plus - fp_minus).reshape(-1) / (2.0 * eps_fd))
                    J_fd_cols.append(df_tan)
                J_fd = torch.stack(J_fd_cols, dim=1)
                max_jac_fd_err = max(max_jac_fd_err, float(torch.linalg.norm(J_an[0] - J_fd).item()))

                # Check inverse-free H against explicit matrix inverse similarity at interior beta=3
                S_eff_half = S_tan[0] if dyn == "softmax_pg" else S_half[0]
                H_num = torch.linalg.solve(S_eff_half, J_an[0] @ S_eff_half)
                max_whiten_err = max(max_whiten_err, float(torch.linalg.norm(H_an[0] - H_num).item()))

    require(max_dg_err < 1e-7, f"Multilinear D_p g FD check failed: {max_dg_err}")
    require(max_jac_fd_err < 1e-5, f"Tangent Jacobian FD check failed: {max_jac_fd_err}")
    require(max_whiten_err < 1e-11, f"Inverse-free whitened H check failed: {max_whiten_err}")
    return {
        "max_dg_fd_err": max_dg_err,
        "max_tangent_jacobian_fd_err": max_jac_fd_err,
        "max_inverse_free_whiten_err": max_whiten_err,
    }


# ============================================================================
# Batched Spectral Radius & Transient Gain Horizon k = 1..80
# ============================================================================
def batched_rho_and_transient_gain(J: torch.Tensor, horizon: int = 80) -> Tuple[np.ndarray, np.ndarray]:
    """Compute spectral radius rho(J) and transient amplification G_H^+(J) = max_{1<=k<=H} ||J^k||_2."""
    if J.shape[0] == 0:
        return np.zeros((0,), dtype=np.float64), np.zeros((0,), dtype=np.float64)

    with torch.no_grad():
        eigvals = torch.linalg.eigvals(J)
        rho = torch.amax(torch.abs(eigvals), dim=1)

        g_plus = torch.zeros((J.shape[0],), dtype=torch.float64, device=J.device)
        Jk = J.clone()
        for k in range(1, horizon + 1):
            s_max = torch.linalg.matrix_norm(Jk, ord=2)
            g_plus = torch.maximum(g_plus, s_max)
            if k < horizon:
                Jk = torch.bmm(Jk, J)

    return rho.detach().cpu().numpy(), g_plus.detach().cpu().numpy()


def compute_risk_ratio_stats(anom_mask: np.ndarray, sat_mask: np.ndarray) -> Dict[str, Any]:
    n_sat = int(np.sum(sat_mask))
    n_unsat = int(np.sum(~sat_mask))
    a_sat = int(np.sum(anom_mask & sat_mask))
    a_unsat = int(np.sum(anom_mask & (~sat_mask)))

    p_sat = (a_sat / n_sat) if n_sat > 0 else 0.0
    p_unsat = (a_unsat / n_unsat) if n_unsat > 0 else 0.0
    raw_rr: Any = round(p_sat / p_unsat, 4) if (p_unsat > 0.0 and n_sat > 0) else (
        "INF_ZERO_UNSAT_ANOM" if a_sat > 0 and n_unsat > 0 else "NA_UNIFORM_COHORT"
    )
    ha_p_sat = (a_sat + 0.5) / (n_sat + 1.0)
    ha_p_unsat = (a_unsat + 0.5) / (n_unsat + 1.0)
    ha_rr = round(ha_p_sat / ha_p_unsat, 4)

    return {
        "n_saturated": n_sat,
        "anom_saturated": a_sat,
        "p_anom_given_sat": round(p_sat, 6),
        "n_nonsaturated": n_unsat,
        "anom_nonsaturated": a_unsat,
        "p_anom_given_nonsat": round(p_unsat, 6),
        "risk_ratio_raw": raw_rr,
        "risk_ratio_haldane_anscombe": ha_rr,
    }


def run_sensitivity_uniformization_top20(
    top_candidates: List[Dict[str, Any]],
    lambdas: Sequence[float] = (0.0, 0.1, 0.25, 0.5, 0.75, 1.0),
) -> Dict[str, Any]:
    """Run counterfactual sensitivity uniformization S(lambda) = (1 - lambda) S_tan + lambda * mean(diag(S_tan)) I
    on Top-20 anomalous normal-form equilibria.
    """
    if not top_candidates:
        return {"num_games": 0, "lambda_curve": [], "per_game_top20": []}

    top20 = sorted(top_candidates, key=lambda x: x["G_H_plus_J"], reverse=True)[:20]
    d_list: List[Dict[str, Any]] = []
    curve_by_lam: Dict[float, List[Tuple[float, float]]] = {lam: [] for lam in lambdas}

    for rank_idx, item in enumerate(top20, start=1):
        S_np = np.asarray(item["S_tan"], dtype=np.float64)
        B_np = np.asarray(item["B_tan"], dtype=np.float64)
        beta = float(item["beta"])
        dyn = str(item["dynamics"])
        d_tan = S_np.shape[0]
        I_d = np.eye(d_tan, dtype=np.float64)
        s_bar = float(np.trace(S_np)) / float(d_tan)

        traj: List[Dict[str, float]] = []
        for lam in lambdas:
            S_lam = (1.0 - lam) * S_np + lam * s_bar * I_d
            if dyn == "logit_br":
                J_lam = (1.0 - LBR_ETA) * I_d + (LBR_ETA * beta) * (S_lam @ B_np)
            elif dyn == "natural_pg":
                J_lam = (1.0 - NPG_ALPHA) * I_d + (NPG_ALPHA * beta) * (S_lam @ B_np)
            else:
                J_lam = I_d - SPG_ALPHA * S_lam + (SPG_ALPHA * beta) * ((S_lam @ S_lam) @ B_np)

            rho_val = float(np.max(np.abs(np.linalg.eigvals(J_lam))))
            gp = 0.0
            Jk = J_lam.copy()
            for k in range(1, 81):
                sv = float(np.linalg.svd(Jk, compute_uv=False)[0])
                if sv > gp:
                    gp = sv
                if k < 80:
                    Jk = Jk @ J_lam
            curve_by_lam[lam].append((rho_val, gp))
            traj.append({"lambda": lam, "rho_J": round(rho_val, 6), "G_H_plus": round(gp, 4)})

        d_list.append(
            {
                "rank": rank_idx,
                "family": item["family"],
                "dynamics": dyn,
                "n": item["n"],
                "m": item["m"],
                "beta": beta,
                "game_index": item["game_index"],
                "rho_J_at_0": round(item["rho_J"], 6),
                "G_H_plus_J_at_0": round(item["G_H_plus_J"], 4),
                "G_H_whitened_H": round(item["G_H_whitened_H"], 4),
                "anomaly_class": item["anomaly_class"],
                "rho_J_at_1": traj[-1]["rho_J"],
                "destabilized_at_lambda_1": bool(traj[-1]["rho_J"] > 1.0),
                "p_star": item["p_star"],
                "uniformization_trajectory": traj,
            }
        )

    lam_summary: List[Dict[str, Any]] = []
    for lam in lambdas:
        rhos = np.array([x[0] for x in curve_by_lam[lam]], dtype=np.float64)
        gps = np.array([x[1] for x in curve_by_lam[lam]], dtype=np.float64)
        lam_summary.append(
            {
                "lambda": lam,
                "mean_rho_J": round(float(np.mean(rhos)), 6),
                "median_rho_J": round(float(np.median(rhos)), 6),
                "fraction_linearly_unstable_rho_gt_1": round(float(np.mean(rhos > 1.0)), 4),
                "mean_G_H_plus": round(float(np.mean(gps)), 4),
                "median_G_H_plus": round(float(np.median(gps)), 4),
            }
        )

    return {
        "num_games": len(d_list),
        "fraction_destabilized_at_lambda_1": lam_summary[-1]["fraction_linearly_unstable_rho_gt_1"],
        "lambda_curve": lam_summary,
        "per_game_top20": d_list,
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

    audit_checks = verify_normal_form_engine_self_audit(device=device)
    print(
        f"[GAME-03A NORMAL-FORM] device={device} | self-audit FD err={audit_checks['max_tangent_jacobian_fd_err']:.2e} "
        f"| games_per_cond={num_games}"
    )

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

    dynamics_list = ("logit_br", "softmax_pg", "natural_pg")
    condition_records: List[Dict[str, Any]] = []

    # Pooled accumulators per (family, dynamics)
    pooled_store: Dict[Tuple[str, str], Dict[str, List[np.ndarray]]] = {
        (f, d_name): {"anom": [], "semi_sat": [], "any_sat": [], "gh_H_anom": []}
        for f in ("independent_random", "common_payoff", "potential", "zero_sum")
        for d_name in dynamics_list
    }
    top_anom_by_dyn_indep: Dict[str, List[Dict[str, Any]]] = {d_name: [] for d_name in dynamics_list}

    for cond_idx, (fam, n, m, beta) in enumerate(conditions):
        U_m, Q_delta = build_block_tangent_basis(n=n, m=m, device=device)
        cond_seed = seed + 1009 * cond_idx + 97 * n + 31 * m
        A = sample_payoff_tensors(
            family=fam, batch_size=num_games, n=n, m=m, seed=cond_seed, device=device
        )
        p_star, fp_err = solve_qre_batched(
            A=A, beta=beta, U_m=U_m, Q_delta=Q_delta, seed_offset=cond_idx
        )
        conv_mask_t = fp_err < 1e-6
        conv_idx = torch.nonzero(conv_mask_t, as_tuple=False).squeeze(-1)
        n_conv = int(conv_idx.numel())

        p_conv = p_star[conv_idx]
        _, Dg_conv = eval_expected_payoff_and_jacobian(A[conv_idx], p_conv)
        S_tan, S_half, B_tan = build_tangent_operators_batched(p_conv, Dg_conv, U_m, Q_delta)

        p_conv_np = p_conv.detach().cpu().numpy()  # (n_conv, n, m)
        min_mode_p = np.min(p_conv_np, axis=(1, 2))
        max_player_slack = np.max(1.0 - np.max(p_conv_np, axis=2), axis=1)
        any_sat_np = min_mode_p < 1e-3
        semi_sat_np = any_sat_np & (max_player_slack >= 1e-3)

        dyn_results: Dict[str, Any] = {}
        for dyn in dynamics_list:
            J_tan, H_whiten = tangent_jacobian_and_whitened_H(
                S_tan=S_tan, S_half=S_half, B_tan=B_tan, beta=beta, dyn_name=dyn
            )
            rho_J, gp_J = batched_rho_and_transient_gain(J_tan, horizon=80)

            stable_mask = rho_J < 0.98
            n_stable = int(np.sum(stable_mask))
            anom_in_stable = gp_J[stable_mask] > 5.0
            n_anom = int(np.sum(anom_in_stable))
            semi_in_stable = semi_sat_np[stable_mask]
            any_in_stable = any_sat_np[stable_mask]

            # Evaluate whitened H only on anomalous linearly-stable games for maximum GPU throughput
            anom_full_mask = stable_mask & (gp_J > 5.0)
            anom_indices = np.nonzero(anom_full_mask)[0]
            if anom_indices.size > 0:
                idx_t = torch.tensor(anom_indices, dtype=torch.long, device=device)
                _, gp_H_anom = batched_rho_and_transient_gain(H_whiten[idx_t], horizon=80)
                gh_H_anom = np.maximum(1.0, gp_H_anom)
                metric_frac_105 = float(np.mean(gh_H_anom <= 1.05))
                coupling_frac_105 = float(np.mean(gh_H_anom > 1.05))
                metric_frac_101 = float(np.mean(gh_H_anom <= 1.01))
            else:
                gh_H_anom = np.zeros((0,), dtype=np.float64)
                metric_frac_105 = 0.0
                coupling_frac_105 = 0.0
                metric_frac_101 = 0.0

            pooled_key = (fam, dyn)
            pooled_store[pooled_key]["anom"].append(anom_in_stable)
            pooled_store[pooled_key]["semi_sat"].append(semi_in_stable)
            pooled_store[pooled_key]["any_sat"].append(any_in_stable)
            if gh_H_anom.size > 0:
                pooled_store[pooled_key]["gh_H_anom"].append(gh_H_anom)

            # Collect top anomalous candidates for sensitivity uniformization counterfactual
            if fam == "independent_random" and anom_indices.size > 0:
                local_top_order = np.argsort(gp_J[anom_indices])[::-1][:10]
                for loc_pos in local_top_order:
                    g_pos = int(anom_indices[loc_pos])
                    gh_val = float(gh_H_anom[loc_pos])
                    top_anom_by_dyn_indep[dyn].append(
                        {
                            "family": fam,
                            "dynamics": dyn,
                            "n": n,
                            "m": m,
                            "beta": beta,
                            "game_index": int(conv_idx[g_pos].item()),
                            "rho_J": float(rho_J[g_pos]),
                            "G_H_plus_J": float(gp_J[g_pos]),
                            "G_H_whitened_H": gh_val,
                            "anomaly_class": "Metric" if gh_val <= 1.05 else "Coupling",
                            "p_star": [[round(float(x), 8) for x in row] for row in p_conv_np[g_pos].tolist()],
                            "S_tan": S_tan[g_pos].detach().cpu().numpy().tolist(),
                            "B_tan": B_tan[g_pos].detach().cpu().numpy().tolist(),
                        }
                    )
                top_anom_by_dyn_indep[dyn] = sorted(
                    top_anom_by_dyn_indep[dyn], key=lambda x: x["G_H_plus_J"], reverse=True
                )[:25]

            gp_stable = gp_J[stable_mask]
            dyn_results[dyn] = {
                "n_linearly_stable": n_stable,
                "n_anomalous_G_gt_5": n_anom,
                "anomaly_rate_among_stable": round(n_anom / max(n_stable, 1), 6),
                "max_G_H_plus_among_stable": round(float(np.max(gp_stable)), 4) if n_stable > 0 else 0.0,
                "p95_G_H_plus_among_stable": round(float(np.percentile(gp_stable, 95)), 4) if n_stable > 0 else 0.0,
                "semi_saturated_risk_ratio": compute_risk_ratio_stats(anom_in_stable, semi_in_stable),
                "any_saturated_risk_ratio": compute_risk_ratio_stats(anom_in_stable, any_in_stable),
                "whitened_H_decomposition": {
                    "metric_type_fraction_tol_1p05": round(metric_frac_105, 4),
                    "coupling_type_fraction_tol_1p05": round(coupling_frac_105, 4),
                    "metric_type_fraction_strict_1p01": round(metric_frac_101, 4),
                    "max_G_H_whitened_among_anomalies": (
                        round(float(np.max(gh_H_anom)), 4) if gh_H_anom.size > 0 else 0.0
                    ),
                },
            }

        condition_records.append(
            {
                "family": fam,
                "n": n,
                "m": m,
                "tangent_dim": n * (m - 1),
                "beta": beta,
                "num_games_sampled": num_games,
                "num_qre_converged": n_conv,
                "dynamics": dyn_results,
            }
        )

    # Pooled summary by (family, dynamics)
    pooled_summary: Dict[str, Any] = {}
    for (fam, dyn), acc in pooled_store.items():
        anom_all = np.concatenate(acc["anom"]) if acc["anom"] else np.zeros((0,), dtype=bool)
        semi_all = np.concatenate(acc["semi_sat"]) if acc["semi_sat"] else np.zeros((0,), dtype=bool)
        any_all = np.concatenate(acc["any_sat"]) if acc["any_sat"] else np.zeros((0,), dtype=bool)
        gh_all = np.concatenate(acc["gh_H_anom"]) if acc["gh_H_anom"] else np.zeros((0,), dtype=np.float64)

        n_st_tot = int(anom_all.size)
        n_an_tot = int(np.sum(anom_all))
        key_str = f"{fam}__{dyn}"
        pooled_summary[key_str] = {
            "family": fam,
            "dynamics": dyn,
            "total_linearly_stable": n_st_tot,
            "total_anomalous_G_gt_5": n_an_tot,
            "pooled_anomaly_rate": round(n_an_tot / max(n_st_tot, 1), 6),
            "pooled_semi_saturated_risk_ratio": compute_risk_ratio_stats(anom_all, semi_all),
            "pooled_any_saturated_risk_ratio": compute_risk_ratio_stats(anom_all, any_all),
            "pooled_metric_type_fraction_tol_1p05": (
                round(float(np.mean(gh_all <= 1.05)), 4) if gh_all.size > 0 else None
            ),
            "pooled_coupling_type_fraction_tol_1p05": (
                round(float(np.mean(gh_all > 1.05)), 4) if gh_all.size > 0 else None
            ),
            "pooled_max_G_H_whitened": round(float(np.max(gh_all)), 4) if gh_all.size > 0 else 0.0,
        }
        ps = pooled_summary[key_str]
        print(
            f"  [POOLED {key_str:34s}] stable={n_st_tot:5d}, anom={n_an_tot:4d} ({100*ps['pooled_anomaly_rate']:5.2f}%) "
            f"| RR_semi(HA)={ps['pooled_semi_saturated_risk_ratio']['risk_ratio_haldane_anscombe']} "
            f"| Metric/Coupling={ps['pooled_metric_type_fraction_tol_1p05']}/{ps['pooled_coupling_type_fraction_tol_1p05']}"
        )

    counterfactual_top20_by_dynamics = {
        dyn: run_sensitivity_uniformization_top20(top_anom_by_dyn_indep[dyn])
        for dyn in dynamics_list
    }
    for dyn, cf in counterfactual_top20_by_dynamics.items():
        print(
            f"  [TOP-20 COUNTERFACTUAL {dyn:10s}] num={cf['num_games']} | "
            f"destabilized_at_lambda_1={cf.get('fraction_destabilized_at_lambda_1')}"
        )

    payload = {
        "experiment_id": "GAME03A_NORMAL_FORM_UNIVERSALITY_SWEEP",
        "device": str(device),
        "t4_cusolver_cpu_fallback_installed": True,
        "self_audit_checks": audit_checks,
        "config": {
            "num_games_per_condition": num_games,
            "num_conditions": len(conditions),
            "total_games_evaluated": num_games * len(conditions),
            "dynamics_parameters": {
                "logit_br_eta": LBR_ETA,
                "softmax_pg_alpha": SPG_ALPHA,
                "natural_pg_alpha": NPG_ALPHA,
            },
            "seed": seed,
        },
        "total_elapsed_sec": round(time.time() - t0, 3),
        "pooled_family_dynamics_summary": pooled_summary,
        "top20_sensitivity_uniformization_counterfactual": counterfactual_top20_by_dynamics,
        "condition_grid_results": condition_records,
    }

    dest = out_path / "game03a_normal_form.json"
    dest.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[GAME-03A] Completed in {payload['total_elapsed_sec']}s -> saved {dest}")
    return payload


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Project JANUS Sprint 03 - GAME-03A Normal-Form Universality")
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
