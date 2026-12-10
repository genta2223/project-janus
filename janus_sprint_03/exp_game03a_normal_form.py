#!/usr/bin/env python3
"""Project JANUS Sprint 03 Wave 1 - Part B (`exp_game03a_normal_form.py`): Normal-Form Universality (`GAME-03A`).

Redesigned Technical-Inspection Edition:
  - Preserves Patch 1 (`torch.block_diag`), Patch 2 (collision-free `S_blocks` einsum), and
    Patch 4 (collision-free `xi_to_p` einsum), plus cancellation-free Fisher covariance
    Sigma_{a,a}(p) = sum_{b != a} p_a p_b.
  - Removes Patch 3 (`argmin(fp_err)` cherry-picking) and Patch 5 (post-hoc FD step/tolerance relaxation),
    and removes silent `torch.clamp(z, -220, 220)` in `xi_to_p` (recording exact extreme-logit /
    underflow counts and emitting explicit warnings if ever triggered).
  - Implements a 4-Layer Deterministic Engine Self-Audit + Separated Layer-5 QRE Solver Audit
    (`verify_normal_form_engine_self_audit`):
      Layer 1: Manufactured QRE Test (solver-independent, 100% mandatory PASS across all
               n in {2,3,4} x m in {2,3} and 5 regimes from uniform interior to p_min ~ 1e-10).
      Layer 2: Independent Cartesian-profile enumeration payoff reference + `torch.autograd.functional.jacobian`
               (sharing zero code with `B_tan` / `S_tan`) across all 3 dynamics:
               `logit_br`, `entropy_regularized_natural_pg`, `entropy_regularized_softmax_pg`.
      Layer 3: Logit-Coordinate Jacobian & Intertwining Identity Checks:
               Q_delta^T Q_delta = I, pre-clamp min_eig(S_blocks) check, S_half^2 = S_tan,
               inverse-free J S^{1/2} = S^{1/2} H (LBR/NPG) and J S = S H (SPG), and
               probability-logit intertwining J_p S_tan = S_tan J_xi.
      Layer 4: Batch Permutation Equivariance & Non-coincident Dimension Test:
               batch_size in {1, 2, 5, 7} verifying F_batch(X)_b == F_single(X_b) and
               F_batch(P X) == P F_batch(X) across every `einsum` pathway.
      Layer 5: Separated QRE Solver Audit on the original `batch_size=2` random games per (n, m),
               reporting probability & tangent-logit residuals for ALL generated games without
               hiding solver failures.
  - Production sweep records full denominator accounting:
    `N_generated`, `N_solver_success`, `N_solver_failure`, `N_stable`, `N_semiboundary`, `N_anomalous`.

Includes Colab T4 cuSOLVER CPU fallback patch on `torch.linalg.solve` at module load.
Strict compliance: zero `assert` statements; `parse_known_args()` support.
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import pathlib
import sys
import time
import warnings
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

DEFAULT_OUT_DIR = "/content/drive/MyDrive/project_janus/sprint_03/results"
LBR_ETA = 0.5
SPG_ALPHA = 0.5   # step eta_spg = SPG_ALPHA * beta on softmax logits: theta += 0.5 * Sigma(p) * (beta*g - log p)
NPG_ALPHA = 0.25  # step eta_npg = NPG_ALPHA * beta on natural logits: theta += 0.25 * (beta*g - log p)

CANONICAL_DYNAMICS = (
    "logit_br",
    "entropy_regularized_softmax_pg",
    "entropy_regularized_natural_pg",
)
DYNAMICS_ALIASES = {
    "logit_br": "logit_br",
    "softmax_pg": "entropy_regularized_softmax_pg",
    "entropy_regularized_softmax_pg": "entropy_regularized_softmax_pg",
    "natural_pg": "entropy_regularized_natural_pg",
    "entropy_regularized_natural_pg": "entropy_regularized_natural_pg",
}


def canonical_dyn_name(dyn_name: str) -> str:
    if dyn_name not in DYNAMICS_ALIASES:
        raise RuntimeError(f"Unknown dynamics name: {dyn_name}")
    return DYNAMICS_ALIASES[dyn_name]


def require(cond: bool, msg: str) -> None:
    if not cond:
        raise RuntimeError(f"[GAME-03A NORMAL-FORM CHECK FAILED] {msg}")


# ============================================================================
# Orthonormal Simplex Tangent Basis Q_Delta = block_diag(U_m, ..., U_m)  [Patch 1]
# ============================================================================
def build_helmert_basis(m: int, device: torch.device) -> torch.Tensor:
    """Return U_m in R^{m x (m-1)} with orthonormal columns orthogonal to 1_m."""
    cols: List[List[float]] = []
    for k in range(1, m):
        col = [1.0] * k + [-float(k)] + [0.0] * (m - k - 1)
        norm = math.sqrt(float(k * (k + 1)))
        cols.append([c / norm for c in col])
    return torch.tensor(cols, dtype=torch.float64, device=device).T.contiguous()


def build_block_tangent_basis(n: int, m: int, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
    U_m = build_helmert_basis(m, device=device)
    Q_delta = torch.block_diag(*([U_m] * n)).contiguous()  # (n*m, n*(m-1))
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
        return torch.randn(shape_all, generator=gen, dtype=torch.float64).to(device)
    if family == "common_payoff":
        phi = torch.randn(shape_single, generator=gen, dtype=torch.float64).to(device)
        return phi.unsqueeze(1).expand(shape_all).clone()
    if family == "potential":
        require(n == 2, "potential family in GAME-03A is specified for 2-player games")
        phi = torch.randn((batch_size, m, m), generator=gen, dtype=torch.float64).to(device)
        d0 = torch.randn((batch_size, 1, m), generator=gen, dtype=torch.float64).to(device)
        d1 = torch.randn((batch_size, m, 1), generator=gen, dtype=torch.float64).to(device)
        return torch.stack([phi + d0, phi + d1], dim=1)
    if family == "zero_sum":
        require(n == 2, "zero_sum family in GAME-03A is specified for 2-player games")
        A0 = torch.randn((batch_size, m, m), generator=gen, dtype=torch.float64).to(device)
        return torch.stack([A0, -A0], dim=1)
    raise RuntimeError(f"Unknown game family: {family}")


def eval_expected_payoff_and_jacobian(
    A: torch.Tensor, p: torch.Tensor
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute expected action payoffs g(p) in R^{B x n x m} and D_p g(p) in R^{B x n x m x n x m}.

    Uses dedicated batch symbol `z` in every einsum so batch size never collides with action indices.
    """
    B, n, m = p.shape
    Dg = torch.zeros((B, n, m, n, m), dtype=torch.float64, device=p.device)

    if n == 2:
        p0, p1 = p[:, 0], p[:, 1]
        g0 = torch.einsum("zij,zj->zi", A[:, 0], p1)
        g1 = torch.einsum("zij,zi->zj", A[:, 1], p0)
        Dg[:, 0, :, 1, :] = A[:, 0]
        Dg[:, 1, :, 0, :] = A[:, 1].transpose(1, 2)
        return torch.stack([g0, g1], dim=1), Dg

    if n == 3:
        p0, p1, p2 = p[:, 0], p[:, 1], p[:, 2]
        g0 = torch.einsum("zijk,zj,zk->zi", A[:, 0], p1, p2)
        g1 = torch.einsum("zijk,zi,zk->zj", A[:, 1], p0, p2)
        g2 = torch.einsum("zijk,zi,zj->zk", A[:, 2], p0, p1)

        Dg[:, 0, :, 1, :] = torch.einsum("zijk,zk->zij", A[:, 0], p2)
        Dg[:, 0, :, 2, :] = torch.einsum("zijk,zj->zik", A[:, 0], p1)

        Dg[:, 1, :, 0, :] = torch.einsum("zijk,zk->zji", A[:, 1], p2)
        Dg[:, 1, :, 2, :] = torch.einsum("zijk,zi->zjk", A[:, 1], p0)

        Dg[:, 2, :, 0, :] = torch.einsum("zijk,zj->zki", A[:, 2], p1)
        Dg[:, 2, :, 1, :] = torch.einsum("zijk,zi->zkj", A[:, 2], p0)
        return torch.stack([g0, g1, g2], dim=1), Dg

    if n == 4:
        p0, p1, p2, p3 = p[:, 0], p[:, 1], p[:, 2], p[:, 3]
        g0 = torch.einsum("zijkl,zj,zk,zl->zi", A[:, 0], p1, p2, p3)
        g1 = torch.einsum("zijkl,zi,zk,zl->zj", A[:, 1], p0, p2, p3)
        g2 = torch.einsum("zijkl,zi,zj,zl->zk", A[:, 2], p0, p1, p3)
        g3 = torch.einsum("zijkl,zi,zj,zk->zl", A[:, 3], p0, p1, p2)

        Dg[:, 0, :, 1, :] = torch.einsum("zijkl,zk,zl->zij", A[:, 0], p2, p3)
        Dg[:, 0, :, 2, :] = torch.einsum("zijkl,zj,zl->zik", A[:, 0], p1, p3)
        Dg[:, 0, :, 3, :] = torch.einsum("zijkl,zj,zk->zil", A[:, 0], p1, p2)

        Dg[:, 1, :, 0, :] = torch.einsum("zijkl,zk,zl->zji", A[:, 1], p2, p3)
        Dg[:, 1, :, 2, :] = torch.einsum("zijkl,zi,zl->zjk", A[:, 1], p0, p3)
        Dg[:, 1, :, 3, :] = torch.einsum("zijkl,zi,zk->zjl", A[:, 1], p0, p2)

        Dg[:, 2, :, 0, :] = torch.einsum("zijkl,zj,zl->zki", A[:, 2], p1, p3)
        Dg[:, 2, :, 1, :] = torch.einsum("zijkl,zi,zl->zkj", A[:, 2], p0, p3)
        Dg[:, 2, :, 3, :] = torch.einsum("zijkl,zi,zj->zkl", A[:, 2], p0, p1)

        Dg[:, 3, :, 0, :] = torch.einsum("zijkl,zj,zk->zli", A[:, 3], p1, p2)
        Dg[:, 3, :, 1, :] = torch.einsum("zijkl,zi,zk->zlj", A[:, 3], p0, p2)
        Dg[:, 3, :, 2, :] = torch.einsum("zijkl,zi,zj->zlk", A[:, 3], p0, p1)
        return torch.stack([g0, g1, g2, g3], dim=1), Dg

    raise RuntimeError(f"Unsupported player count n={n}")


def cancellation_free_fisher_sigma(p: torch.Tensor) -> torch.Tensor:
    """Compute Fisher covariance Sigma_i(p_i) = diag(p_i) - p_i p_i^T without near-1 subtraction.

    Uses the exact simplex identity Sigma_{a,a} = sum_{b != a} p_a p_b and Sigma_{a,b} = -p_a p_b (a != b),
    preserving 16-digit relative precision and positive semidefiniteness even at p_min = 1e-100.
    """
    m = p.shape[-1]
    eye_m = torch.eye(m, dtype=p.dtype, device=p.device)
    off_mask = 1.0 - eye_m
    pair_prod = (p.unsqueeze(-1) * p.unsqueeze(-2)) * off_mask
    diag_vals = torch.sum(pair_prod, dim=-1)
    return torch.diag_embed(diag_vals) - pair_prod


def xi_to_p_unclamped(xi: torch.Tensor, U_m: torch.Tensor, n: int) -> Tuple[torch.Tensor, torch.Tensor]:
    """Map tangent-logit coordinates xi in R^{B x n(m-1)} to (p, z) WITHOUT clamping logits [Patch 4]."""
    B = xi.shape[0]
    k_sub = U_m.shape[1]
    xi_blk = xi.reshape(B, n, k_sub)
    z = torch.einsum("ak,znk->zna", U_m, xi_blk)
    p = torch.softmax(z, dim=-1)
    return p, z


# ============================================================================
# Three Nonlinear Simplex Dynamics & Exact Tangent-Space Jacobians / Whitening
# ============================================================================
def step_nonlinear_dynamics(
    A: torch.Tensor, p: torch.Tensor, beta: float, dyn_name: str
) -> torch.Tensor:
    cdyn = canonical_dyn_name(dyn_name)
    g, _ = eval_expected_payoff_and_jacobian(A, p)
    if cdyn == "logit_br":
        q = torch.softmax(beta * g, dim=-1)
        return (1.0 - LBR_ETA) * p + LBR_ETA * q

    require(bool(torch.all(p > 0.0).item()), f"Non-positive probability passed to {cdyn}")
    log_p = torch.log(p)
    v = beta * g - log_p

    if cdyn == "entropy_regularized_softmax_pg":
        Sigma_v = torch.matmul(cancellation_free_fisher_sigma(p), v.unsqueeze(-1)).squeeze(-1)
        delta_theta = SPG_ALPHA * Sigma_v
        return torch.softmax(log_p + delta_theta, dim=-1)

    if cdyn == "entropy_regularized_natural_pg":
        delta_theta = NPG_ALPHA * v
        return torch.softmax(log_p + delta_theta, dim=-1)

    raise RuntimeError(f"Unhandled canonical dynamics: {cdyn}")


def step_nonlinear_tangent_logit_dynamics(
    A: torch.Tensor,
    xi: torch.Tensor,
    beta: float,
    U_m: torch.Tensor,
    Q_delta: torch.Tensor,
    dyn_name: str,
) -> torch.Tensor:
    """Exact conjugate update map Xi(xi) in tangent-logit coordinates xi = Q_delta^T log p."""
    cdyn = canonical_dyn_name(dyn_name)
    B = xi.shape[0]
    n = A.shape[1]
    m = A.shape[2]
    p, _ = xi_to_p_unclamped(xi, U_m=U_m, n=n)
    g, Dg = eval_expected_payoff_and_jacobian(A, p)
    g_tan = torch.matmul(g.reshape(B, n * m), Q_delta)  # (B, d_tan)

    if cdyn == "logit_br":
        q = torch.softmax(beta * g, dim=-1)
        p_next = (1.0 - LBR_ETA) * p + LBR_ETA * q
        require(bool(torch.all(p_next > 0.0).item()), "Underflow in logit_br tangent-logit map")
        return torch.matmul(torch.log(p_next).reshape(B, n * m), Q_delta)

    if cdyn == "entropy_regularized_natural_pg":
        return (1.0 - NPG_ALPHA) * xi + (NPG_ALPHA * beta) * g_tan

    if cdyn == "entropy_regularized_softmax_pg":
        S_tan, _, _ = build_tangent_operators_batched(p, Dg, U_m, Q_delta)
        residual_tan = beta * g_tan - xi
        delta_xi = SPG_ALPHA * torch.bmm(S_tan, residual_tan.unsqueeze(-1)).squeeze(-1)
        return xi + delta_xi

    raise RuntimeError(f"Unhandled canonical dynamics: {cdyn}")


def build_tangent_operators_batched(
    p: torch.Tensor,
    Dg: torch.Tensor,
    U_m: torch.Tensor,
    Q_delta: torch.Tensor,
    eig_neg_tol: float = 1e-13,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build block-diagonal tangent Fisher sensitivity S_tan, S_tan^{1/2}, and B_tan in float64 [Patch 2].

    Checks pre-clamp minimum eigenvalue of S_blocks and raises if below `-eig_neg_tol * scale`.
    """
    B, n, m = p.shape
    k_sub = m - 1
    d_tan = n * k_sub

    Sigma = cancellation_free_fisher_sigma(p)  # (B, n, m, m)
    S_blocks = torch.einsum("ap,zjac,cq->zjpq", U_m, Sigma, U_m)  # (B, n, k_sub, k_sub)
    S_blocks = 0.5 * (S_blocks + S_blocks.transpose(-1, -2))

    if k_sub == 1:
        min_s = float(torch.min(S_blocks).item()) if S_blocks.numel() > 0 else 0.0
        require(min_s >= -eig_neg_tol, f"Negative scalar S_block eigenvalue before clamp: {min_s:.3e}")
        S_half_blocks = torch.sqrt(torch.clamp(S_blocks, min=0.0))
    else:
        evals, evecs = torch.linalg.eigh(S_blocks)
        if evals.numel() > 0:
            max_abs = max(float(torch.max(torch.abs(evals)).item()), 1.0)
            min_ev = float(torch.min(evals).item())
            require(
                min_ev >= -eig_neg_tol * max_abs,
                f"S_blocks negative eigenvalue exceeded roundoff before clamp: min_eig={min_ev:.3e}",
            )
        evals_sqrt = torch.sqrt(torch.clamp(evals, min=0.0))
        S_half_blocks = torch.einsum("znpq,znq,znrq->znpr", evecs, evals_sqrt, evecs)
        S_half_blocks = 0.5 * (S_half_blocks + S_half_blocks.transpose(-1, -2))

    S_tan = torch.zeros((B, d_tan, d_tan), dtype=torch.float64, device=p.device)
    S_half = torch.zeros((B, d_tan, d_tan), dtype=torch.float64, device=p.device)
    for i in range(n):
        sl = slice(i * k_sub, (i + 1) * k_sub)
        S_tan[:, sl, sl] = S_blocks[:, i]
        S_half[:, sl, sl] = S_half_blocks[:, i]

    Dg_flat = Dg.reshape(B, n * m, n * m)
    B_tan = torch.einsum("pb,zbc,cq->zpq", Q_delta.T, Dg_flat, Q_delta)
    return S_tan, S_half, B_tan


def tangent_jacobian_and_whitened_H(
    S_tan: torch.Tensor,
    S_half: torch.Tensor,
    B_tan: torch.Tensor,
    beta: float,
    dyn_name: str,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Return (J_tan, H_whitened) in R^{B x d_tan x d_tan} using exact inverse-free similarity formulas."""
    cdyn = canonical_dyn_name(dyn_name)
    B, d_tan, _ = S_tan.shape
    I_d = torch.eye(d_tan, dtype=torch.float64, device=S_tan.device).unsqueeze(0).expand(B, d_tan, d_tan)

    if cdyn == "logit_br":
        J = (1.0 - LBR_ETA) * I_d + (LBR_ETA * beta) * torch.bmm(S_tan, B_tan)
        H = (1.0 - LBR_ETA) * I_d + (LBR_ETA * beta) * torch.bmm(torch.bmm(S_half, B_tan), S_half)
        return J, H

    if cdyn == "entropy_regularized_natural_pg":
        J = (1.0 - NPG_ALPHA) * I_d + (NPG_ALPHA * beta) * torch.bmm(S_tan, B_tan)
        H = (1.0 - NPG_ALPHA) * I_d + (NPG_ALPHA * beta) * torch.bmm(torch.bmm(S_half, B_tan), S_half)
        return J, H

    if cdyn == "entropy_regularized_softmax_pg":
        S2 = torch.bmm(S_tan, S_tan)
        J = I_d - SPG_ALPHA * S_tan + (SPG_ALPHA * beta) * torch.bmm(S2, B_tan)
        H = I_d - SPG_ALPHA * S_tan + (SPG_ALPHA * beta) * torch.bmm(torch.bmm(S_tan, B_tan), S_tan)
        return J, H

    raise RuntimeError(f"Unhandled canonical dynamics: {cdyn}")


# ============================================================================
# Batched Tangent-Logit QRE Solver (No Logit Clamp; Full Residual & Diagnostic Return)
# ============================================================================
def solve_qre_batched(
    A: torch.Tensor,
    beta: float,
    U_m: torch.Tensor,
    Q_delta: torch.Tensor,
    seed_offset: int,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, Dict[str, Any]]:
    """Find common QRE fixed point p* = softmax(beta * g(p*)) in unclamped tangent-logit space xi.

    Returns:
      p_star         : (B, n, m) probabilities
      xi_star        : (B, d_tan) tangent logits
      fp_err         : (B,) Linf probability fixed-point residual ||p - softmax(beta*g(p))||_inf
      logit_res_norm : (B,) L2 tangent-logit residual ||xi - beta * Q_delta^T g(p(xi))||_2
      solver_diag    : diagnostic counts (extreme logit span > 220, exact zero underflow count)
    """
    B, n = A.shape[0], A.shape[1]
    m = A.shape[2]
    k_sub = m - 1
    d_tan = n * k_sub
    device = A.device

    gen = torch.Generator(device="cpu")
    gen.manual_seed(70000 + seed_offset)
    xi = (0.05 * torch.randn((B, d_tan), generator=gen, dtype=torch.float64)).to(device)
    I_d = torch.eye(d_tan, dtype=torch.float64, device=device).unsqueeze(0)

    # Stage 1: Unclamped damped Mann fixed-point relaxation in tangent logit space
    alpha_mann = 0.35 if beta <= 10.0 else 0.22
    for _ in range(180):
        p_cur, _ = xi_to_p_unclamped(xi, U_m=U_m, n=n)
        g_cur, _ = eval_expected_payoff_and_jacobian(A, p_cur)
        target_xi = beta * torch.matmul(g_cur.reshape(B, n * m), Q_delta)
        xi = (1.0 - alpha_mann) * xi + alpha_mann * target_xi

    # Stage 2: Batched damped Newton polish on tangent residual r(xi) = xi - beta * Q_delta^T g(p(xi))
    for _ in range(32):
        p_cur, _ = xi_to_p_unclamped(xi, U_m=U_m, n=n)
        g_cur, Dg_cur = eval_expected_payoff_and_jacobian(A, p_cur)
        res = xi - beta * torch.matmul(g_cur.reshape(B, n * m), Q_delta)
        res_norm = torch.linalg.norm(res, dim=1)
        if float(torch.max(res_norm).item()) < 1e-12:
            break

        S_tan, _, B_tan = build_tangent_operators_batched(p_cur, Dg_cur, U_m, Q_delta)
        J_res = I_d - beta * torch.bmm(B_tan, S_tan) + 1e-12 * I_d
        step = torch.linalg.solve(J_res, res.unsqueeze(-1)).squeeze(-1)
        step_norm = torch.linalg.norm(step, dim=1, keepdim=True)
        step = torch.where(step_norm > 8.0, step * (8.0 / torch.clamp(step_norm, min=1e-12)), step)

        best_xi = xi
        best_rn = res_norm
        for damp in (1.0, 0.5, 0.25, 0.125):
            cand_xi = xi - damp * step
            cand_p, _ = xi_to_p_unclamped(cand_xi, U_m=U_m, n=n)
            cand_g, _ = eval_expected_payoff_and_jacobian(A, cand_p)
            cand_res = cand_xi - beta * torch.matmul(cand_g.reshape(B, n * m), Q_delta)
            cand_rn = torch.linalg.norm(cand_res, dim=1)
            improve = cand_rn < best_rn
            best_xi = torch.where(improve.unsqueeze(1), cand_xi, best_xi)
            best_rn = torch.where(improve, cand_rn, best_rn)
        xi = best_xi

    p_star, z_star = xi_to_p_unclamped(xi, U_m=U_m, n=n)
    g_star, _ = eval_expected_payoff_and_jacobian(A, p_star)
    fp_err = torch.amax(torch.abs(p_star - torch.softmax(beta * g_star, dim=-1)), dim=(1, 2))
    logit_res = xi - beta * torch.matmul(g_star.reshape(B, n * m), Q_delta)
    logit_res_norm = torch.linalg.norm(logit_res, dim=1)

    max_abs_z_per_game = torch.amax(torch.abs(z_star), dim=(1, 2))
    extreme_z_count = int(torch.sum(max_abs_z_per_game > 220.0).item())
    underflow_zero_count = int(torch.sum(torch.amin(p_star, dim=(1, 2)) == 0.0).item())
    if extreme_z_count > 0 or underflow_zero_count > 0:
        warnings.warn(
            f"[GAME-03A QRE SOLVER WARNING] unclamped |z|>220 in {extreme_z_count}/{B} games "
            f"(zero-prob underflow in {underflow_zero_count}/{B} games)"
        )

    solver_diag = {
        "logit_clamp_enabled": False,
        "extreme_abs_z_gt_220_count": extreme_z_count,
        "underflow_zero_prob_count": underflow_zero_count,
        "max_abs_z_observed": float(torch.max(max_abs_z_per_game).item()) if B > 0 else 0.0,
    }
    return p_star, xi, fp_err, logit_res_norm, solver_diag


# ============================================================================
# Independent Reference Enumeration + 4-Layer Engine Self-Audit + Layer-5 Solver Audit
# ============================================================================
def independent_cartesian_expected_payoff_single(A_single: torch.Tensor, p_single: torch.Tensor) -> torch.Tensor:
    """Completely independent brute-force profile enumeration g_i(p) for a single n-player game.

    Shares zero code with `eval_expected_payoff_and_jacobian`, `B_tan`, or `S_tan`.
    Args:
      A_single : (n, m, ..., m) tensor
      p_single : (n, m) tensor
    Returns:
      g_ref    : (n, m) expected payoff tensor
    """
    n, m = p_single.shape
    rows_i: List[torch.Tensor] = []
    all_profiles = list(itertools.product(range(m), repeat=n))
    for i in range(n):
        vals_a: List[torch.Tensor] = []
        for a in range(m):
            acc = torch.zeros((), dtype=p_single.dtype, device=p_single.device)
            for prof in all_profiles:
                if prof[i] != a:
                    continue
                prob_others = torch.ones((), dtype=p_single.dtype, device=p_single.device)
                for j in range(n):
                    if j != i:
                        prob_others = prob_others * p_single[j, prof[j]]
                acc = acc + A_single[(i,) + prof] * prob_others
            vals_a.append(acc)
        rows_i.append(torch.stack(vals_a, dim=0))
    return torch.stack(rows_i, dim=0)


def independent_reference_step_single(
    A_single: torch.Tensor, p_single: torch.Tensor, beta: float, dyn_name: str
) -> torch.Tensor:
    """Independent single-game nonlinear update F_dyn(p) calling `independent_cartesian_expected_payoff_single`."""
    cdyn = canonical_dyn_name(dyn_name)
    g = independent_cartesian_expected_payoff_single(A_single, p_single)
    if cdyn == "logit_br":
        return (1.0 - LBR_ETA) * p_single + LBR_ETA * torch.softmax(beta * g, dim=-1)

    log_p = torch.log(p_single)
    v = beta * g - log_p
    if cdyn == "entropy_regularized_natural_pg":
        return torch.softmax(log_p + NPG_ALPHA * v, dim=-1)

    if cdyn == "entropy_regularized_softmax_pg":
        # Direct textbook definition (diag(p) - p p^T) v without calling cancellation_free_fisher_sigma
        pv = torch.sum(p_single * v, dim=-1, keepdim=True)
        delta_theta = SPG_ALPHA * p_single * (v - pv)
        return torch.softmax(log_p + delta_theta, dim=-1)

    raise RuntimeError(f"Unhandled canonical dynamics: {cdyn}")


def build_manufactured_qre_profiles(n: int, m: int, device: torch.device) -> Dict[str, torch.Tensor]:
    """Construct 5 deterministic strictly-positive test profiles p* in (Delta_m^o)^n:
      1. uniform_interior         : p_{ia}^* = 1 / m
      2. nonuniform_interior      : asymmetric interior probabilities (p_min >= 0.12)
      3. mild_semiboundary_1e-3   : player 0 saturated (p_min = 1e-3), last player interior
      4. strong_semiboundary_1e-6 : player 0 saturated (p_min = 1e-6), player n-1 interior
      5. extreme_saturation_1e-10 : player 0 saturated (p_min = 1e-10), mixed saturation/interior
    """
    def make_player_dist(eps: float, m_act: int, skew: float = 0.6) -> List[float]:
        if m_act == 2:
            return [1.0 - eps, eps]
        rem = 1.0 - 2.0 * eps
        return [rem, (1.0 + 0.2 * skew) * eps, (1.0 - 0.2 * skew) * eps]

    uniform = torch.full((n, m), 1.0 / float(m), dtype=torch.float64, device=device)

    nonunif_rows: List[List[float]] = []
    for i in range(n):
        w = [float((a + 1) + 0.35 * ((i + a) % 3)) for a in range(m)]
        s = sum(w)
        nonunif_rows.append([x / s for x in w])
    nonuniform = torch.tensor(nonunif_rows, dtype=torch.float64, device=device)

    def make_semi(eps_primary: float, eps_mid: float) -> torch.Tensor:
        rows: List[List[float]] = []
        for i in range(n):
            if i == 0:
                rows.append(make_player_dist(eps_primary, m, skew=0.5))
            elif i == n - 1:
                rows.append(nonunif_rows[i])
            else:
                rows.append(make_player_dist(eps_mid, m, skew=-0.4))
        return torch.tensor(rows, dtype=torch.float64, device=device)

    return {
        "uniform_interior": uniform,
        "nonuniform_interior": nonuniform,
        "mild_semiboundary_1e-3": make_semi(1e-3, 2e-2),
        "strong_semiboundary_1e-6": make_semi(1e-6, 1e-4),
        "extreme_saturation_1e-10": make_semi(1e-10, 1e-6),
    }


def manufacture_normal_form_game_with_exact_qre(
    A_base: torch.Tensor, p_star: torch.Tensor, beta: float
) -> torch.Tensor:
    """Embed unilateral action shifts c_{ia} = beta^{-1} log p_{ia}^* - g_{ia}^A(p*) + k_i directly into
    A_base so the resulting standard normal-form tensor A_mfg has exact QRE fixed point p*.
    """
    B, n, m = p_star.shape
    g_base, _ = eval_expected_payoff_and_jacobian(A_base, p_star)
    # Include a non-zero player-constant shift k_i so beta*g_i(p*) - log p_i* != 0 is also exercised!
    k_shift = torch.tensor(
        [0.37 * (i + 1) * (-1.0 if i % 2 else 1.0) for i in range(n)],
        dtype=torch.float64,
        device=p_star.device,
    ).view(1, n, 1)
    c = (torch.log(p_star) / beta) - g_base + (k_shift / beta)  # (B, n, m)

    A_mfg = A_base.clone()
    for i in range(n):
        view_shape = (B,) + (1,) * i + (m,) + (1,) * (n - 1 - i)
        A_mfg[:, i] = A_mfg[:, i] + c[:, i, :].reshape(view_shape)
    return A_mfg


def verify_normal_form_engine_self_audit(device: torch.device) -> Dict[str, Any]:
    """Execute 4-Layer Engine Self-Audit (100% mandatory PASS) + Layer-5 Separated QRE Solver Audit."""
    # ------------------------------------------------------------------------
    # Layer 1, 2, 3: Manufactured QRE + Independent Enumeration/Autograd + Logit/Intertwining
    # ------------------------------------------------------------------------
    layer1_cases = 0
    max_mfg_qre_prob_res = 0.0
    max_mfg_qre_logit_res = 0.0

    max_payoff_enum_err = 0.0
    max_dg_autograd_err = 0.0
    max_jac_autograd_err_by_dyn: Dict[str, float] = {d: 0.0 for d in CANONICAL_DYNAMICS}
    max_jac_autograd_by_regime: Dict[str, float] = {}

    max_q_orthonorm_err = 0.0
    max_q_simplex_orth_err = 0.0
    min_preclamp_S_eig = float("inf")
    max_shalf_sq_err = 0.0
    max_whiten_intertwine_err = 0.0
    max_prob_logit_intertwine_err = 0.0

    beta_mfg = 10.0

    for n in (2, 3, 4):
        for m in (2, 3):
            d_tan = n * (m - 1)
            U_m, Q_delta = build_block_tangent_basis(n=n, m=m, device=device)

            # Layer 3a: Orthonormality & simplex-sum annihilation of Q_delta
            I_tan = torch.eye(d_tan, dtype=torch.float64, device=device)
            orth_err = float(torch.linalg.norm(Q_delta.T @ Q_delta - I_tan).item())
            ones_block = torch.block_diag(*([torch.ones((m, 1), dtype=torch.float64, device=device)] * n))
            sum_orth_err = float(torch.linalg.norm(Q_delta.T @ ones_block).item())
            max_q_orthonorm_err = max(max_q_orthonorm_err, orth_err)
            max_q_simplex_orth_err = max(max_q_simplex_orth_err, sum_orth_err)

            regimes = build_manufactured_qre_profiles(n=n, m=m, device=device)
            for reg_idx, (reg_name, p_single) in enumerate(regimes.items()):
                layer1_cases += 1
                p_b = p_single.unsqueeze(0)  # (1, n, m)
                A_raw = sample_payoff_tensors(
                    "independent_random",
                    batch_size=1,
                    n=n,
                    m=m,
                    seed=9100 + 100 * n + 10 * m + reg_idx,
                    device=device,
                )
                A_mfg = manufacture_normal_form_game_with_exact_qre(A_raw, p_b, beta=beta_mfg)

                # Layer 1 check: exact QRE fixed-point identity in both probability and tangent-logit spaces
                g_b, Dg_b = eval_expected_payoff_and_jacobian(A_mfg, p_b)
                prob_fp_res = float(torch.max(torch.abs(p_b - torch.softmax(beta_mfg * g_b, dim=-1))).item())
                xi_star = torch.matmul(torch.log(p_b).reshape(1, n * m), Q_delta)
                p_roundtrip, _ = xi_to_p_unclamped(xi_star, U_m=U_m, n=n)
                roundtrip_err = float(torch.max(torch.abs(p_roundtrip - p_b)).item())
                require(roundtrip_err < 1e-14, f"xi<->p roundtrip failed ({n},{m},{reg_name}): {roundtrip_err:.3e}")

                logit_fp_res = float(
                    torch.linalg.norm(xi_star - beta_mfg * torch.matmul(g_b.reshape(1, n * m), Q_delta)).item()
                )
                max_mfg_qre_prob_res = max(max_mfg_qre_prob_res, prob_fp_res)
                max_mfg_qre_logit_res = max(max_mfg_qre_logit_res, logit_fp_res)

                # Layer 2a: Independent Cartesian profile enumeration payoff & autograd D_p g
                g_ref = independent_cartesian_expected_payoff_single(A_mfg[0], p_single)
                payoff_err = float(torch.linalg.norm(g_b[0] - g_ref).item())
                max_payoff_enum_err = max(max_payoff_enum_err, payoff_err)

                def g_ref_flat_fn(p_flat: torch.Tensor) -> torch.Tensor:
                    return independent_cartesian_expected_payoff_single(
                        A_mfg[0], p_flat.reshape(n, m)
                    ).reshape(-1)

                Dg_ref_auto = torch.autograd.functional.jacobian(g_ref_flat_fn, p_single.reshape(-1))
                dg_err = float(torch.linalg.norm(Dg_b[0].reshape(n * m, n * m) - Dg_ref_auto).item())
                max_dg_autograd_err = max(max_dg_autograd_err, dg_err)

                # Layer 3b: Pre-clamp eigenvalue check of S_blocks & S_half^2 == S_tan
                Sigma_chk = cancellation_free_fisher_sigma(p_b)
                S_blk_chk = torch.einsum("ap,zjac,cq->zjpq", U_m, Sigma_chk, U_m)
                S_blk_chk = 0.5 * (S_blk_chk + S_blk_chk.transpose(-1, -2))
                ev_chk = torch.linalg.eigvalsh(S_blk_chk)
                min_preclamp_S_eig = min(min_preclamp_S_eig, float(torch.min(ev_chk).item()))

                S_tan, S_half, B_tan = build_tangent_operators_batched(p_b, Dg_b, U_m, Q_delta)
                shalf_err = float(torch.linalg.norm(torch.bmm(S_half, S_half) - S_tan).item())
                max_shalf_sq_err = max(max_shalf_sq_err, shalf_err)

                # Layer 2b & Layer 3c: All 3 dynamics vs independent autograd + intertwining identities
                zero_zeta = torch.zeros((d_tan,), dtype=torch.float64, device=device)
                for cdyn in CANONICAL_DYNAMICS:
                    J_an, H_an = tangent_jacobian_and_whitened_H(
                        S_tan=S_tan, S_half=S_half, B_tan=B_tan, beta=beta_mfg, dyn_name=cdyn
                    )

                    def phi_prob_ref(zeta: torch.Tensor, _dyn: str = cdyn) -> torch.Tensor:
                        p_pert = p_single + (Q_delta @ zeta).reshape(n, m)
                        f_next = independent_reference_step_single(A_mfg[0], p_pert, beta=beta_mfg, dyn_name=_dyn)
                        return Q_delta.T @ f_next.reshape(-1)

                    J_auto_ref = torch.autograd.functional.jacobian(phi_prob_ref, zero_zeta)
                    j_err = float(torch.linalg.norm(J_an[0] - J_auto_ref).item())
                    max_jac_autograd_err_by_dyn[cdyn] = max(max_jac_autograd_err_by_dyn[cdyn], j_err)
                    max_jac_autograd_by_regime[reg_name] = max(
                        max_jac_autograd_by_regime.get(reg_name, 0.0), j_err
                    )

                    # Inverse-free whitening intertwining: J S^{1/2} = S^{1/2} H (LBR/NPG), J S = S H (SPG)
                    W_sim = S_tan[0] if cdyn == "entropy_regularized_softmax_pg" else S_half[0]
                    w_inter_err = float(torch.linalg.norm(J_an[0] @ W_sim - W_sim @ H_an[0]).item())
                    max_whiten_intertwine_err = max(max_whiten_intertwine_err, w_inter_err)

                    # Probability-Logit intertwining: J_p S_tan = S_tan J_xi
                    def xi_map_single(xi_vec: torch.Tensor, _dyn: str = cdyn) -> torch.Tensor:
                        return step_nonlinear_tangent_logit_dynamics(
                            A_mfg,
                            xi_vec.unsqueeze(0),
                            beta=beta_mfg,
                            U_m=U_m,
                            Q_delta=Q_delta,
                            dyn_name=_dyn,
                        )[0]

                    J_xi = torch.autograd.functional.jacobian(xi_map_single, xi_star[0])
                    pl_inter_err = float(torch.linalg.norm(J_an[0] @ S_tan[0] - S_tan[0] @ J_xi).item())
                    max_prob_logit_intertwine_err = max(max_prob_logit_intertwine_err, pl_inter_err)

    require(max_mfg_qre_prob_res < 1e-14, f"Layer 1 manufactured QRE prob residual failed: {max_mfg_qre_prob_res:.3e}")
    require(max_mfg_qre_logit_res < 1e-13, f"Layer 1 manufactured QRE logit residual failed: {max_mfg_qre_logit_res:.3e}")
    require(max_payoff_enum_err < 1e-13, f"Layer 2 payoff enumeration check failed: {max_payoff_enum_err:.3e}")
    require(max_dg_autograd_err < 1e-13, f"Layer 2 D_p g autograd check failed: {max_dg_autograd_err:.3e}")
    for cdyn, j_err in max_jac_autograd_err_by_dyn.items():
        require(j_err < 1e-11, f"Layer 2 tangent Jacobian autograd check failed for {cdyn}: {j_err:.3e}")
    require(max_q_orthonorm_err < 1e-14, f"Layer 3 Q_delta orthonormality failed: {max_q_orthonorm_err:.3e}")
    require(max_q_simplex_orth_err < 1e-14, f"Layer 3 Q_delta simplex orthogonality failed: {max_q_simplex_orth_err:.3e}")
    require(min_preclamp_S_eig >= -1e-14, f"Layer 3 negative pre-clamp S_blocks eig: {min_preclamp_S_eig:.3e}")
    require(max_shalf_sq_err < 1e-13, f"Layer 3 S_half^2 == S_tan failed: {max_shalf_sq_err:.3e}")
    require(max_whiten_intertwine_err < 1e-13, f"Layer 3 whitening intertwining failed: {max_whiten_intertwine_err:.3e}")
    require(max_prob_logit_intertwine_err < 1e-12, f"Layer 3 prob-logit intertwining failed: {max_prob_logit_intertwine_err:.3e}")

    # ------------------------------------------------------------------------
    # Layer 4: Batch Permutation Equivariance & Non-coincident Dimension Test
    # ------------------------------------------------------------------------
    batch_sizes_tested = [1, 2, 5, 7]
    max_batch_vs_single_err = 0.0
    max_batch_perm_equiv_err = 0.0

    for B_test in batch_sizes_tested:
        for n in (2, 3, 4):
            for m in (2, 3):
                d_tan = n * (m - 1)
                U_m, Q_delta = build_block_tangent_basis(n=n, m=m, device=device)
                A_b = sample_payoff_tensors(
                    "independent_random",
                    batch_size=B_test,
                    n=n,
                    m=m,
                    seed=12000 + 100 * B_test + 10 * n + m,
                    device=device,
                )
                gen_xi = torch.Generator(device="cpu")
                gen_xi.manual_seed(13000 + 100 * B_test + 10 * n + m)
                xi_b = torch.randn((B_test, d_tan), generator=gen_xi, dtype=torch.float64).to(device) * 1.7

                p_b, z_b = xi_to_p_unclamped(xi_b, U_m=U_m, n=n)
                g_b, Dg_b = eval_expected_payoff_and_jacobian(A_b, p_b)
                S_b, Sh_b, Bt_b = build_tangent_operators_batched(p_b, Dg_b, U_m, Q_delta)
                J_b_map = {
                    cdyn: tangent_jacobian_and_whitened_H(S_b, Sh_b, Bt_b, beta=7.5, dyn_name=cdyn)
                    for cdyn in CANONICAL_DYNAMICS
                }
                F_b_map = {
                    cdyn: step_nonlinear_dynamics(A_b, p_b, beta=7.5, dyn_name=cdyn)
                    for cdyn in CANONICAL_DYNAMICS
                }

                # 4a: Single-item slice consistency F_batch(X)_idx == F_single(X_idx)
                for idx in range(B_test):
                    p_1, z_1 = xi_to_p_unclamped(xi_b[idx : idx + 1], U_m=U_m, n=n)
                    g_1, Dg_1 = eval_expected_payoff_and_jacobian(A_b[idx : idx + 1], p_1)
                    S_1, Sh_1, Bt_1 = build_tangent_operators_batched(p_1, Dg_1, U_m, Q_delta)
                    errs = [
                        float(torch.linalg.norm(p_b[idx] - p_1[0]).item()),
                        float(torch.linalg.norm(z_b[idx] - z_1[0]).item()),
                        float(torch.linalg.norm(g_b[idx] - g_1[0]).item()),
                        float(torch.linalg.norm(Dg_b[idx] - Dg_1[0]).item()),
                        float(torch.linalg.norm(S_b[idx] - S_1[0]).item()),
                        float(torch.linalg.norm(Sh_b[idx] - Sh_1[0]).item()),
                        float(torch.linalg.norm(Bt_b[idx] - Bt_1[0]).item()),
                    ]
                    for cdyn in CANONICAL_DYNAMICS:
                        J_1, H_1 = tangent_jacobian_and_whitened_H(S_1, Sh_1, Bt_1, beta=7.5, dyn_name=cdyn)
                        F_1 = step_nonlinear_dynamics(A_b[idx : idx + 1], p_1, beta=7.5, dyn_name=cdyn)
                        errs.append(float(torch.linalg.norm(J_b_map[cdyn][0][idx] - J_1[0]).item()))
                        errs.append(float(torch.linalg.norm(J_b_map[cdyn][1][idx] - H_1[0]).item()))
                        errs.append(float(torch.linalg.norm(F_b_map[cdyn][idx] - F_1[0]).item()))
                    max_batch_vs_single_err = max(max_batch_vs_single_err, max(errs))

                # 4b: Batch permutation equivariance F_batch(P X) == P F_batch(X)
                if B_test >= 2:
                    perm_idx = torch.tensor(
                        [(i * 3 + 1) % B_test for i in range(B_test)]
                        if B_test in (2, 5, 7)
                        else list(reversed(range(B_test))),
                        dtype=torch.long,
                        device=device,
                    )
                    require(len(set(perm_idx.tolist())) == B_test, "Invalid test permutation")
                    p_p, z_p = xi_to_p_unclamped(xi_b[perm_idx], U_m=U_m, n=n)
                    g_p, Dg_p = eval_expected_payoff_and_jacobian(A_b[perm_idx], p_p)
                    S_p, Sh_p, Bt_p = build_tangent_operators_batched(p_p, Dg_p, U_m, Q_delta)
                    perrs = [
                        float(torch.linalg.norm(p_p - p_b[perm_idx]).item()),
                        float(torch.linalg.norm(z_p - z_b[perm_idx]).item()),
                        float(torch.linalg.norm(g_p - g_b[perm_idx]).item()),
                        float(torch.linalg.norm(Dg_p - Dg_b[perm_idx]).item()),
                        float(torch.linalg.norm(S_p - S_b[perm_idx]).item()),
                        float(torch.linalg.norm(Sh_p - Sh_b[perm_idx]).item()),
                        float(torch.linalg.norm(Bt_p - Bt_b[perm_idx]).item()),
                    ]
                    for cdyn in CANONICAL_DYNAMICS:
                        J_p, H_p = tangent_jacobian_and_whitened_H(S_p, Sh_p, Bt_p, beta=7.5, dyn_name=cdyn)
                        F_p = step_nonlinear_dynamics(A_b[perm_idx], p_p, beta=7.5, dyn_name=cdyn)
                        perrs.append(float(torch.linalg.norm(J_p - J_b_map[cdyn][0][perm_idx]).item()))
                        perrs.append(float(torch.linalg.norm(H_p - J_b_map[cdyn][1][perm_idx]).item()))
                        perrs.append(float(torch.linalg.norm(F_p - F_b_map[cdyn][perm_idx]).item()))
                    max_batch_perm_equiv_err = max(max_batch_perm_equiv_err, max(perrs))

    require(max_batch_vs_single_err < 1e-14, f"Layer 4 batch-vs-single mismatch: {max_batch_vs_single_err:.3e}")
    require(max_batch_perm_equiv_err < 1e-14, f"Layer 4 batch permutation equivariance failed: {max_batch_perm_equiv_err:.3e}")

    # ------------------------------------------------------------------------
    # Layer 5: Separated QRE Solver Audit on Original `batch_size=2` Games (No Cherry-Picking)
    # ------------------------------------------------------------------------
    solver_audit_records: List[Dict[str, Any]] = []
    n_gen_audit = 0
    n_succ_audit = 0
    n_fail_audit = 0

    for n in (2, 3, 4):
        for m in (2, 3):
            U_m, Q_delta = build_block_tangent_basis(n=n, m=m, device=device)
            A_orig = sample_payoff_tensors(
                "independent_random", batch_size=2, n=n, m=m, seed=500 + 10 * n + m, device=device
            )
            p_st, xi_st, fp_err, logit_res_norm, s_diag = solve_qre_batched(
                A_orig, beta=3.0, U_m=U_m, Q_delta=Q_delta, seed_offset=n * 10 + m
            )
            for b_idx in range(2):
                n_gen_audit += 1
                prob_res = float(fp_err[b_idx].item())
                lgt_res = float(logit_res_norm[b_idx].item())
                ok = (prob_res < 1e-6) and (lgt_res < 1e-5)
                if ok:
                    n_succ_audit += 1
                else:
                    n_fail_audit += 1
                solver_audit_records.append(
                    {
                        "n": n,
                        "m": m,
                        "beta": 3.0,
                        "seed": 500 + 10 * n + m,
                        "batch_index": b_idx,
                        "prob_fp_residual_linf": prob_res,
                        "tangent_logit_residual_l2": lgt_res,
                        "p_min": float(torch.min(p_st[b_idx]).item()),
                        "p_max": float(torch.max(p_st[b_idx]).item()),
                        "solver_success_tol_1e-6": ok,
                        "extreme_abs_z_gt_220_in_batch": s_diag["extreme_abs_z_gt_220_count"],
                    }
                )

    return {
        "layer1_manufactured_qre": {
            "num_cases_verified": layer1_cases,
            "regimes_tested": [
                "uniform_interior",
                "nonuniform_interior",
                "mild_semiboundary_1e-3",
                "strong_semiboundary_1e-6",
                "extreme_saturation_1e-10",
            ],
            "max_prob_fp_residual_linf": max_mfg_qre_prob_res,
            "max_tangent_logit_residual_l2": max_mfg_qre_logit_res,
            "all_passed": True,
        },
        "layer2_independent_enumeration_and_autograd": {
            "max_payoff_vs_cartesian_enumeration_l2_err": max_payoff_enum_err,
            "max_Dg_vs_autograd_fro_err": max_dg_autograd_err,
            "max_tangent_jacobian_vs_autograd_by_dynamics": max_jac_autograd_err_by_dyn,
            "max_tangent_jacobian_vs_autograd_by_regime": max_jac_autograd_by_regime,
            "all_passed": True,
        },
        "layer3_logit_coordinates_and_intertwining": {
            "max_Q_delta_orthonormality_fro_err": max_q_orthonorm_err,
            "max_Q_delta_simplex_sum_orthogonality_fro_err": max_q_simplex_orth_err,
            "min_preclamp_S_blocks_eigenvalue": min_preclamp_S_eig,
            "max_S_half_squared_minus_S_tan_fro_err": max_shalf_sq_err,
            "max_inverse_free_whitening_intertwining_fro_err": max_whiten_intertwine_err,
            "max_prob_logit_jacobian_intertwining_fro_err": max_prob_logit_intertwine_err,
            "logit_clamp_removed": True,
            "all_passed": True,
        },
        "layer4_batch_equivariance_and_noncoincident_dims": {
            "batch_sizes_tested": batch_sizes_tested,
            "max_batch_vs_single_fro_err": max_batch_vs_single_err,
            "max_batch_permutation_equivariance_fro_err": max_batch_perm_equiv_err,
            "all_passed": True,
        },
        "layer5_separated_qre_solver_audit_original_batch2": {
            "cherry_picking_argmin_removed": True,
            "N_generated": n_gen_audit,
            "N_solver_success": n_succ_audit,
            "N_solver_failure": n_fail_audit,
            "records": solver_audit_records,
        },
    }


# ============================================================================
# Batched Spectral Radius & Transient Gain Horizon k = 1..80
# ============================================================================
def batched_rho_and_transient_gain(J: torch.Tensor, horizon: int = 80) -> Tuple[np.ndarray, np.ndarray]:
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
    raw_rr: Any = (
        round(p_sat / p_unsat, 4)
        if (p_unsat > 0.0 and n_sat > 0)
        else ("INF_ZERO_UNSAT_ANOM" if a_sat > 0 and n_unsat > 0 else "NA_UNIFORM_COHORT")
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
    if not top_candidates:
        return {"num_games": 0, "lambda_curve": [], "per_game_top20": []}

    top20 = sorted(top_candidates, key=lambda x: x["G_H_plus_J"], reverse=True)[:20]
    d_list: List[Dict[str, Any]] = []
    curve_by_lam: Dict[float, List[Tuple[float, float]]] = {lam: [] for lam in lambdas}

    for rank_idx, item in enumerate(top20, start=1):
        S_np = np.asarray(item["S_tan"], dtype=np.float64)
        B_np = np.asarray(item["B_tan"], dtype=np.float64)
        beta = float(item["beta"])
        cdyn = canonical_dyn_name(str(item["dynamics"]))
        d_tan = S_np.shape[0]
        I_d = np.eye(d_tan, dtype=np.float64)
        s_bar = float(np.trace(S_np)) / float(d_tan)

        traj: List[Dict[str, float]] = []
        for lam in lambdas:
            S_lam = (1.0 - lam) * S_np + lam * s_bar * I_d
            if cdyn == "logit_br":
                J_lam = (1.0 - LBR_ETA) * I_d + (LBR_ETA * beta) * (S_lam @ B_np)
            elif cdyn == "entropy_regularized_natural_pg":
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
                "dynamics": cdyn,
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
    self_audit_only: bool = False,
) -> Dict[str, Any]:
    t0 = time.time()
    out_path = pathlib.Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    audit_checks = verify_normal_form_engine_self_audit(device=device)
    l2_max = max(
        audit_checks["layer2_independent_enumeration_and_autograd"][
            "max_tangent_jacobian_vs_autograd_by_dynamics"
        ].values()
    )
    l5_info = audit_checks["layer5_separated_qre_solver_audit_original_batch2"]
    print(
        f"[GAME-03A SELF-AUDIT PASS] device={device} | Layer1-4 PASS "
        f"(max_jac_autograd_err={l2_max:.2e}) | Layer5 solver_success={l5_info['N_solver_success']}/{l5_info['N_generated']}"
    )

    if self_audit_only:
        payload_audit = {
            "experiment_id": "GAME03A_SELF_AUDIT_ONLY_REPORT",
            "device": str(device),
            "t4_cusolver_cpu_fallback_installed": True,
            "total_elapsed_sec": round(time.time() - t0, 3),
            "self_audit_checks": audit_checks,
        }
        dest_audit = out_path / "game03a_self_audit_report.json"
        dest_audit.write_text(json.dumps(payload_audit, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"[GAME-03A SELF-AUDIT ONLY] Saved {dest_audit}")
        return payload_audit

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

    dynamics_list = CANONICAL_DYNAMICS
    condition_records: List[Dict[str, Any]] = []

    pooled_store: Dict[Tuple[str, str], Dict[str, Any]] = {
        (f, d_name): {
            "N_generated": 0,
            "N_solver_success": 0,
            "N_solver_failure": 0,
            "N_semiboundary_among_solved": 0,
            "anom": [],
            "semi_sat_stable": [],
            "any_sat_stable": [],
            "gh_H_anom": [],
        }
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
        p_star, _, fp_err, logit_res_norm, solver_diag = solve_qre_batched(
            A=A, beta=beta, U_m=U_m, Q_delta=Q_delta, seed_offset=cond_idx
        )
        conv_mask_t = (fp_err < 1e-6) & (logit_res_norm < 1e-5)
        conv_idx = torch.nonzero(conv_mask_t, as_tuple=False).squeeze(-1)
        n_gen = int(num_games)
        n_succ = int(conv_idx.numel())
        n_fail = n_gen - n_succ

        p_conv = p_star[conv_idx]
        _, Dg_conv = eval_expected_payoff_and_jacobian(A[conv_idx], p_conv)
        S_tan, S_half, B_tan = build_tangent_operators_batched(p_conv, Dg_conv, U_m, Q_delta)

        p_conv_np = p_conv.detach().cpu().numpy()
        if n_succ > 0:
            min_mode_p = np.min(p_conv_np, axis=(1, 2))
            max_player_slack = np.max(1.0 - np.max(p_conv_np, axis=2), axis=1)
            any_sat_np = min_mode_p < 1e-3
            semi_sat_np = any_sat_np & (max_player_slack >= 1e-3)
        else:
            any_sat_np = np.zeros((0,), dtype=bool)
            semi_sat_np = np.zeros((0,), dtype=bool)
        n_semi_solved = int(np.sum(semi_sat_np))

        dyn_results: Dict[str, Any] = {}
        for cdyn in dynamics_list:
            J_tan, H_whiten = tangent_jacobian_and_whitened_H(
                S_tan=S_tan, S_half=S_half, B_tan=B_tan, beta=beta, dyn_name=cdyn
            )
            rho_J, gp_J = batched_rho_and_transient_gain(J_tan, horizon=80)

            stable_mask = rho_J < 0.98
            n_stable = int(np.sum(stable_mask))
            anom_in_stable = gp_J[stable_mask] > 5.0
            n_anom = int(np.sum(anom_in_stable))
            semi_in_stable = semi_sat_np[stable_mask]
            any_in_stable = any_sat_np[stable_mask]
            n_semi_stable = int(np.sum(semi_in_stable))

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

            pooled_key = (fam, cdyn)
            pooled_store[pooled_key]["N_generated"] += n_gen
            pooled_store[pooled_key]["N_solver_success"] += n_succ
            pooled_store[pooled_key]["N_solver_failure"] += n_fail
            pooled_store[pooled_key]["N_semiboundary_among_solved"] += n_semi_solved
            pooled_store[pooled_key]["anom"].append(anom_in_stable)
            pooled_store[pooled_key]["semi_sat_stable"].append(semi_in_stable)
            pooled_store[pooled_key]["any_sat_stable"].append(any_in_stable)
            if gh_H_anom.size > 0:
                pooled_store[pooled_key]["gh_H_anom"].append(gh_H_anom)

            if fam == "independent_random" and anom_indices.size > 0:
                local_top_order = np.argsort(gp_J[anom_indices])[::-1][:10]
                for loc_pos in local_top_order:
                    g_pos = int(anom_indices[loc_pos])
                    gh_val = float(gh_H_anom[loc_pos])
                    top_anom_by_dyn_indep[cdyn].append(
                        {
                            "family": fam,
                            "dynamics": cdyn,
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
                top_anom_by_dyn_indep[cdyn] = sorted(
                    top_anom_by_dyn_indep[cdyn], key=lambda x: x["G_H_plus_J"], reverse=True
                )[:25]

            gp_stable = gp_J[stable_mask]
            dyn_results[cdyn] = {
                "N_generated": n_gen,
                "N_solver_success": n_succ,
                "N_solver_failure": n_fail,
                "N_stable": n_stable,
                "N_semiboundary": n_semi_stable,
                "N_semiboundary_among_solver_success": n_semi_solved,
                "N_anomalous": n_anom,
                "anomaly_rate_among_stable": round(n_anom / max(n_stable, 1), 6),
                "anomaly_rate_among_generated": round(n_anom / max(n_gen, 1), 6),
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
                "N_generated": n_gen,
                "N_solver_success": n_succ,
                "N_solver_failure": n_fail,
                "N_semiboundary_among_solver_success": n_semi_solved,
                "solver_diagnostics": {
                    **solver_diag,
                    "max_prob_fp_err_all_generated": float(torch.max(fp_err).item()),
                    "p95_prob_fp_err_all_generated": float(np.percentile(fp_err.detach().cpu().numpy(), 95)),
                    "max_logit_res_all_generated": float(torch.max(logit_res_norm).item()),
                },
                "dynamics": dyn_results,
            }
        )

    pooled_summary: Dict[str, Any] = {}
    for (fam, cdyn), acc in pooled_store.items():
        anom_all = np.concatenate(acc["anom"]) if acc["anom"] else np.zeros((0,), dtype=bool)
        semi_all = np.concatenate(acc["semi_sat_stable"]) if acc["semi_sat_stable"] else np.zeros((0,), dtype=bool)
        any_all = np.concatenate(acc["any_sat_stable"]) if acc["any_sat_stable"] else np.zeros((0,), dtype=bool)
        gh_all = np.concatenate(acc["gh_H_anom"]) if acc["gh_H_anom"] else np.zeros((0,), dtype=np.float64)

        n_gen_tot = int(acc["N_generated"])
        n_succ_tot = int(acc["N_solver_success"])
        n_fail_tot = int(acc["N_solver_failure"])
        n_st_tot = int(anom_all.size)
        n_semi_st_tot = int(np.sum(semi_all))
        n_an_tot = int(np.sum(anom_all))
        key_str = f"{fam}__{cdyn}"
        pooled_summary[key_str] = {
            "family": fam,
            "dynamics": cdyn,
            "N_generated": n_gen_tot,
            "N_solver_success": n_succ_tot,
            "N_solver_failure": n_fail_tot,
            "N_stable": n_st_tot,
            "N_semiboundary": n_semi_st_tot,
            "N_semiboundary_among_solver_success": int(acc["N_semiboundary_among_solved"]),
            "N_anomalous": n_an_tot,
            "pooled_anomaly_rate_among_stable": round(n_an_tot / max(n_st_tot, 1), 6),
            "pooled_anomaly_rate_among_generated": round(n_an_tot / max(n_gen_tot, 1), 6),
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
            f"  [POOLED {key_str:46s}] gen={n_gen_tot:5d}, solved={n_succ_tot:5d} (fail={n_fail_tot:4d}), "
            f"stable={n_st_tot:5d}, semi={n_semi_st_tot:5d}, anom={n_an_tot:4d} "
            f"| RR_semi(HA)={ps['pooled_semi_saturated_risk_ratio']['risk_ratio_haldane_anscombe']} "
            f"| Metric/Coupling={ps['pooled_metric_type_fraction_tol_1p05']}/{ps['pooled_coupling_type_fraction_tol_1p05']}"
        )

    counterfactual_top20_by_dynamics = {
        cdyn: run_sensitivity_uniformization_top20(top_anom_by_dyn_indep[cdyn])
        for cdyn in dynamics_list
    }
    for cdyn, cf in counterfactual_top20_by_dynamics.items():
        print(
            f"  [TOP-20 COUNTERFACTUAL {cdyn:30s}] num={cf['num_games']} | "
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
            "canonical_dynamics": list(CANONICAL_DYNAMICS),
            "dynamics_parameters": {
                "logit_br_eta": LBR_ETA,
                "entropy_regularized_softmax_pg_alpha": SPG_ALPHA,
                "entropy_regularized_natural_pg_alpha": NPG_ALPHA,
            },
            "logit_clamp_enabled": False,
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
    parser.add_argument("--self-audit-only", action="store_true", help="Run 4-layer + solver self-audit only")
    args, _ = parser.parse_known_args(argv)
    return args


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    run_experiment(
        out_dir=args.out_dir,
        num_games=args.num_games,
        seed=args.seed,
        self_audit_only=args.self_audit_only,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
