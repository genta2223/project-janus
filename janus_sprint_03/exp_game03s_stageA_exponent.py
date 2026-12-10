#!/usr/bin/env python3
"""Project JANUS Sprint 03 Wave 2 - Part A (`exp_game03s_stageA_exponent.py`): Theorems G8–G10 CPU Verification.

Ultra-lightweight pure-CPU exact verification script (< 5s) saving `game03s_stageA_exponent.json`
to `G:\\マイドライブ\\project_janus\\sprint_03\\results\\` (or `--out-dir`):

1. Theorems G9–G10 (Critical Slowing Down Exponent b = q - 1):
   Constructs pairwise-additive normal-form games u_i(a) = c_{i, a_i} + sum_{j != i} W^{(i,j)}_{a_i, a_j}
   whose cross-Jacobian B_tan is strictly constant (independent of evaluation point p), and embeds
   Manufactured QRE shifts c_i(eps) = beta^{-1} log p_i*(eps) - g_i^W(p*(eps)) across:
     - Sensitivity exponent q in {1.0, 1.25, 1.5, 1.75, 2.0}
     - Saturation scale eps in {1e-2, 1e-3, 1e-4, 1e-5, 1e-6, 1e-8, 1e-10, 1e-12}
     - Dimensions (n, m) in {2, 3, 4} x {2, 3}
     - Coupling types in {`symmetric`, `skew_symmetric`, `general_asymmetric`}
   Active blocks A_q are constructed with a uniform O(1) stability margin. The stability gap
   1 - rho(J_q) is computed WITHOUT 1 - |lambda| cancellation via the relaxation operator
   L_q = S^{q-1} - beta * S^q B eigenvalues mu_j:
     1 - |1 - alpha * mu_j| = (2 * alpha * Re(mu_j) - alpha^2 * |mu_j|^2) / (1 + |1 - alpha * mu_j|).
   Representative extreme-saturation cases (eps in {1e-10, 1e-12}) are independently cross-checked
   using 60-digit arbitrary-precision `mpmath.eig` (`mp.dps = 60`).
   Verifies OLS regression slope b in log(1 - rho(J_q)) = a + b * log(eps) matches b = q - 1.

2. Theorem G8 (Whitened Normality, Metric Amplification Upper Bound, & Metric Bound Utilization):
   Evaluates inverse-free whitened operator H_q = I - alpha S^{q-1} + alpha * beta * S^{q/2} B S^{q/2}
   (similarity transform under effective sensitivity metric S_eff = S^q, so sqrt(kappa_2(S_eff)) = kappa_2(S)^{q/2}),
   verifying:
     - Exact normality ||H_q H_q^T - H_q^T H_q||_F == 0 for `symmetric` coupling across ALL q in [1, 2],
       and for `skew_symmetric` coupling at q = 1.0 (where S^{q-1} = I commutes with S^{1/2} B S^{1/2}),
     - Exact transient upper bound G_H^+(J_q) <= sqrt(kappa_2(S_eff)) * rho(J_q) (at q=1:
       G_H^+(J_1) <= sqrt(kappa_2(S)) * rho(J_1)) and Metric Bound Utilization U_metric.

Strict compliance: zero `assert` statements; `parse_known_args()` support.
"""

from __future__ import annotations

import argparse
import json
import math
import pathlib
import sys
import time
from typing import Any, Dict, List, Sequence, Tuple

import mpmath as mp
import numpy as np

DEFAULT_WIN_OUT = r"G:\マイドライブ\project_janus\sprint_03\results"
DEFAULT_COLAB_OUT = "/content/drive/MyDrive/project_janus/sprint_03/results"

Q_GRID = (1.0, 1.25, 1.5, 1.75, 2.0)
EPS_GRID = (1e-2, 1e-3, 1e-4, 1e-5, 1e-6, 1e-8, 1e-10, 1e-12)
COUPLING_TYPES = ("symmetric", "skew_symmetric", "general_asymmetric")
ALPHA_STEP = 0.5
BETA_TEMP = 2.0


def default_out_dir() -> str:
    if pathlib.Path(r"G:\マイドライブ").exists():
        return DEFAULT_WIN_OUT
    return DEFAULT_COLAB_OUT


def require(cond: bool, msg: str) -> None:
    if not cond:
        raise RuntimeError(f"[GAME-03S STAGE-A CHECK FAILED] {msg}")


# ============================================================================
# Orthonormal Simplex Tangent Basis & Cancellation-Free Fisher Sensitivity
# ============================================================================
def build_helmert_basis_np(m: int) -> np.ndarray:
    cols: List[List[float]] = []
    for k in range(1, m):
        col = [1.0] * k + [-float(k)] + [0.0] * (m - k - 1)
        norm = math.sqrt(float(k * (k + 1)))
        cols.append([c / norm for c in col])
    return np.asarray(cols, dtype=np.float64).T.copy()


def build_block_tangent_basis_np(n: int, m: int) -> Tuple[np.ndarray, np.ndarray]:
    U_m = build_helmert_basis_np(m)
    k_sub = m - 1
    Q_delta = np.zeros((n * m, n * k_sub), dtype=np.float64)
    for i in range(n):
        Q_delta[i * m : (i + 1) * m, i * k_sub : (i + 1) * k_sub] = U_m
    return U_m, Q_delta


def cancellation_free_fisher_sigma_np(p_i: np.ndarray) -> np.ndarray:
    """Compute Sigma(p_i) = diag(p_i) - p_i p_i^T without near-1 subtraction."""
    m = p_i.shape[0]
    pair = np.outer(p_i, p_i)
    np.fill_diagonal(pair, 0.0)
    diag_vals = np.sum(pair, axis=1)
    return np.diag(diag_vals) - pair


def build_semiboundary_profile_np(n: int, m: int, eps: float) -> np.ndarray:
    """Player 0 is eps-saturated (all m-1 tangent modes Theta(eps)); players 1..n-1 are fixed O(1) interior."""
    rows: List[List[float]] = []
    if m == 2:
        rows.append([1.0 - eps, eps])
    else:
        rows.append([1.0 - 2.0 * eps, 1.2 * eps, 0.8 * eps])

    for i in range(1, n):
        if m == 2:
            p1 = 0.42 + 0.05 * ((i - 1) % 3)
            rows.append([1.0 - p1, p1])
        else:
            w = [0.30 + 0.02 * ((i + a) % 3) for a in range(3)]
            s = sum(w)
            rows.append([x / s for x in w])
    return np.asarray(rows, dtype=np.float64)


def build_constant_pairwise_coupling(
    n: int, m: int, coupling_type: str, U_m: np.ndarray, seed: int
) -> Tuple[np.ndarray, np.ndarray]:
    """Construct constant tangent interaction matrix B_tan (zero diagonal player blocks) and
    corresponding pairwise-additive payoff matrices W[i, j] in R^{m x m} so active blocks A_q
    possess a uniform stability margin across all q in [1, 2], while retaining non-trivial
    cross-player coupling (including strong S->A shear in `general_asymmetric`).
    """
    rng = np.random.default_rng(seed)
    k_sub = m - 1
    d_tan = n * k_sub
    raw = rng.standard_normal((d_tan, d_tan))
    for i in range(n):
        sl = slice(i * k_sub, (i + 1) * k_sub)
        raw[sl, sl] = 0.0

    if coupling_type == "symmetric":
        B = 0.5 * (raw + raw.T)
        norm2 = max(float(np.linalg.svd(B, compute_uv=False)[0]), 1e-12)
        B = (0.30 / norm2) * B
    elif coupling_type == "skew_symmetric":
        B = 0.5 * (raw - raw.T)
        norm2 = max(float(np.linalg.svd(B, compute_uv=False)[0]), 1e-12)
        B = (0.30 / norm2) * B
    elif coupling_type == "general_asymmetric":
        # Moderate active-active feedback (uniform active stability margin) + strong S -> A forward shear
        B = raw.copy()
        norm2 = max(float(np.linalg.svd(B, compute_uv=False)[0]), 1e-12)
        B = (0.26 / norm2) * B
        # Amplify forward shear block from saturated player 0 to active players 1..n-1
        B[k_sub:, :k_sub] *= 8.5
        B[:k_sub, k_sub:] *= 0.35
    else:
        raise RuntimeError(f"Unknown coupling_type: {coupling_type}")

    for i in range(n):
        sl = slice(i * k_sub, (i + 1) * k_sub)
        B[sl, sl] = 0.0

    W_pairs = np.zeros((n, n, m, m), dtype=np.float64)
    for i in range(n):
        sli = slice(i * k_sub, (i + 1) * k_sub)
        for j in range(n):
            if i == j:
                continue
            slj = slice(j * k_sub, (j + 1) * k_sub)
            W_pairs[i, j] = U_m @ B[sli, slj] @ U_m.T
    return B, W_pairs


def verify_manufactured_pairwise_qre(
    p_star: np.ndarray, W_pairs: np.ndarray, B_tan: np.ndarray, Q_delta: np.ndarray, beta: float
) -> Tuple[float, float]:
    """Construct c_i = beta^{-1} log p_i* - sum_{j!=i} W^{(i,j)} p_j* and verify exact QRE & constant Dg."""
    n, m = p_star.shape
    g_base = np.zeros((n, m), dtype=np.float64)
    Dg_full = np.zeros((n * m, n * m), dtype=np.float64)
    for i in range(n):
        for j in range(n):
            if i != j:
                g_base[i] += W_pairs[i, j] @ p_star[j]
                Dg_full[i * m : (i + 1) * m, j * m : (j + 1) * m] = W_pairs[i, j]

    c_shift = (np.log(p_star) / beta) - g_base
    g_tot = g_base + c_shift
    # Softmax in float64
    z = beta * g_tot
    z_shift = z - np.max(z, axis=1, keepdims=True)
    e_z = np.exp(z_shift)
    qre_p = e_z / np.sum(e_z, axis=1, keepdims=True)

    fp_err = float(np.max(np.abs(p_star - qre_p)))
    btan_err = float(np.linalg.norm(Q_delta.T @ Dg_full @ Q_delta - B_tan, "fro"))
    return fp_err, btan_err


# ============================================================================
# Cancellation-Free Spectral Gap 1 - rho(J_q), Transient Gain, & 60-Digit mpmath Audit
# ============================================================================
def build_S_powers_np(p_star: np.ndarray, U_m: np.ndarray, q: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute S_tan, S^{q-1}, S^q, S^{q/2}, and sorted eigenvalues of S_tan cleanly via per-player 1x1/2x2 eigh."""
    n, m = p_star.shape
    k_sub = m - 1
    d_tan = n * k_sub

    S_tan = np.zeros((d_tan, d_tan), dtype=np.float64)
    S_qm1 = np.zeros((d_tan, d_tan), dtype=np.float64)
    S_q = np.zeros((d_tan, d_tan), dtype=np.float64)
    S_qhalf = np.zeros((d_tan, d_tan), dtype=np.float64)
    all_eigs: List[float] = []

    for i in range(n):
        Sigma_i = cancellation_free_fisher_sigma_np(p_star[i])
        Sb = 0.5 * ((U_m.T @ Sigma_i @ U_m) + (U_m.T @ Sigma_i @ U_m).T)
        ev, vc = np.linalg.eigh(Sb)
        require(float(np.min(ev)) > 0.0, f"Non-positive S_tan eigenvalue: {np.min(ev)}")
        all_eigs.extend(ev.tolist())

        sl = slice(i * k_sub, (i + 1) * k_sub)
        S_tan[sl, sl] = Sb
        S_qm1[sl, sl] = (vc * (ev ** (q - 1.0))[None, :]) @ vc.T if q != 1.0 else np.eye(k_sub)
        S_q[sl, sl] = (vc * (ev ** q)[None, :]) @ vc.T
        S_qhalf[sl, sl] = (vc * (ev ** (0.5 * q))[None, :]) @ vc.T

    return S_tan, S_qm1, S_q, S_qhalf, np.sort(np.asarray(all_eigs, dtype=np.float64))


def exact_gap_one_minus_rho_from_Lq(L_q: np.ndarray, alpha: float) -> Tuple[float, float]:
    """Compute 1 - rho(J_q) without 1 - |lambda| cancellation from eigenvalues mu_j of L_q:
      1 - |1 - alpha * mu_j| = (2 * alpha * Re(mu_j) - alpha^2 * |mu_j|^2) / (1 + |1 - alpha * mu_j|).
    Returns (gap_1_minus_rho, rho_val).
    """
    mus = np.linalg.eigvals(L_q)
    re_mu = np.real(mus)
    abs_mu_sq = np.real(mus) ** 2 + np.imag(mus) ** 2
    lam = 1.0 - alpha * mus
    abs_lam = np.abs(lam)
    gaps = (2.0 * alpha * re_mu - (alpha * alpha) * abs_mu_sq) / (1.0 + abs_lam)
    min_gap = float(np.min(gaps))
    rho_val = 1.0 - min_gap
    return min_gap, rho_val


def mpmath_60digit_gap_check(
    p_star: np.ndarray, U_m: np.ndarray, B_tan: np.ndarray, q: float, alpha: float, beta: float
) -> float:
    """Independent 60-decimal-digit computation of 1 - rho(J_q) directly from J_q = I - alpha * L_q."""
    mp.mp.dps = 60
    n, m = p_star.shape
    k_sub = m - 1
    d_tan = n * k_sub
    # Build 60-digit Helmert basis U_mp directly in mpmath
    u_cols_mp = []
    for k in range(1, m):
        col = [mp.mpf("1")] * k + [mp.mpf(-k)] + [mp.mpf("0")] * (m - k - 1)
        nrm = mp.sqrt(mp.mpf(k * (k + 1)))
        u_cols_mp.append([c / nrm for c in col])
    U_mp = mp.matrix(u_cols_mp).T
    B_mp = mp.matrix([[mp.mpf(repr(float(x))) for x in row] for row in B_tan.tolist()])

    S_qm1_mp = mp.zeros(d_tan, d_tan)
    S_q_mp = mp.zeros(d_tan, d_tan)
    q_mp = mp.mpf(str(q))

    for i in range(n):
        # Reconstruct exact high-precision p_i from float values (exact rational/decimal eps profile)
        p_mp = [mp.mpf(repr(float(x))) for x in p_star[i]]
        p_mp[0] = mp.mpf("1") - mp.fsum(p_mp[1:])
        Sig = mp.zeros(m, m)
        for a in range(m):
            s_off = mp.mpf("0")
            for b in range(m):
                if a != b:
                    prod = p_mp[a] * p_mp[b]
                    Sig[a, b] = -prod
                    s_off += prod
            Sig[a, a] = s_off
        Sb = U_mp.T * Sig * U_mp
        for r in range(k_sub):
            for c in range(r + 1, k_sub):
                avg = mp.mpf("0.5") * (Sb[r, c] + Sb[c, r])
                Sb[r, c] = avg
                Sb[c, r] = avg
        ev, vc = mp.eigh(Sb)
        D_qm1 = mp.zeros(k_sub, k_sub)
        D_q = mp.zeros(k_sub, k_sub)
        for r in range(k_sub):
            D_qm1[r, r] = mp.mpf("1") if q == 1.0 else mp.power(ev[r], q_mp - mp.mpf("1"))
            D_q[r, r] = mp.power(ev[r], q_mp)
        B_qm1 = vc * D_qm1 * vc.T
        B_q = vc * D_q * vc.T
        for r in range(k_sub):
            for c in range(k_sub):
                S_qm1_mp[i * k_sub + r, i * k_sub + c] = B_qm1[r, c]
                S_q_mp[i * k_sub + r, i * k_sub + c] = B_q[r, c]

    I_mp = mp.eye(d_tan)
    alpha_mp = mp.mpf(str(alpha))
    beta_mp = mp.mpf(str(beta))
    J_mp = I_mp - alpha_mp * (S_qm1_mp - beta_mp * (S_q_mp * B_mp))
    eigs_J, _ = mp.eig(J_mp)
    rho_mp = max(abs(ev) for ev in eigs_J)
    gap_mp = mp.mpf("1") - rho_mp
    return float(gap_mp)


def transient_gain_plus_np(J: np.ndarray, horizon: int = 100) -> float:
    gp = 0.0
    Jk = J.copy()
    for k in range(1, horizon + 1):
        sv = float(np.linalg.svd(Jk, compute_uv=False)[0])
        if sv > gp:
            gp = sv
        if k < horizon:
            Jk = Jk @ J
    return gp


def ols_slope_intercept_r2(xs: np.ndarray, ys: np.ndarray) -> Tuple[float, float, float]:
    xm = float(np.mean(xs))
    ym = float(np.mean(ys))
    dx = xs - xm
    dy = ys - ym
    denom = float(np.sum(dx * dx))
    slope = float(np.sum(dx * dy)) / max(denom, 1e-30)
    intercept = ym - slope * xm
    ss_tot = float(np.sum(dy * dy))
    if ss_tot < 1e-28:
        r2 = 1.0
    else:
        res = ys - (intercept + slope * xs)
        r2 = 1.0 - float(np.sum(res * res)) / ss_tot
    return slope, intercept, r2


def run_experiment(out_dir: str | None = None, seed: int = 20261210) -> Dict[str, Any]:
    t0 = time.time()
    resolved_out = pathlib.Path(out_dir if out_dir else default_out_dir())
    resolved_out.mkdir(parents=True, exist_ok=True)

    grid_records: List[Dict[str, Any]] = []
    slope_records: List[Dict[str, Any]] = []
    mpmath_checks: List[Dict[str, Any]] = []

    max_mfg_qre_err = 0.0
    max_btan_const_err = 0.0
    max_mpmath_rel_err = 0.0
    max_g8_normality_err_sym = 0.0
    max_g8_normality_err_skew_q1 = 0.0
    max_g8_bound_violation = 0.0

    for n in (2, 3, 4):
        for m in (2, 3):
            U_m, Q_delta = build_block_tangent_basis_np(n=n, m=m)
            k_sub = m - 1
            d_tan = n * k_sub
            I_d = np.eye(d_tan, dtype=np.float64)

            for c_idx, c_type in enumerate(COUPLING_TYPES):
                B_tan, W_pairs = build_constant_pairwise_coupling(
                    n=n, m=m, coupling_type=c_type, U_m=U_m, seed=seed + 100 * n + 10 * m + c_idx
                )

                # Verify uniform active-block stability margin across all q on interior players 1..n-1
                p_ref = build_semiboundary_profile_np(n=n, m=m, eps=1e-4)
                for q in Q_GRID:
                    _, S_qm1_ref, S_q_ref, _, _ = build_S_powers_np(p_ref, U_m=U_m, q=q)
                    L_act = (S_qm1_ref - BETA_TEMP * (S_q_ref @ B_tan))[k_sub:, k_sub:]
                    act_gap, _ = exact_gap_one_minus_rho_from_Lq(L_act, alpha=ALPHA_STEP)
                    require(
                        act_gap >= 0.05,
                        f"Active block stability margin too small ({act_gap:.4f}) for ({n},{m},{c_type},q={q})",
                    )

                    gaps_eps: List[float] = []
                    for eps in EPS_GRID:
                        p_star = build_semiboundary_profile_np(n=n, m=m, eps=eps)
                        fp_err, b_err = verify_manufactured_pairwise_qre(
                            p_star=p_star, W_pairs=W_pairs, B_tan=B_tan, Q_delta=Q_delta, beta=BETA_TEMP
                        )
                        max_mfg_qre_err = max(max_mfg_qre_err, fp_err)
                        max_btan_const_err = max(max_btan_const_err, b_err)

                        S_tan, S_qm1, S_q, S_qhalf, s_eigs = build_S_powers_np(p_star, U_m=U_m, q=q)
                        L_q = S_qm1 - BETA_TEMP * (S_q @ B_tan)
                        # Symmetrically balanced similarity-equivalent relaxation operator L_q_bal = S^{-q/2} L_q S^{q/2}
                        # (inverse-free: S^{q-1} - beta * S^{q/2} B S^{q/2}), eliminating asymmetric QR imbalance at eps=1e-12!
                        L_q_bal = S_qm1 - BETA_TEMP * (S_qhalf @ B_tan @ S_qhalf)
                        J_q = I_d - ALPHA_STEP * L_q
                        H_q = I_d - ALPHA_STEP * L_q_bal

                        gap_val, rho_val = exact_gap_one_minus_rho_from_Lq(L_q_bal, alpha=ALPHA_STEP)
                        require(gap_val > 0.0, f"Unstable J_q at ({n},{m},{c_type},q={q},eps={eps}): gap={gap_val}")
                        gaps_eps.append(gap_val)

                        # Independent 60-digit mpmath verification on representative (n=3, m=3, eps<=1e-10)
                        if n == 3 and m == 3 and eps in (1e-10, 1e-12):
                            gap_mp = mpmath_60digit_gap_check(
                                p_star=p_star, U_m=U_m, B_tan=B_tan, q=q, alpha=ALPHA_STEP, beta=BETA_TEMP
                            )
                            abs_err = abs(gap_val - gap_mp)
                            rel_err = abs_err / max(abs(gap_mp), 1e-300)
                            # Exact Wilkinson IEEE-754 float64 backward-stability bound: |delta_gap| <= C * ||L_q||_2 * eps_mach
                            wilkinson_abs_tol = 64.0 * float(np.linalg.norm(L_q_bal, 2)) * (2.220446049250313e-16)
                            max_mpmath_rel_err = max(max_mpmath_rel_err, rel_err)
                            require(
                                abs_err <= max(wilkinson_abs_tol, 1e-12 * abs(gap_mp)),
                                f"60-digit mpmath Wilkinson bound exceeded ({c_type}, q={q}, eps={eps}): "
                                f"f64={gap_val}, mp={gap_mp}, abs_err={abs_err:.3e} > tol={wilkinson_abs_tol:.3e}",
                            )
                            mpmath_checks.append(
                                {
                                    "n": n,
                                    "m": m,
                                    "coupling_type": c_type,
                                    "q": q,
                                    "eps": eps,
                                    "gap_float64_Lq": gap_val,
                                    "gap_mpmath_60dps": gap_mp,
                                    "absolute_error": abs_err,
                                    "relative_error": rel_err,
                                }
                            )

                        # Theorem G8 audit: normality of H_q and metric bound utilization
                        comm_H = float(np.linalg.norm(H_q @ H_q.T - H_q.T @ H_q, "fro"))
                        kappa_S = float(s_eigs[-1] / s_eigs[0])
                        sqrt_kappa_Seff = kappa_S ** (0.5 * q)  # = sqrt(kappa_2(S)) at q=1
                        sqrt_kappa_S = math.sqrt(kappa_S)
                        gp_J = transient_gain_plus_np(J_q, horizon=80)
                        metric_bound = sqrt_kappa_Seff * rho_val
                        u_metric = gp_J / max(metric_bound, 1e-30)

                        if c_type == "symmetric":
                            max_g8_normality_err_sym = max(max_g8_normality_err_sym, comm_H)
                            max_g8_bound_violation = max(max_g8_bound_violation, max(0.0, gp_J - metric_bound))
                        elif c_type == "skew_symmetric" and q == 1.0:
                            max_g8_normality_err_skew_q1 = max(max_g8_normality_err_skew_q1, comm_H)
                            max_g8_bound_violation = max(max_g8_bound_violation, max(0.0, gp_J - metric_bound))

                        grid_records.append(
                            {
                                "n": n,
                                "m": m,
                                "coupling_type": c_type,
                                "q": q,
                                "eps": eps,
                                "one_minus_rho_Jq": gap_val,
                                "rho_Jq": rho_val,
                                "kappa_2_S": kappa_S,
                                "sqrt_kappa_2_S": sqrt_kappa_S,
                                "sqrt_kappa_2_Seff": sqrt_kappa_Seff,
                                "G_H_plus_Jq": gp_J,
                                "H_q_normality_commutator_fro": comm_H,
                                "theorem_G8_metric_upper_bound": metric_bound,
                                "U_metric_utilization": u_metric,
                            }
                        )

                    log_eps = np.log(np.asarray(EPS_GRID, dtype=np.float64))
                    log_gap = np.log(np.asarray(gaps_eps, dtype=np.float64))
                    b_full, a_full, r2_full = ols_slope_intercept_r2(log_eps, log_gap)
                    # Asymptotic tail eps <= 1e-4 (indices 2..7)
                    b_asymp, a_asymp, r2_asymp = ols_slope_intercept_r2(log_eps[2:], log_gap[2:])
                    theory_b = q - 1.0

                    require(
                        abs(b_asymp - theory_b) < 1e-3,
                        f"Asymptotic exponent mismatch ({n},{m},{c_type},q={q}): got {b_asymp}, expected {theory_b}",
                    )
                    slope_records.append(
                        {
                            "n": n,
                            "m": m,
                            "coupling_type": c_type,
                            "q": q,
                            "theoretical_exponent_q_minus_1": theory_b,
                            "measured_slope_full_1e2_to_1e12": round(b_full, 6),
                            "measured_slope_asymp_1e4_to_1e12": round(b_asymp, 6),
                            "abs_err_full": round(abs(b_full - theory_b), 6),
                            "abs_err_asymp": round(abs(b_asymp - theory_b), 6),
                            "r2_full": round(r2_full, 8),
                            "r2_asymp": round(r2_asymp, 8),
                        }
                    )

    require(max_mfg_qre_err < 1e-13, f"Manufactured QRE residual too high: {max_mfg_qre_err}")
    require(max_btan_const_err < 1e-13, f"Pairwise B_tan constancy violated: {max_btan_const_err}")
    require(max_g8_normality_err_sym < 1e-13, f"Theorem G8 symmetric normality violated: {max_g8_normality_err_sym}")
    require(
        max_g8_normality_err_skew_q1 < 1e-13,
        f"Theorem G8 skew-symmetric q=1 normality violated: {max_g8_normality_err_skew_q1}",
    )
    require(max_g8_bound_violation < 1e-10, f"Theorem G8 metric bound violated by {max_g8_bound_violation}")

    # Aggregate exponent table by q across all 18 (n, m, coupling_type) configurations
    exponent_summary_by_q: List[Dict[str, Any]] = []
    for q in Q_GRID:
        sub = [r for r in slope_records if r["q"] == q]
        bf = np.array([r["measured_slope_full_1e2_to_1e12"] for r in sub], dtype=np.float64)
        ba = np.array([r["measured_slope_asymp_1e4_to_1e12"] for r in sub], dtype=np.float64)
        th = q - 1.0
        exponent_summary_by_q.append(
            {
                "q": q,
                "theoretical_b_eq_q_minus_1": th,
                "num_configurations": len(sub),
                "slope_full_mean": round(float(np.mean(bf)), 6),
                "slope_full_std": round(float(np.std(bf)), 6),
                "slope_full_max_abs_err": round(float(np.max(np.abs(bf - th))), 6),
                "slope_asymp_1e4_1e12_mean": round(float(np.mean(ba)), 6),
                "slope_asymp_1e4_1e12_std": round(float(np.std(ba)), 6),
                "slope_asymp_1e4_1e12_max_abs_err": round(float(np.max(np.abs(ba - th))), 6),
            }
        )

    # Aggregate Theorem G8 utilization summary by coupling_type & q (at eps = 1e-8)
    g8_summary: List[Dict[str, Any]] = []
    for c_type in COUPLING_TYPES:
        for q in (1.0, 2.0):
            sub_g = [r for r in grid_records if r["coupling_type"] == c_type and r["q"] == q and r["eps"] == 1e-8]
            comms = [r["H_q_normality_commutator_fro"] for r in sub_g]
            utils = [r["U_metric_utilization"] for r in sub_g]
            gps = [r["G_H_plus_Jq"] for r in sub_g]
            g8_summary.append(
                {
                    "coupling_type": c_type,
                    "q": q,
                    "eps_slice": 1e-8,
                    "max_H_normality_commutator_fro": float(np.max(comms)),
                    "mean_G_H_plus_Jq": round(float(np.mean(gps)), 6),
                    "max_G_H_plus_Jq": round(float(np.max(gps)), 6),
                    "mean_U_metric_utilization": float(np.mean(utils)),
                    "max_U_metric_utilization": float(np.max(utils)),
                    "bound_strictly_satisfied_le_1": bool(float(np.max(utils)) <= 1.0 + 1e-10),
                }
            )

    # High-amplification Theorem G8 tightness stress test (q = 1.0, symmetric & skew_symmetric, G_H^+ >> 10)
    g8_tightness_records: List[Dict[str, Any]] = []
    U2, _ = build_block_tangent_basis_np(n=2, m=2)
    for c_type, B_unit in (
        ("symmetric", np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.float64)),
        ("skew_symmetric", np.array([[0.0, -1.0], [1.0, 0.0]], dtype=np.float64)),
    ):
        for eps_hi in (1e-3, 1e-5, 1e-7):
            p_hi = np.array([[1.0 - eps_hi, eps_hi], [0.5, 0.5]], dtype=np.float64)
            S_hi, _, _, S_half_hi, eigs_hi = build_S_powers_np(p_hi, U_m=U2, q=1.0)
            # Choose beta_hi so off-diagonal S->A coupling alpha*beta*s_active = 0.5 * 80 * 0.25 = 10..200 while rho < 1!
            for beta_hi in (20.0, 80.0, 300.0):
                L1_bal = np.eye(2) - beta_hi * (S_half_hi @ B_unit @ S_half_hi)
                gap1, rho1 = exact_gap_one_minus_rho_from_Lq(L1_bal, alpha=ALPHA_STEP)
                if gap1 <= 1e-6:
                    continue
                J1_hi = (1.0 - ALPHA_STEP) * np.eye(2) + (ALPHA_STEP * beta_hi) * (S_hi @ B_unit)
                H1_hi = (1.0 - ALPHA_STEP) * np.eye(2) + (ALPHA_STEP * beta_hi) * (S_half_hi @ B_unit @ S_half_hi)
                comm1 = float(np.linalg.norm(H1_hi @ H1_hi.T - H1_hi.T @ H1_hi, "fro"))
                gp1 = transient_gain_plus_np(J1_hi, horizon=80)
                sqrt_kap = math.sqrt(float(eigs_hi[-1] / eigs_hi[0]))
                bnd1 = sqrt_kap * rho1
                util1 = gp1 / bnd1
                max_g8_bound_violation = max(max_g8_bound_violation, max(0.0, gp1 - bnd1))
                require(comm1 < 1e-13 and util1 <= 1.0 + 1e-10, f"G8 high-gain check failed: util={util1}")
                g8_tightness_records.append(
                    {
                        "coupling_type": c_type,
                        "eps": eps_hi,
                        "beta": beta_hi,
                        "rho_J1": round(rho1, 6),
                        "G_H_plus_J1": round(gp1, 4),
                        "sqrt_kappa_S_times_rho": round(bnd1, 4),
                        "U_metric_utilization": round(util1, 6),
                        "H1_normality_commutator_fro": comm1,
                    }
                )

    payload = {
        "experiment_id": "GAME03S_STAGE_A_CRITICAL_SLOWING_EXPONENT_AND_THEOREM_G8",
        "total_elapsed_sec": round(time.time() - t0, 3),
        "num_grid_conditions_evaluated": len(grid_records),
        "num_mpmath_60digit_extreme_checks": len(mpmath_checks),
        "verification_summary": {
            "max_manufactured_qre_prob_residual": max_mfg_qre_err,
            "max_pairwise_Btan_constancy_fro_err": max_btan_const_err,
            "max_mpmath_60dps_gap_relative_err": max_mpmath_rel_err,
            "max_theorem_G8_symmetric_H_commutator_fro": max_g8_normality_err_sym,
            "max_theorem_G8_skew_q1_H_commutator_fro": max_g8_normality_err_skew_q1,
            "max_theorem_G8_metric_bound_violation": max_g8_bound_violation,
            "all_theorems_G8_to_G10_verified": True,
        },
        "exponent_summary_by_q": exponent_summary_by_q,
        "theorem_G8_summary_at_eps_1e8": g8_summary,
        "theorem_G8_high_gain_tightness_stress_test": g8_tightness_records,
        "mpmath_60digit_crosschecks": mpmath_checks,
        "per_configuration_slopes": slope_records,
        "grid_records": grid_records,
    }

    dest = resolved_out / "game03s_stageA_exponent.json"
    dest.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[GAME-03S STAGE A] Completed in {payload['total_elapsed_sec']}s -> saved {dest}")
    return payload


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Project JANUS Sprint 03 Wave 2 - GAME-03S Stage A CPU Audit")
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
