#!/usr/bin/env python3
"""Project JANUS Sprint 03 Wave 2 - Part B (`exp_nac03r_matched_lazy_rich.py`): Matched Lazy–Rich Sweep (`NAC-03R`).

Colab GPU Experiment (`NAC-03R` — Paired Same-Initialization Lazy–Rich Continuum & Directional Margin Repair):
  Evaluates C_7^{\\boxtimes 2} (primary, K=10: 30 train + 10 unseen) and C_5^{\\boxtimes 3}
  (secondary, K=10: 70 train + 10 unseen) across 3 bijective representations
  (`Rep_A_onehot`, `Rep_C_aligned`, `Rep_D_carry_free`), scale factor
  alpha in {0.1, 0.3, 1.0, 3.0, 10.0, 30.0}, and 8 seeds.

  Paired Same-Initialization Model Comparison (trained with Full-batch GD, eta_alpha = eta_0 / alpha^2):
    1. Full nonlinear MLP:
         F_{alpha, theta}(x) = f_{theta_0}(x) + alpha * (f_theta(x) - f_{theta_0}(x))
    2. Frozen initial linearization (exact full-output Jacobian J_{theta_0}(x) constructed via autograd):
         F_{alpha, theta}^{lin}(x) = f_{theta_0}(x) + alpha * J_{theta_0}(x) (theta - theta_0)

  Startup Self-Audit (mandatory PASS):
    - Verifies output and parameter-gradient agreement (< 1e-13) between Full MLP and Frozen Linearization at t = 0
    - Verifies exact full-output matrix NTK K_{(x,a),(x',b)} against autograd Jacobian Gram (< 1e-12)
      and verifies multi-step output dynamics equivalence of Frozen Linearization with full-output NTK (< 1e-13).

  Per-Seed Checkpoint Measurements (step in [0, 1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1000 ("final")]):
    - Paired Lazy–Rich representation advantage gap: RAG_alpha = Acc_{full, alpha} - Acc_{lin, alpha}
    - Individual per-seed s_K(t), D_shape(t), D_rescale(t) for BOTH scalar NTK K_t and full-output NTK K_full_t
    - Theorems I8–I10 active transport & directional repair metrics:
        R_active = Delta C - T_0 Delta A,  Delta Z = (T_t - T_0) Y_T,
        cos_repair = <E_0, Delta Z>_F / (||E_0||_F ||Delta Z||_F),
        and exact error-reduction decomposition ||E_0||_F^2 - ||E_t||_F^2 == 2 <E_0, Delta Z>_F - ||Delta Z||_F^2
    - Per-unseen-point margins m_x(0), m_x(t), Delta m_x(t) explicitly separated into carry-rollover
      classes vs carry-free classes, plus cumulative learning-signal budget B(0, t) = sum_{tau < t} eta_alpha ||g_T(tau)||_F.

  Outputs:
    - `<out_dir>/nac03r_matched_lazy_rich.json`       (full aggregated + final per-seed & per-class summary)
    - `<out_dir>/nac03r_per_seed_trajectories.json`   (complete 8-seed checkpoint trajectories)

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
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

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
ALPHA_GRID = (0.1, 0.3, 1.0, 3.0, 10.0, 30.0)
DEFAULT_CHECKPOINTS = (0, 1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1000)


def require(cond: bool, msg: str) -> None:
    if not cond:
        raise RuntimeError(f"[NAC-03R MATCHED LAZY-RICH CHECK FAILED] {msg}")


# ============================================================================
# Channel, 3 Bijections, & Carry-Class Identification (Parity with I03-2/I03-R1)
# ============================================================================
def find_codebook_bitmask(n: int, d: int, target_k: int, order_mode: str) -> List[Tuple[int, ...]]:
    coords = list(itertools.product(range(n), repeat=d))
    num_v = len(coords)
    closed_masks = [0] * num_v
    for u, cu in enumerate(coords):
        m = 0
        for v, cv in enumerate(coords):
            if all(((a - b) % n) in (0, 1, n - 1) for a, b in zip(cu, cv)):
                m |= 1 << v
        closed_masks[u] = m

    if order_mode == "sprint01":
        order = sorted(
            range(num_v), key=lambda idx: sum((k + 2) * coords[idx][k] for k in range(d)) % (n + 2)
        )
    elif order_mode == "carry_free_canonical":
        order = sorted(
            range(num_v),
            key=lambda idx: (
                sum(1 for k in range(d) if coords[idx][k] == n - 1),
                sum(((d - k + 3) * ((coords[idx][k] + 2) % n)) for k in range(d)) % (n + 4),
                -idx,
            ),
        )
    else:
        raise RuntimeError(f"Unknown order_mode: {order_mode}")

    all_full = (1 << num_v) - 1
    sol: List[int] = []

    def backtrack(chosen_mask: int, avail_mask: int, count: int) -> bool:
        if count == target_k:
            sol.append(chosen_mask)
            return True
        if avail_mask.bit_count() < target_k - count:
            return False
        for v in order:
            bit = 1 << v
            if avail_mask & bit:
                avail_mask ^= bit
                if backtrack(chosen_mask | bit, avail_mask & ~closed_masks[v], count + 1):
                    return True
        return False

    ok = backtrack(0, all_full, 0)
    require(ok and len(sol) == 1, f"Failed codebook search ({order_mode}) on C_{n}^{d}")
    return [coords[v] for v in range(num_v) if (sol[0] >> v) & 1]


def build_channel_and_carry_partition(
    n: int, d: int, k_cw: int
) -> Tuple[Dict[str, Any], Dict[str, np.ndarray]]:
    all_states = list(itertools.product(range(n), repeat=d))
    state_to_id = {s: i for i, s in enumerate(all_states)}
    num_states = len(all_states)

    codewords = find_codebook_bitmask(n, d, k_cw, order_mode="sprint01")
    offsets = list(itertools.product((0, 1), repeat=d))
    ball_size = len(offsets)

    balls: List[List[int]] = []
    for cw in codewords:
        balls.append([state_to_id[tuple((cw[i] + eps[i]) % n for i in range(d))] for eps in offsets])

    train_sids: List[int] = []
    train_labels: List[int] = []
    unseen_sids: List[int] = []
    unseen_labels: List[int] = []
    for a, b_ids in enumerate(balls):
        for j in range(ball_size - 1):
            train_sids.append(b_ids[j])
            train_labels.append(a)
        unseen_sids.append(b_ids[ball_size - 1])
        unseen_labels.append(a)

    ordered_act_sids = train_sids + unseen_sids
    feat_dim = d * n
    base_onehot = np.zeros((num_states, feat_dim), dtype=np.float64)
    for sid, coords in enumerate(all_states):
        for ax, val in enumerate(coords):
            base_onehot[sid, ax * n + val] = 1.0

    perm_a = np.arange(num_states, dtype=np.int64)

    perm_c = np.full((num_states,), -1, dtype=np.int64)
    used_c = set()
    cur = 0
    for b_ids in balls:
        for sid in b_ids:
            perm_c[sid] = cur
            used_c.add(cur)
            cur += 1
    for sid in range(num_states):
        if perm_c[sid] == -1:
            while cur in used_c:
                cur += 1
            perm_c[sid] = cur
            used_c.add(cur)
            cur += 1

    target_anchors = find_codebook_bitmask(n, d, k_cw, order_mode="carry_free_canonical")
    perm_d_cf = np.full((num_states,), -1, dtype=np.int64)
    used_cf = set()
    for m_idx, b_ids in enumerate(balls):
        tgt_anchor = target_anchors[(3 * m_idx + 4) % k_cw]
        for off_idx, eps in enumerate(offsets):
            eps_perm = tuple(eps[d - 1 - ax] for ax in range(d))
            tgt_coord = tuple((tgt_anchor[ax] + eps_perm[ax]) % n for ax in range(d))
            tgt_sid = state_to_id[tgt_coord]
            perm_d_cf[b_ids[off_idx]] = tgt_sid
            used_cf.add(tgt_sid)
    rem_targets = [t for t in range(num_states) if t not in used_cf]
    rc_idx = 0
    for sid in range(num_states):
        if perm_d_cf[sid] == -1:
            perm_d_cf[sid] = rem_targets[rc_idx]
            rc_idx += 1

    # Identify Rep_C base-n carry-rollover classes vs non-carry classes deterministically:
    # In Rep_C, ball `a` occupies contiguous integers [a * 2^d, (a+1) * 2^d - 1].
    # Base-n carry rollover occurs inside ball `a` iff floor((a * 2^d) / n) != floor(((a+1)*2^d - 1) / n),
    # and specifically at the unseen last corner `u = (a+1)*2^d - 1` iff `u % n == 0` (rolled over from u-1)!
    ball_carry_classes: List[int] = []
    test_corner_carry_classes: List[int] = []
    no_carry_classes: List[int] = []
    for a in range(k_cw):
        lo_id = a * ball_size
        hi_id = (a + 1) * ball_size - 1
        has_ball_carry = (lo_id // n) != (hi_id // n)
        has_corner_carry = (hi_id % n) == 0
        if has_ball_carry:
            ball_carry_classes.append(a)
        else:
            no_carry_classes.append(a)
        if has_corner_carry:
            test_corner_carry_classes.append(a)

    reps_act = {
        "Rep_A_onehot": base_onehot[perm_a][ordered_act_sids],
        "Rep_C_aligned": base_onehot[perm_c][ordered_act_sids],
        "Rep_D_carry_free": base_onehot[perm_d_cf][ordered_act_sids],
    }
    ch_info = {
        "n": n,
        "d": d,
        "num_states": num_states,
        "feat_dim": feat_dim,
        "num_classes": k_cw,
        "n_train": len(train_sids),
        "n_unseen": len(unseen_sids),
        "train_labels": np.array(train_labels, dtype=np.int64),
        "unseen_labels": np.array(unseen_labels, dtype=np.int64),
        "repC_ball_carry_classes": ball_carry_classes,
        "repC_test_corner_carry_classes": test_corner_carry_classes,
        "repC_no_carry_classes": no_carry_classes,
    }
    return ch_info, reps_act


# ============================================================================
# Exact Autograd Full-Output Jacobian J_{theta_0} & Fast Analytical Full/Scalar NTK
# ============================================================================
def build_exact_autograd_full_jacobian_f64(
    X_act_f64: torch.Tensor,
    init_weights_f64: Tuple[torch.Tensor, ...],
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Construct exact full-output Jacobian J_{theta_0} in R^{S x (N*K) x P} via torch.autograd.grad,
    plus base output f_{theta_0}(X) in R^{S x N x K}.
    """
    W1_0, b1_0, W2_0, b2_0, W3_0, b3_0 = init_weights_f64
    S = W1_0.shape[0]
    N, D = X_act_f64.shape
    K_cls = W3_0.shape[2]

    jac_seeds: List[torch.Tensor] = []
    f0_seeds: List[torch.Tensor] = []

    for s in range(S):
        p_tensors = [
            W1_0[s].detach().clone().requires_grad_(True),
            b1_0[s].detach().clone().requires_grad_(True),
            W2_0[s].detach().clone().requires_grad_(True),
            b2_0[s].detach().clone().requires_grad_(True),
            W3_0[s].detach().clone().requires_grad_(True),
            b3_0[s].detach().clone().requires_grad_(True),
        ]
        h1 = F.relu(X_act_f64 @ p_tensors[0] + p_tensors[1])
        h2 = F.relu(h1 @ p_tensors[2] + p_tensors[3])
        out = h2 @ p_tensors[4] + p_tensors[5]  # (N, K)
        f0_seeds.append(out.detach())

        flat_out = out.reshape(-1)  # (N*K,)
        rows_nk: List[torch.Tensor] = []
        for idx_nk in range(N * K_cls):
            grads = torch.autograd.grad(flat_out[idx_nk], p_tensors, retain_graph=True)
            rows_nk.append(torch.cat([g.reshape(-1) for g in grads]))
        jac_seeds.append(torch.stack(rows_nk, dim=0))  # (N*K, P)

    return torch.stack(f0_seeds, dim=0), torch.stack(jac_seeds, dim=0)


def compute_batched_full_and_scalar_ntk_f64(
    X_act_f64: torch.Tensor,
    W1: torch.Tensor,
    b1: torch.Tensor,
    W2: torch.Tensor,
    b2: torch.Tensor,
    W3: torch.Tensor,
    b3: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Return (K_scalar, K_full_output) in float64:
      - K_scalar      : (S, N, N), K_scalar[s, i, j] = sum_a <grad f_a(x_i), grad f_a(x_j)>
      - K_full_output : (S, N*K, N*K), K_full_output[s, i*K+a, j*K+b] = <grad f_a(x_i), grad f_b(x_j)>.
    """
    with torch.no_grad():
        S = W1.shape[0]
        N, D = X_act_f64.shape
        K_cls = W3.shape[2]
        dev = X_act_f64.device

        X_b = X_act_f64.unsqueeze(0).expand(S, N, D)
        z1 = torch.bmm(X_b, W1) + b1
        m1 = (z1 > 0.0).to(torch.float64)
        h1 = z1 * m1

        z2 = torch.bmm(h1, W2) + b2
        m2 = (z2 > 0.0).to(torch.float64)
        h2 = z2 * m2

        gram_x = (X_act_f64 @ X_act_f64.T + 1.0).unsqueeze(0)  # (1, N, N)
        gram_h1 = torch.bmm(h1, h1.transpose(1, 2)) + 1.0      # (S, N, N)
        gram_h2 = torch.bmm(h2, h2.transpose(1, 2)) + 1.0      # (S, N, N)

        # g2[s, i, a, m] = m2[s, i, m] * W3[s, m, a] -> (S, N, K, H)
        g2 = m2.unsqueeze(2) * W3.transpose(1, 2).unsqueeze(1)
        back1 = torch.bmm(g2.reshape(S, N * K_cls, -1), W2.transpose(1, 2)).reshape(S, N, K_cls, -1)
        g1 = m1.unsqueeze(2) * back1

        # Scalar trace-contracted NTK (S, N, N)
        g2_n = g2.reshape(S, N, -1)
        g1_n = g1.reshape(S, N, -1)
        K_scalar = (
            gram_x * torch.bmm(g1_n, g1_n.transpose(1, 2))
            + gram_h1 * torch.bmm(g2_n, g2_n.transpose(1, 2))
            + float(K_cls) * gram_h2
        )
        K_scalar = 0.5 * (K_scalar + K_scalar.transpose(1, 2))

        # Full-output matrix NTK (S, N*K, N*K)
        g2_nk = g2.reshape(S, N * K_cls, -1)
        g1_nk = g1.reshape(S, N * K_cls, -1)
        dot_g2_full = torch.bmm(g2_nk, g2_nk.transpose(1, 2)).reshape(S, N, K_cls, N, K_cls)
        dot_g1_full = torch.bmm(g1_nk, g1_nk.transpose(1, 2)).reshape(S, N, K_cls, N, K_cls)
        eye_k = torch.eye(K_cls, dtype=torch.float64, device=dev).view(1, 1, K_cls, 1, K_cls)

        K_full_5d = (
            gram_x.view(1, N, 1, N, 1) * dot_g1_full
            + gram_h1.view(S, N, 1, N, 1) * dot_g2_full
            + gram_h2.view(S, N, 1, N, 1) * eye_k
        )
        K_full = K_full_5d.reshape(S, N * K_cls, N * K_cls)
        K_full = 0.5 * (K_full + K_full.transpose(1, 2))
        return K_scalar, K_full


def flatten_param_grads_batched(grads: Sequence[torch.Tensor]) -> torch.Tensor:
    """Flatten batched parameter gradients [(S, ...), ...] into (S, P)."""
    S = grads[0].shape[0]
    return torch.cat([g.reshape(S, -1) for g in grads], dim=1)


def verify_paired_lazy_rich_self_audit(device: torch.device) -> Dict[str, float]:
    """Startup self-audit verifying:
      (1) t = 0 output & parameter-gradient agreement (< 1e-13) between Full MLP and Frozen Linearization,
      (2) analytical full-output NTK K_{(x,a),(x',b)} vs autograd J_{theta_0} J_{theta_0}^T (< 1e-12),
      (3) multi-step parameter-space Frozen Linearization output dynamics == full-output NTK kernel dynamics (< 1e-13).
    """
    torch.manual_seed(77123)
    S, N, n_tr, D, H, K_cls = 2, 6, 4, 5, 12, 4
    X = torch.randn((N, D), dtype=torch.float64, device=device)
    y_tr = torch.tensor([0, 1, 2, 3], dtype=torch.long, device=device)
    Y_tr_01 = F.one_hot(y_tr, num_classes=K_cls).to(torch.float64).unsqueeze(0).expand(S, n_tr, K_cls)

    init_w = (
        torch.randn((S, D, H), dtype=torch.float64, device=device) / math.sqrt(D),
        torch.zeros((S, 1, H), dtype=torch.float64, device=device),
        torch.randn((S, H, H), dtype=torch.float64, device=device) / math.sqrt(H),
        torch.zeros((S, 1, H), dtype=torch.float64, device=device),
        torch.randn((S, H, K_cls), dtype=torch.float64, device=device) / math.sqrt(H),
        torch.zeros((S, 1, K_cls), dtype=torch.float64, device=device),
    )
    f0, J0 = build_exact_autograd_full_jacobian_f64(X, init_w)  # (S, N, K), (S, N*K, P)
    K_sc_fast, K_full_fast = compute_batched_full_and_scalar_ntk_f64(X, *init_w)
    K_full_auto = torch.bmm(J0, J0.transpose(1, 2))
    ntk_full_rel_err = float(torch.linalg.norm(K_full_fast - K_full_auto) / torch.linalg.norm(K_full_auto))
    require(ntk_full_rel_err < 1e-12, f"Full-output NTK mismatch vs autograd: {ntk_full_rel_err}")

    # Check t=0 output & gradient parity at alpha = 3.0
    alpha_chk = 3.0
    eta0_chk = 0.05
    eta_alpha = eta0_chk / (alpha_chk * alpha_chk)
    params = [w.clone().requires_grad_(True) for w in init_w]
    h1 = F.relu(torch.bmm(X[:n_tr].unsqueeze(0).expand(S, n_tr, D), params[0]) + params[1])
    h2 = F.relu(torch.bmm(h1, params[2]) + params[3])
    f_tr = torch.bmm(h2, params[4]) + params[5]
    F_full_0 = f0[:, :n_tr, :] + alpha_chk * (f_tr - f0[:, :n_tr, :])
    loss_full_0 = F.cross_entropy(
        F_full_0.reshape(-1, K_cls), y_tr.unsqueeze(0).expand(S, n_tr).reshape(-1), reduction="sum"
    ) / float(n_tr)
    grads_full_0 = torch.autograd.grad(loss_full_0, params)
    g_theta_full_0 = flatten_param_grads_batched(grads_full_0)

    dtheta = torch.zeros((S, J0.shape[2]), dtype=torch.float64, device=device)
    F_lin_0 = f0[:, :n_tr, :] + alpha_chk * torch.bmm(
        J0[:, : n_tr * K_cls, :], dtheta.unsqueeze(-1)
    ).reshape(S, n_tr, K_cls)
    out_t0_diff = float(torch.max(torch.abs(F_full_0.detach() - F_lin_0)).item())

    g_T_lin_0 = (torch.softmax(F_lin_0, dim=-1) - Y_tr_01) / float(n_tr)
    g_theta_lin_0 = alpha_chk * torch.bmm(
        J0[:, : n_tr * K_cls, :].transpose(1, 2), g_T_lin_0.reshape(S, n_tr * K_cls, 1)
    ).squeeze(-1)
    grad_t0_diff = float(torch.linalg.norm(g_theta_full_0 - g_theta_lin_0).item())

    require(out_t0_diff < 1e-14, f"t=0 output mismatch: {out_t0_diff}")
    require(grad_t0_diff < 1e-13, f"t=0 parameter gradient mismatch: {grad_t0_diff}")

    # Multi-step check: parameter-space linearized GD vs direct full-output NTK logit dynamics
    F_ntk_traj = f0.reshape(S, N * K_cls).clone()
    for _ in range(5):
        F_lin_all = f0.reshape(S, N * K_cls) + alpha_chk * torch.bmm(J0, dtheta.unsqueeze(-1)).squeeze(-1)
        probs_tr = torch.softmax(F_lin_all[:, : n_tr * K_cls].reshape(S, n_tr, K_cls), dim=-1)
        g_T = ((probs_tr - Y_tr_01) / float(n_tr)).reshape(S, n_tr * K_cls)

        grad_theta = alpha_chk * torch.bmm(J0[:, : n_tr * K_cls, :].transpose(1, 2), g_T.unsqueeze(-1)).squeeze(-1)
        dtheta = dtheta - eta_alpha * grad_theta

        # Direct full-output NTK step in function space
        probs_ntk = torch.softmax(F_ntk_traj[:, : n_tr * K_cls].reshape(S, n_tr, K_cls), dim=-1)
        g_T_ntk = ((probs_ntk - Y_tr_01) / float(n_tr)).reshape(S, n_tr * K_cls)
        F_ntk_traj = F_ntk_traj - eta0_chk * torch.bmm(K_full_fast[:, :, : n_tr * K_cls], g_T_ntk.unsqueeze(-1)).squeeze(-1)

    F_lin_end = f0.reshape(S, N * K_cls) + alpha_chk * torch.bmm(J0, dtheta.unsqueeze(-1)).squeeze(-1)
    lin_vs_ntk_err = float(torch.linalg.norm(F_lin_end - F_ntk_traj) / torch.linalg.norm(F_ntk_traj))
    require(lin_vs_ntk_err < 1e-13, f"Frozen linearization vs full-output NTK trajectory mismatch: {lin_vs_ntk_err}")

    return {
        "t0_output_max_diff": out_t0_diff,
        "t0_param_grad_l2_diff": grad_t0_diff,
        "full_output_ntk_vs_autograd_rel_err": ntk_full_rel_err,
        "frozen_linearization_vs_full_ntk_5step_rel_err": lin_vs_ntk_err,
    }


# ============================================================================
# Per-Seed Kernel Scale/Shape/Rescale & Theorems I8–I10 Directional Repair Audit
# ============================================================================
def sym_pinv_eigh_np(A: np.ndarray, relative_tol: float = 1e-10) -> np.ndarray:
    A_sym = 0.5 * (A + A.T)
    eigs, vecs = np.linalg.eigh(A_sym)
    scale = max(float(np.max(eigs)), 0.0)
    act = eigs > max(relative_tol * scale, 1e-30)
    if not np.any(act):
        return np.zeros_like(A_sym)
    V = vecs[:, act]
    return (V * (1.0 / eigs[act])[None, :]) @ V.T


def direct_matrix_scale_shape_rescale_np(K_t: np.ndarray, K_0: np.ndarray) -> Tuple[float, float, float, float]:
    """Directly compute exact (s_K, D_shape, D_rescale_rel_Kt, D_rescale_rel_K0) from raw matrices."""
    n0 = max(float(np.linalg.norm(K_0, "fro")), 1e-30)
    nt = max(float(np.linalg.norm(K_t, "fro")), 1e-30)
    s_k = nt / n0
    U_0 = K_0 / n0
    U_t = K_t / nt
    d_shape = float(np.linalg.norm(U_t - U_0, "fro"))
    proj_coeff = float(np.sum(K_t * U_0))
    res_mat = K_t - proj_coeff * U_0
    res_fro = float(np.linalg.norm(res_mat, "fro"))
    return s_k, d_shape, res_fro / nt, res_fro / n0


def evaluate_theorems_i8_to_i10_seed_np(
    K_t: np.ndarray,
    K_0: np.ndarray,
    T_0: np.ndarray,
    E_0_c: np.ndarray,
    Y_T_c: np.ndarray,
    Y_U_c: np.ndarray,
    n_tr: int,
) -> Dict[str, float]:
    A_0 = K_0[:n_tr, :n_tr]
    C_0 = K_0[n_tr:, :n_tr]
    A_t = K_t[:n_tr, :n_tr]
    C_t = K_t[n_tr:, :n_tr]

    dA = A_t - A_0
    dC = C_t - C_0
    R_active = dC - T_0 @ dA

    A_t_pinv = sym_pinv_eigh_np(A_t, relative_tol=1e-10)
    T_t = C_t @ A_t_pinv

    # Theorem I8 check: T_t - T_0 == R_active @ A_t^+ when A_0, A_t have full rank
    i8_identity_err = float(np.linalg.norm((T_t - T_0) - (R_active @ A_t_pinv), "fro"))

    dZ = (T_t - T_0) @ Y_T_c
    E_t_c = Y_U_c - T_t @ Y_T_c

    e0_sq = float(np.sum(E_0_c * E_0_c))
    et_sq = float(np.sum(E_t_c * E_t_c))
    dz_sq = float(np.sum(dZ * dZ))
    inner_e0_dz = float(np.sum(E_0_c * dZ))

    # Theorem I9-I10 exact error-reduction decomposition: ||E_0||^2 - ||E_t||^2 == 2<E_0, dZ> - ||dZ||^2
    lhs_drop = e0_sq - et_sq
    rhs_decomp = 2.0 * inner_e0_dz - dz_sq
    decomp_err = abs(lhs_drop - rhs_decomp)
    require(decomp_err < 1e-10 * max(1.0, e0_sq, et_sq), f"Theorem I9/I10 decomposition error: {decomp_err}")

    e0_norm = math.sqrt(max(e0_sq, 0.0))
    dz_norm = math.sqrt(max(dz_sq, 0.0))
    cos_rep = (inner_e0_dz / (e0_norm * dz_norm)) if (e0_norm > 1e-15 and dz_norm > 1e-15) else 0.0
    yu_sq = max(float(np.sum(Y_U_c * Y_U_c)), 1e-30)

    return {
        "R_active_fro": float(np.linalg.norm(R_active, "fro")),
        "delta_Z_fro": dz_norm,
        "cos_repair": cos_rep,
        "error_drop_lhs": lhs_drop,
        "alignment_term_2_inner_E0_dZ": 2.0 * inner_e0_dz,
        "overshoot_penalty_dZ_sq": dz_sq,
        "decomposition_abs_residual": decomp_err,
        "theorem_I8_operator_residual": i8_identity_err,
        "gte_centered_t": et_sq / yu_sq,
    }


def compute_true_class_margins_np(logits_s_u: np.ndarray, u_labels: np.ndarray) -> np.ndarray:
    """Return (S, n_u) array of per-unseen-point true-vs-best-competitor logit margins."""
    S, n_u, k_cw = logits_s_u.shape
    out = np.zeros((S, n_u), dtype=np.float64)
    for s in range(S):
        for i in range(n_u):
            yt = int(u_labels[i])
            best_other = max(float(logits_s_u[s, i, c]) for c in range(k_cw) if c != yt)
            out[s, i] = float(logits_s_u[s, i, yt]) - best_other
    return out


# ============================================================================
# Paired Full-Batch GD Training Loop for a Single (Channel, Rep, Alpha)
# ============================================================================
def run_paired_alpha_condition(
    X_act_f64: torch.Tensor,
    ch_info: Dict[str, Any],
    init_weights_f64: Tuple[torch.Tensor, ...],
    f0_all: torch.Tensor,
    J0_all: torch.Tensor,
    K0_sc_np: np.ndarray,
    K0_full_np: np.ndarray,
    alpha: float,
    eta_0: float,
    total_steps: int,
    checkpoints: Sequence[int],
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    device = X_act_f64.device
    S = f0_all.shape[0]
    n_tr = ch_info["n_train"]
    n_u = ch_info["n_unseen"]
    k_cw = ch_info["num_classes"]
    N_tot = n_tr + n_u
    D = X_act_f64.shape[1]
    P_dim = J0_all.shape[2]

    tr_lbl_np = ch_info["train_labels"]
    u_lbl_np = ch_info["unseen_labels"]
    y_tr = torch.tensor(tr_lbl_np, dtype=torch.long, device=device)
    y_tr_oh = F.one_hot(y_tr, num_classes=k_cw).to(torch.float64).unsqueeze(0).expand(S, n_tr, k_cw)
    y_tr_flat = y_tr.unsqueeze(0).expand(S, n_tr).reshape(-1)

    Y_T_01_np = np.eye(k_cw, dtype=np.float64)[tr_lbl_np]
    Y_U_01_np = np.eye(k_cw, dtype=np.float64)[u_lbl_np]
    Y_T_c_np = Y_T_01_np - (1.0 / float(k_cw))
    Y_U_c_np = Y_U_01_np - (1.0 / float(k_cw))

    # Precompute seed-wise T_0 and E_0_c
    T0_seeds = [
        K0_sc_np[s, n_tr:, :n_tr] @ sym_pinv_eigh_np(K0_sc_np[s, :n_tr, :n_tr], relative_tol=1e-10)
        for s in range(S)
    ]
    E0_c_seeds = [Y_U_c_np - T0_seeds[s] @ Y_T_c_np for s in range(S)]

    carry_cls = ch_info["repC_ball_carry_classes"]
    corner_carry_cls = ch_info["repC_test_corner_carry_classes"]
    nocarry_cls = ch_info["repC_no_carry_classes"]

    eta_alpha = eta_0 / (alpha * alpha)
    X_tr_b = X_act_f64[:n_tr].unsqueeze(0).expand(S, n_tr, D)
    X_u_b = X_act_f64[n_tr:].unsqueeze(0).expand(S, n_u, D)
    J0_tr = J0_all[:, : n_tr * k_cw, :]  # (S, n_tr*K, P)

    # Full nonlinear MLP state
    W1 = init_weights_f64[0].clone().requires_grad_(True)
    b1 = init_weights_f64[1].clone().requires_grad_(True)
    W2 = init_weights_f64[2].clone().requires_grad_(True)
    b2 = init_weights_f64[3].clone().requires_grad_(True)
    W3 = init_weights_f64[4].clone().requires_grad_(True)
    b3 = init_weights_f64[5].clone().requires_grad_(True)
    full_params = [W1, b1, W2, b2, W3, b3]

    # Frozen initial linearization state: delta_theta = theta_lin - theta_0 in R^{S x P}
    dtheta_lin = torch.zeros((S, P_dim), dtype=torch.float64, device=device)

    # Cumulative signal budgets per seed
    bud_full_eta_a_gT = np.zeros((S,), dtype=np.float64)
    bud_full_eta0_gT = np.zeros((S,), dtype=np.float64)
    bud_lin_eta_a_gT = np.zeros((S,), dtype=np.float64)
    bud_lin_eta0_gT = np.zeros((S,), dtype=np.float64)

    m0_full_np: Optional[np.ndarray] = None
    m0_lin_np: Optional[np.ndarray] = None

    agg_checkpoints: List[Dict[str, Any]] = []
    per_seed_checkpoints: List[Dict[str, Any]] = []
    ckpt_set = set(checkpoints)

    def snapshot(step_idx: int) -> None:
        nonlocal m0_full_np, m0_lin_np
        with torch.no_grad():
            # Full MLP outputs
            th1 = F.relu(torch.bmm(X_tr_b, W1) + b1)
            th2 = F.relu(torch.bmm(th1, W2) + b2)
            f_tr = torch.bmm(th2, W3) + b3
            F_full_tr = f0_all[:, :n_tr, :] + alpha * (f_tr - f0_all[:, :n_tr, :])

            uh1 = F.relu(torch.bmm(X_u_b, W1) + b1)
            uh2 = F.relu(torch.bmm(uh1, W2) + b2)
            f_u = torch.bmm(uh2, W3) + b3
            F_full_u = f0_all[:, n_tr:, :] + alpha * (f_u - f0_all[:, n_tr:, :])

            # Frozen Linearization outputs
            F_lin_all = f0_all.reshape(S, N_tot * k_cw) + alpha * torch.bmm(
                J0_all, dtheta_lin.unsqueeze(-1)
            ).squeeze(-1)
            F_lin_3d = F_lin_all.reshape(S, N_tot, k_cw)
            F_lin_tr = F_lin_3d[:, :n_tr, :]
            F_lin_u = F_lin_3d[:, n_tr:, :]

            full_tr_losses = [float(F.cross_entropy(F_full_tr[s], y_tr).item()) for s in range(S)]
            lin_tr_losses = [float(F.cross_entropy(F_lin_tr[s], y_tr).item()) for s in range(S)]

            full_tr_acc = (torch.argmax(F_full_tr, dim=2) == y_tr.unsqueeze(0)).to(torch.float64).mean(dim=1).cpu().numpy()
            lin_tr_acc = (torch.argmax(F_lin_tr, dim=2) == y_tr.unsqueeze(0)).to(torch.float64).mean(dim=1).cpu().numpy()

            y_u_t = torch.tensor(u_lbl_np, dtype=torch.long, device=device).unsqueeze(0)
            full_u_acc = (torch.argmax(F_full_u, dim=2) == y_u_t).to(torch.float64).mean(dim=1).cpu().numpy()
            lin_u_acc = (torch.argmax(F_lin_u, dim=2) == y_u_t).to(torch.float64).mean(dim=1).cpu().numpy()
            rag_s = full_u_acc - lin_u_acc

            F_full_u_np = F_full_u.detach().cpu().numpy()
            F_lin_u_np = F_lin_u.detach().cpu().numpy()
            m_full = compute_true_class_margins_np(F_full_u_np, u_lbl_np)  # (S, n_u)
            m_lin = compute_true_class_margins_np(F_lin_u_np, u_lbl_np)    # (S, n_u)
            if m0_full_np is None:
                m0_full_np = m_full.copy()
                m0_lin_np = m_lin.copy()
            dm_full = m_full - m0_full_np
            dm_lin = m_lin - m0_lin_np

            Kt_sc_t, Kt_full_t = compute_batched_full_and_scalar_ntk_f64(X_act_f64, W1, b1, W2, b2, W3, b3)
            Kt_sc_np = Kt_sc_t.detach().cpu().numpy()
            Kt_full_np = Kt_full_t.detach().cpu().numpy()

        seed_records: List[Dict[str, Any]] = []
        for s in range(S):
            sk_sc, dsh_sc, dresc_kt_sc, dresc_k0_sc = direct_matrix_scale_shape_rescale_np(Kt_sc_np[s], K0_sc_np[s])
            sk_fl, dsh_fl, dresc_kt_fl, dresc_k0_fl = direct_matrix_scale_shape_rescale_np(Kt_full_np[s], K0_full_np[s])
            i8_10 = evaluate_theorems_i8_to_i10_seed_np(
                K_t=Kt_sc_np[s],
                K_0=K0_sc_np[s],
                T_0=T0_seeds[s],
                E_0_c=E0_c_seeds[s],
                Y_T_c=Y_T_c_np,
                Y_U_c=Y_U_c_np,
                n_tr=n_tr,
            )
            seed_records.append(
                {
                    "seed_idx": s,
                    "full_train_loss": round(full_tr_losses[s], 6),
                    "lin_train_loss": round(lin_tr_losses[s], 6),
                    "full_train_acc": round(float(full_tr_acc[s]), 6),
                    "lin_train_acc": round(float(lin_tr_acc[s]), 6),
                    "full_unseen_acc": round(float(full_u_acc[s]), 6),
                    "lin_unseen_acc": round(float(lin_u_acc[s]), 6),
                    "RAG_alpha": round(float(rag_s[s]), 6),
                    "scalar_ntk_s_K": round(sk_sc, 6),
                    "scalar_ntk_D_shape": round(dsh_sc, 6),
                    "scalar_ntk_D_rescale_rel_Kt": round(dresc_kt_sc, 6),
                    "scalar_ntk_D_rescale_rel_K0": round(dresc_k0_sc, 6),
                    "full_output_ntk_s_K": round(sk_fl, 6),
                    "full_output_ntk_D_shape": round(dsh_fl, 6),
                    "full_output_ntk_D_rescale_rel_Kt": round(dresc_kt_fl, 6),
                    "full_output_ntk_D_rescale_rel_K0": round(dresc_k0_fl, 6),
                    **{k: round(float(v), 8) for k, v in i8_10.items()},
                    "full_margin_mean_all": round(float(np.mean(m_full[s])), 6),
                    "full_delta_margin_mean_all": round(float(np.mean(dm_full[s])), 6),
                    "full_delta_margin_ball_carry": (
                        round(float(np.mean(dm_full[s, carry_cls])), 6) if carry_cls else None
                    ),
                    "full_delta_margin_corner_carry": (
                        round(float(np.mean(dm_full[s, corner_carry_cls])), 6) if corner_carry_cls else None
                    ),
                    "full_delta_margin_no_carry": (
                        round(float(np.mean(dm_full[s, nocarry_cls])), 6) if nocarry_cls else None
                    ),
                    "lin_delta_margin_ball_carry": (
                        round(float(np.mean(dm_lin[s, carry_cls])), 6) if carry_cls else None
                    ),
                    "lin_delta_margin_no_carry": (
                        round(float(np.mean(dm_lin[s, nocarry_cls])), 6) if nocarry_cls else None
                    ),
                    "budget_full_eta_alpha_gT": round(float(bud_full_eta_a_gT[s]), 6),
                    "budget_full_eta0_gT": round(float(bud_full_eta0_gT[s]), 6),
                    "budget_lin_eta_alpha_gT": round(float(bud_lin_eta_a_gT[s]), 6),
                    "budget_lin_eta0_gT": round(float(bud_lin_eta0_gT[s]), 6),
                    "per_unseen_point_margins_full": [round(float(x), 5) for x in m_full[s].tolist()],
                    "per_unseen_point_delta_margins_full": [round(float(x), 5) for x in dm_full[s].tolist()],
                    "per_unseen_point_margins_lin": [round(float(x), 5) for x in m_lin[s].tolist()],
                }
            )

        def ms(key: str) -> Tuple[float, float]:
            vals = [sr[key] for sr in seed_records if sr[key] is not None]
            if not vals:
                return 0.0, 0.0
            arr = np.asarray(vals, dtype=np.float64)
            return round(float(np.mean(arr)), 6), round(float(np.std(arr)), 6)

        lbl = "final" if step_idx == total_steps else str(step_idx)
        agg_row: Dict[str, Any] = {"step": step_idx, "checkpoint_label": lbl}
        for mk in (
            "full_train_loss",
            "lin_train_loss",
            "full_train_acc",
            "lin_train_acc",
            "full_unseen_acc",
            "lin_unseen_acc",
            "RAG_alpha",
            "scalar_ntk_s_K",
            "scalar_ntk_D_shape",
            "scalar_ntk_D_rescale_rel_Kt",
            "full_output_ntk_s_K",
            "full_output_ntk_D_shape",
            "full_output_ntk_D_rescale_rel_Kt",
            "R_active_fro",
            "delta_Z_fro",
            "cos_repair",
            "error_drop_lhs",
            "alignment_term_2_inner_E0_dZ",
            "overshoot_penalty_dZ_sq",
            "gte_centered_t",
            "full_margin_mean_all",
            "full_delta_margin_mean_all",
            "full_delta_margin_ball_carry",
            "full_delta_margin_corner_carry",
            "full_delta_margin_no_carry",
            "lin_delta_margin_ball_carry",
            "lin_delta_margin_no_carry",
            "budget_full_eta_alpha_gT",
            "budget_full_eta0_gT",
            "budget_lin_eta_alpha_gT",
        ):
            m_v, s_v = ms(mk)
            agg_row[f"{mk}_mean"] = m_v
            agg_row[f"{mk}_std"] = s_v

        agg_row["per_unseen_class_mean_margin_t_full"] = [
            round(float(x), 5) for x in np.mean(m_full, axis=0).tolist()
        ]
        agg_row["per_unseen_class_mean_delta_margin_t_full"] = [
            round(float(x), 5) for x in np.mean(dm_full, axis=0).tolist()
        ]
        agg_row["per_unseen_class_mean_margin_t_lin"] = [
            round(float(x), 5) for x in np.mean(m_lin, axis=0).tolist()
        ]

        agg_checkpoints.append(agg_row)
        per_seed_checkpoints.append({"step": step_idx, "checkpoint_label": lbl, "seeds": seed_records})

    if 0 in ckpt_set:
        snapshot(0)

    for step in range(1, total_steps + 1):
        # 1. Full nonlinear MLP full-batch GD step
        for p_t in full_params:
            if p_t.grad is not None:
                p_t.grad.zero_()
        h1 = F.relu(torch.bmm(X_tr_b, W1) + b1)
        h2 = F.relu(torch.bmm(h1, W2) + b2)
        f_tr = torch.bmm(h2, W3) + b3
        F_full_tr = f0_all[:, :n_tr, :] + alpha * (f_tr - f0_all[:, :n_tr, :])

        with torch.no_grad():
            g_T_full = (torch.softmax(F_full_tr.detach(), dim=-1) - y_tr_oh) / float(n_tr)
            gT_full_norms = torch.linalg.norm(g_T_full.reshape(S, -1), dim=1).cpu().numpy()
            bud_full_eta_a_gT += eta_alpha * gT_full_norms
            bud_full_eta0_gT += eta_0 * gT_full_norms

        loss_full = F.cross_entropy(F_full_tr.reshape(-1, k_cw), y_tr_flat, reduction="sum") / float(n_tr)
        loss_full.backward()
        with torch.no_grad():
            for p_t in full_params:
                p_t -= eta_alpha * p_t.grad

            # 2. Frozen initial linearization full-batch GD step
            F_lin_tr = f0_all[:, :n_tr, :] + alpha * torch.bmm(
                J0_tr, dtheta_lin.unsqueeze(-1)
            ).reshape(S, n_tr, k_cw)
            g_T_lin = (torch.softmax(F_lin_tr, dim=-1) - y_tr_oh) / float(n_tr)
            gT_lin_norms = torch.linalg.norm(g_T_lin.reshape(S, -1), dim=1).cpu().numpy()
            bud_lin_eta_a_gT += eta_alpha * gT_lin_norms
            bud_lin_eta0_gT += eta_0 * gT_lin_norms

            grad_theta_lin = alpha * torch.bmm(
                J0_tr.transpose(1, 2), g_T_lin.reshape(S, n_tr * k_cw, 1)
            ).squeeze(-1)
            dtheta_lin -= eta_alpha * grad_theta_lin

        if step in ckpt_set:
            snapshot(step)

    fin = agg_checkpoints[-1]
    summary_alpha = {
        "alpha": alpha,
        "eta_alpha": eta_alpha,
        "final_full_train_acc_mean": fin["full_train_acc_mean"],
        "final_lin_train_acc_mean": fin["lin_train_acc_mean"],
        "final_full_unseen_acc_mean": fin["full_unseen_acc_mean"],
        "final_full_unseen_acc_std": fin["full_unseen_acc_std"],
        "final_lin_unseen_acc_mean": fin["lin_unseen_acc_mean"],
        "final_lin_unseen_acc_std": fin["lin_unseen_acc_std"],
        "final_RAG_alpha_mean": fin["RAG_alpha_mean"],
        "final_RAG_alpha_std": fin["RAG_alpha_std"],
        "final_scalar_s_K_mean": fin["scalar_ntk_s_K_mean"],
        "final_scalar_D_shape_mean": fin["scalar_ntk_D_shape_mean"],
        "final_full_output_D_shape_mean": fin["full_output_ntk_D_shape_mean"],
        "final_cos_repair_mean": fin["cos_repair_mean"],
        "final_gte_centered_mean": fin["gte_centered_t_mean"],
        "final_full_delta_margin_ball_carry_mean": fin["full_delta_margin_ball_carry_mean"],
        "final_full_delta_margin_no_carry_mean": fin["full_delta_margin_no_carry_mean"],
        "final_budget_full_eta_alpha_gT_mean": fin["budget_full_eta_alpha_gT_mean"],
        "final_budget_full_eta0_gT_mean": fin["budget_full_eta0_gT_mean"],
    }

    return (
        {"summary": summary_alpha, "checkpoints": agg_checkpoints},
        {"alpha": alpha, "eta_alpha": eta_alpha, "per_seed_checkpoints": per_seed_checkpoints},
    )


def run_experiment(
    out_dir: str = DEFAULT_OUT_DIR,
    num_seeds: int = 8,
    hidden_dim: int = 128,
    total_steps: int = 1000,
    eta_0: float = 0.05,
    seed: int = 20261210,
) -> Dict[str, Any]:
    t0 = time.time()
    out_path = pathlib.Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    audit_checks = verify_paired_lazy_rich_self_audit(device=device)
    print(
        f"[NAC-03R] device={device} | self-audit PASS (full_ntk_err={audit_checks['full_output_ntk_vs_autograd_rel_err']:.2e}) "
        f"| seeds={num_seeds}, steps={total_steps}, eta_0={eta_0}"
    )

    ckpts = sorted(set([c for c in DEFAULT_CHECKPOINTS if c <= total_steps] + [0, total_steps]))
    channels_out: Dict[str, Any] = {}
    per_seed_full_dump: Dict[str, Any] = {}
    highlights: Dict[str, Any] = {}

    for n, d, k_cw in ((7, 2, 10), (5, 3, 10)):
        ch_key = f"C{n}_d{d}_K{k_cw}"
        ch_info, reps_act = build_channel_and_carry_partition(n=n, d=d, k_cw=k_cw)
        in_dim = ch_info["feat_dim"]

        # Shared 8-seed float64 initialization across all 3 representations & all alpha
        torch.manual_seed(seed + 101 * n + 37 * d)
        if device.type == "cuda":
            torch.cuda.manual_seed_all(seed + 101 * n + 37 * d)

        init_weights_f64 = (
            torch.randn((num_seeds, in_dim, hidden_dim), dtype=torch.float64, device=device) / math.sqrt(in_dim),
            torch.zeros((num_seeds, 1, hidden_dim), dtype=torch.float64, device=device),
            torch.randn((num_seeds, hidden_dim, hidden_dim), dtype=torch.float64, device=device) / math.sqrt(hidden_dim),
            torch.zeros((num_seeds, 1, hidden_dim), dtype=torch.float64, device=device),
            torch.randn((num_seeds, hidden_dim, k_cw), dtype=torch.float64, device=device) / math.sqrt(hidden_dim),
            torch.zeros((num_seeds, 1, k_cw), dtype=torch.float64, device=device),
        )

        rep_out: Dict[str, Any] = {}
        rep_seed_dump: Dict[str, Any] = {}
        ch_hl: Dict[str, Any] = {}

        for r_name, X_act_np in reps_act.items():
            X_act_f64 = torch.tensor(X_act_np, dtype=torch.float64, device=device)
            f0_all, J0_all = build_exact_autograd_full_jacobian_f64(X_act_f64, init_weights_f64)
            K0_sc_t, K0_full_t = compute_batched_full_and_scalar_ntk_f64(X_act_f64, *init_weights_f64)
            K0_sc_np = K0_sc_t.detach().cpu().numpy()
            K0_full_np = K0_full_t.detach().cpu().numpy()

            alpha_map: Dict[str, Any] = {}
            alpha_seed_map: Dict[str, Any] = {}
            alpha_summaries: List[Dict[str, Any]] = []

            for alpha in ALPHA_GRID:
                a_key = f"alpha_{alpha:g}"
                agg_res, seed_res = run_paired_alpha_condition(
                    X_act_f64=X_act_f64,
                    ch_info=ch_info,
                    init_weights_f64=init_weights_f64,
                    f0_all=f0_all,
                    J0_all=J0_all,
                    K0_sc_np=K0_sc_np,
                    K0_full_np=K0_full_np,
                    alpha=alpha,
                    eta_0=eta_0,
                    total_steps=total_steps,
                    checkpoints=ckpts,
                )
                alpha_map[a_key] = agg_res
                alpha_seed_map[a_key] = seed_res
                s_obj = agg_res["summary"]
                alpha_summaries.append(s_obj)
                print(
                    f"  [{ch_key} | {r_name:16s} | a={alpha:4.1f}] Full={s_obj['final_full_unseen_acc_mean']:.3f}, "
                    f"Lin={s_obj['final_lin_unseen_acc_mean']:.3f}, RAG={s_obj['final_RAG_alpha_mean']:+.3f} | "
                    f"D_shape={s_obj['final_scalar_D_shape_mean']:.4f}, cos_rep={s_obj['final_cos_repair_mean']:+.4f} | "
                    f"dm(carry/nocarry)={s_obj['final_full_delta_margin_ball_carry_mean']:+.2f}/{s_obj['final_full_delta_margin_no_carry_mean']:+.2f}"
                )

            rep_out[r_name] = {"alpha_continuum_summary": alpha_summaries, "by_alpha": alpha_map}
            rep_seed_dump[r_name] = alpha_seed_map
            ch_hl[r_name] = alpha_summaries

        channels_out[ch_key] = {
            "channel_spec": {
                "n": n,
                "d": d,
                "num_classes": k_cw,
                "n_train": ch_info["n_train"],
                "n_unseen": ch_info["n_unseen"],
                "repC_ball_carry_classes": ch_info["repC_ball_carry_classes"],
                "repC_test_corner_carry_classes": ch_info["repC_test_corner_carry_classes"],
                "repC_no_carry_classes": ch_info["repC_no_carry_classes"],
            },
            "representations": rep_out,
        }
        per_seed_full_dump[ch_key] = rep_seed_dump
        highlights[ch_key] = ch_hl

    seed_dest = out_path / "nac03r_per_seed_trajectories.json"
    seed_dest.write_text(
        json.dumps(
            {
                "experiment_id": "NAC03R_PER_SEED_TRAJECTORIES",
                "seed": seed,
                "num_seeds": num_seeds,
                "alpha_grid": list(ALPHA_GRID),
                "checkpoints": ckpts,
                "channels": per_seed_full_dump,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    payload = {
        "experiment_id": "NAC03R_MATCHED_SAME_INIT_LAZY_RICH_CONTINUUM",
        "device": str(device),
        "t4_cusolver_cpu_fallback_installed": True,
        "self_audit_checks": audit_checks,
        "config": {
            "num_seeds": num_seeds,
            "hidden_dim": hidden_dim,
            "total_steps": total_steps,
            "eta_0": eta_0,
            "alpha_grid": list(ALPHA_GRID),
            "checkpoints": ckpts,
            "optimizer": "full_batch_gd_eta_0_over_alpha_sq",
            "per_seed_trajectory_file": str(seed_dest.name),
            "seed": seed,
        },
        "total_elapsed_sec": round(time.time() - t0, 3),
        "highlights": highlights,
        "channels": channels_out,
    }

    dest = out_path / "nac03r_matched_lazy_rich.json"
    dest.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[NAC-03R] Completed in {payload['total_elapsed_sec']}s -> saved {dest} & {seed_dest}")
    return payload


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Project JANUS Sprint 03 Wave 2 - NAC-03R Matched Lazy-Rich")
    parser.add_argument("--out-dir", type=str, default=DEFAULT_OUT_DIR)
    parser.add_argument("--num-seeds", type=int, default=8)
    parser.add_argument("--hidden-dim", type=int, default=128)
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--eta-0", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=20261210)
    args, _ = parser.parse_known_args(argv)
    return args


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    run_experiment(
        out_dir=args.out_dir,
        num_seeds=args.num_seeds,
        hidden_dim=args.hidden_dim,
        total_steps=args.steps,
        eta_0=args.eta_0,
        seed=args.seed,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
