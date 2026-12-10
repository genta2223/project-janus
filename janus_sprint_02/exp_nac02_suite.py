#!/usr/bin/env python3
"""Project JANUS Sprint 02 - Track I Suite (`exp_nac02_suite.py`): NAC-02 Priority S, A & B.

Implements all 5 experiments on Neural Accessible Information Capacity & 4-Block NTK Transport:
  1. I02-T (Theorem I1 — Exact 8-Point Transport vs Isolated Kernel Counterexample):
     Verifies two 8x8 PSD kernels K_trans and K_iso (conjugate by an intra-class permutation P)
     with IDENTICAL eigenvalues {1.9^(4), 0.1^(4)} and IDENTICAL KTA = 1.9 / sqrt(14.48) = 0.499309,
     yet Generalization Transport Error GTE separates as 0.01 vs 1.00 and Kernel Coverage Gap KCG
     separates as 0.19 vs 1.00.
  2. I02-A (4-Block Fixed-NTK Dissection of Sprint 01's 5 Representations):
     Across C_5^{\\boxtimes 2}, C_5^{\\boxtimes 3}, C_7^{\\boxtimes 2} and all 5 bijective representations
     (Rep_A_onehot, Rep_A_sincos, Rep_B_perm, Rep_B_GL, Rep_C_aligned), computes exact 4-block
     initial NTK (K_TT, K_UT, K_TU, K_UU) metrics (KTA, CKTA, GTE, KCG, Noise-Orbit Coherence NOC)
     and compares unseen-corner accuracy across:
       (i) Fixed Initial NTK Kernel Regression, (ii) Frozen Random-Feature Linear Readout,
       and (iii) Full End-to-End 3-Layer MLP Training.
  3. I02-B (10,000-Bijection GPU Sweep — Intentional Decoupling of KTA vs Generalization):
     Evaluates 10,000 verified bijections on C_5^{\\boxtimes 2} and C_7^{\\boxtimes 2} via batched
     analytic 3-layer ReLU NTK on GPU (stratified across torus perturbations, axis-factored product
     permutations, 1D fiber-clustered Rep-C-like maps, and uniform permutations), computing full
     correlations and verifying extreme matched-KTA pairs with 32-seed full MLP training.
  4. I02-C (Gradual Destruction of Noise Geometry — Transposition Sweep):
     Applies s in {0, 1, 2, 5, 10, 20, 50, 100} random transpositions to Rep_A_onehot and
     Rep_A_sincos across 48 trajectories, tracking confusion-edge Neighborhood Preservation Rate
     E(pi) alongside KTA, CKTA, KCG, GTE, NOC, NTK accuracy, and full MLP accuracy.
  5. I02-D (3-Axis Seed Variance Decomposition, Anti-Generalization Audit & Sample Complexity m_95):
     Separates representation_seed (32) x split_seed (8) x init_seed (4) = 1,024 runs per channel
     on Rep_B_perm to determine whether below-chance (< 1/K) accuracy persists in grand-mean
     expectation across independent bijections, and measures within-ball sample complexity m_95
     across observed ball sizes m in {1, ..., 2^d - 1}.

Strict compliance: zero `assert` statements; `parse_known_args()` for Colab compatibility.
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
# === T4_CUSOLVER_CPU_FALLBACK ===
import torch as _torch_patch
_orig_solve = _torch_patch.linalg.solve
def _safe_solve(A, B, *args, **kwargs):
    if A.is_cuda or B.is_cuda:
        dev = A.device
        return _orig_solve(A.cpu(), B.cpu(), *args, **kwargs).to(dev)
    return _orig_solve(A, B, *args, **kwargs)
_torch_patch.linalg.solve = _safe_solve
import torch.nn.functional as F

DEFAULT_OUT_DIR = "/content/drive/MyDrive/project_janus/sprint_02/results"


def require(cond: bool, msg: str) -> None:
    if not cond:
        raise RuntimeError(f"[NAC-02 CHECK FAILED] {msg}")


# ============================================================================
# Shared Zero-Error Channel & Representation Builders (Exact Parity with NAC-01)
# ============================================================================
def find_maximum_codebook_bitmask(n: int, d: int, target_k: int) -> List[Tuple[int, ...]]:
    coords = list(itertools.product(range(n), repeat=d))
    num_v = len(coords)
    closed_masks = [0] * num_v
    for u, cu in enumerate(coords):
        m = 0
        for v, cv in enumerate(coords):
            if all(((a - b) % n) in (0, 1, n - 1) for a, b in zip(cu, cv)):
                m |= 1 << v
        closed_masks[u] = m

    if n == 5 and d == 2 and target_k == 5:
        return [(a, (2 * a) % 5) for a in range(5)]

    order = sorted(
        range(num_v),
        key=lambda idx: sum((k + 2) * coords[idx][k] for k in range(d)) % (n + 2),
    )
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
    require(ok and len(sol) == 1, f"Failed to construct codebook of size {target_k} in C_{n}^{d}")
    mask = sol[0]
    return [coords[v] for v in range(num_v) if (mask >> v) & 1]


def build_zero_error_channel(n: int, d: int, num_codewords: int) -> Dict[str, Any]:
    all_states = list(itertools.product(range(n), repeat=d))
    state_to_id = {s: idx for idx, s in enumerate(all_states)}
    num_states = len(all_states)

    # Precompute undirected strong-product confusion edges on Z_n^d for E(pi) neighborhood preservation
    edges: List[Tuple[int, int]] = []
    adj_set_mat = np.zeros((num_states, num_states), dtype=np.bool_)
    for u, cu in enumerate(all_states):
        for v in range(u + 1, num_states):
            cv = all_states[v]
            if all(((a - b) % n) in (0, 1, n - 1) for a, b in zip(cu, cv)):
                edges.append((u, v))
                adj_set_mat[u, v] = True
                adj_set_mat[v, u] = True

    codewords = find_maximum_codebook_bitmask(n, d, num_codewords)
    noise_offsets = list(itertools.product((0, 1), repeat=d))
    ball_size = len(noise_offsets)

    owner_of_state = [-1] * num_states
    offset_idx_of_state = [-1] * num_states
    balls: List[List[int]] = []

    for m_idx, cw in enumerate(codewords):
        ball_ids: List[int] = []
        for off_idx, eps in enumerate(noise_offsets):
            y = tuple((cw[i] + eps[i]) % n for i in range(d))
            sid = state_to_id[y]
            require(owner_of_state[sid] == -1, "Zero-error disjointness violated")
            owner_of_state[sid] = m_idx
            offset_idx_of_state[sid] = off_idx
            ball_ids.append(sid)
        balls.append(ball_ids)

    active_state_ids = [sid for sid, m in enumerate(owner_of_state) if m >= 0]
    active_labels = [owner_of_state[sid] for sid in active_state_ids]
    active_offset_idx = [offset_idx_of_state[sid] for sid in active_state_ids]

    return {
        "name": f"C_{n}^{{\\boxtimes {d}}}",
        "n": n,
        "d": d,
        "num_total_states": num_states,
        "num_codewords": num_codewords,
        "ball_size": ball_size,
        "num_active_states": len(active_state_ids),
        "all_states": all_states,
        "edges": edges,
        "adj_mat": adj_set_mat,
        "codewords": codewords,
        "balls": balls,
        "active_state_ids": active_state_ids,
        "active_labels": active_labels,
        "active_offset_idx": active_offset_idx,
    }


def build_sprint01_five_representations(
    channel: Dict[str, Any], seed: int
) -> Dict[str, np.ndarray]:
    """Reproduce the exact 5 bijective feature maps Phi: Z_n^d -> R^{d*n} from Sprint 01 NAC-01."""
    n = channel["n"]
    d = channel["d"]
    num_states = channel["num_total_states"]
    all_states = channel["all_states"]
    balls = channel["balls"]
    feat_dim = d * n
    rng = np.random.default_rng(seed + 7919 * n + 131 * d)

    base_onehot = np.zeros((num_states, feat_dim), dtype=np.float32)
    for sid, coords in enumerate(all_states):
        for axis, val in enumerate(coords):
            base_onehot[sid, axis * n + val] = 1.0

    raw_sc = np.zeros((num_states, 2 * d), dtype=np.float64)
    for sid, coords in enumerate(all_states):
        for axis, val in enumerate(coords):
            ang = (2.0 * math.pi * val) / n
            raw_sc[sid, 2 * axis] = math.cos(ang)
            raw_sc[sid, 2 * axis + 1] = math.sin(ang)
    q_mat, _ = np.linalg.qr(rng.standard_normal((feat_dim, 2 * d)))
    rep_a_sincos = (raw_sc @ q_mat.T).astype(np.float32)

    perm_b = rng.permutation(num_states)
    rep_b_perm = base_onehot[perm_b]

    u_gl, _ = np.linalg.qr(rng.standard_normal((feat_dim, feat_dim)))
    v_gl, _ = np.linalg.qr(rng.standard_normal((feat_dim, feat_dim)))
    s_gl = np.linspace(0.6, 1.8, feat_dim)
    w_gl = (u_gl * s_gl) @ v_gl.T
    rep_b_gl = (base_onehot.astype(np.float64) @ w_gl.T).astype(np.float32)

    aligned_order = [-1] * num_states
    used_targets = set()
    cursor = 0
    for ball in balls:
        for sid in ball:
            aligned_order[sid] = cursor
            used_targets.add(cursor)
            cursor += 1
    for sid in range(num_states):
        if aligned_order[sid] == -1:
            while cursor in used_targets:
                cursor += 1
            aligned_order[sid] = cursor
            used_targets.add(cursor)
            cursor += 1
    rep_c_aligned = base_onehot[np.array(aligned_order, dtype=np.int64)]

    return {
        "Rep_A_onehot": base_onehot,
        "Rep_A_sincos": rep_a_sincos,
        "Rep_B_perm": rep_b_perm,
        "Rep_B_GL": rep_b_gl,
        "Rep_C_aligned": rep_c_aligned,
    }


# ============================================================================
# Unified 4-Block Kernel Diagnostics: KTA, CKTA, GTE, KCG, NOC, Kernel Acc
# ============================================================================
def compute_four_block_kernel_diagnostics(
    K_np: np.ndarray,
    labels_np: np.ndarray,
    train_idx: np.ndarray,
    unseen_idx: np.ndarray,
    num_classes: int,
    ridge: float = 1e-8,
) -> Dict[str, float]:
    """Compute exact 4-block diagnostics on full Gram matrix K (N x N) split into (T, U).

    Target convention:
      For C = 2 binary counterexample, centered sign vector y in {+1, -1}^N has Y_target = y[:, None]
      and M_signed = y y^T (note: centered one-hot Y_c = Y_oh - 1/2 satisfies Y_c Y_c^T = 0.5 y y^T,
      so scale-invariant KTA(K, Y_c Y_c^T), CKTA, GTE, and KCG are 100% identical for C >= 2!).
      Specifically, let Y_c = Y_onehot - (1 / C) in R^{N x C}, and M_c = Y_c Y_c^T:
        - KTA_signed = <K, M_c>_F / (||K||_F * ||M_c||_F)
        - KTA_01     = <K, Y_oh Y_oh^T>_F / (||K||_F * ||Y_oh Y_oh^T||_F)
        - CKTA       = <H K H, H M_c H>_F / (||H K H||_F * ||H M_c H||_F)
        - GTE        = ||Y_{c,U} - K_UT (K_TT + ridge I)^{-1} Y_{c,T}||_F^2 / ||Y_{c,U}||_F^2
        - KCG        = Tr(K_UU - K_UT (K_TT + ridge I)^{-1} K_TU) / Tr(K_UU)
        - NOC        = Mean over u in U of [mean_{t in same-class T} K_cos(u, t) - mean_{t' in diff-class T} K_cos(u, t')]
    """
    n_tot = K_np.shape[0]
    Y_oh = np.eye(num_classes, dtype=np.float64)[labels_np]  # (N, C)
    Y_c = Y_oh - (1.0 / num_classes)  # zero-sum class simplex vectors
    M_01 = Y_oh @ Y_oh.T
    M_signed = Y_c @ Y_c.T

    H = np.eye(n_tot, dtype=np.float64) - (1.0 / n_tot)
    K_c = H @ K_np @ H
    Mc_c = H @ M_signed @ H

    norm_K = max(float(np.linalg.norm(K_np, ord="fro")), 1e-15)
    norm_M01 = max(float(np.linalg.norm(M_01, ord="fro")), 1e-15)
    norm_Ms = max(float(np.linalg.norm(M_signed, ord="fro")), 1e-15)
    norm_Kc = max(float(np.linalg.norm(K_c, ord="fro")), 1e-15)
    norm_Mcc = max(float(np.linalg.norm(Mc_c, ord="fro")), 1e-15)

    kta_signed = float(np.sum(K_np * M_signed) / (norm_K * norm_Ms))
    kta_01 = float(np.sum(K_np * M_01) / (norm_K * norm_M01))
    ckta = float(np.sum(K_c * Mc_c) / (norm_Kc * norm_Mcc))

    K_TT = K_np[np.ix_(train_idx, train_idx)]
    K_UT = K_np[np.ix_(unseen_idx, train_idx)]
    K_UU = K_np[np.ix_(unseen_idx, unseen_idx)]

    if ridge <= 0.0:
        K_TT_inv = np.linalg.pinv(K_TT, rcond=1e-12)
    else:
        K_TT_inv = np.linalg.solve(K_TT + ridge * np.eye(K_TT.shape[0]), np.eye(K_TT.shape[0]))

    Y_T = Y_c[train_idx]
    Y_U = Y_c[unseen_idx]
    Y_U_hat = K_UT @ (K_TT_inv @ Y_T)

    gte = float(
        np.sum((Y_U - Y_U_hat) ** 2) / max(float(np.sum(Y_U ** 2)), 1e-15)
    )
    explained_tr = float(np.trace(K_UT @ K_TT_inv @ K_UT.T))
    tr_uu = max(float(np.trace(K_UU)), 1e-15)
    kcg = float(np.clip(1.0 - (explained_tr / tr_uu), 0.0, 2.0))

    # Classification accuracy of fixed kernel regression on unseen U (strictly penalizing exact 0 ties!)
    row_norms = np.linalg.norm(Y_U_hat, axis=1)
    preds = np.argmax(Y_U_hat, axis=1)
    true_u = labels_np[unseen_idx]
    valid_pred = row_norms > 1e-11
    kr_acc = float(np.mean((preds == true_u) & valid_pred))

    # Noise-Orbit Coherence (NOC) on cosine-normalized kernel
    diag_sqrt = np.sqrt(np.clip(np.diag(K_np), 1e-15, None))
    K_cos = K_np / (diag_sqrt[:, None] * diag_sqrt[None, :])
    K_cos_UT = K_cos[np.ix_(unseen_idx, train_idx)]
    train_labels = labels_np[train_idx]
    noc_list: List[float] = []
    for row_i, c_lbl in enumerate(true_u):
        same_m = train_labels == c_lbl
        diff_m = ~same_m
        if same_m.any() and diff_m.any():
            noc_list.append(float(K_cos_UT[row_i, same_m].mean() - K_cos_UT[row_i, diff_m].mean()))
    noc = float(np.mean(noc_list)) if noc_list else 0.0

    return {
        "kta_signed": round(kta_signed, 6),
        "kta_01": round(kta_01, 6),
        "ckta": round(ckta, 6),
        "gte": round(gte, 6),
        "kcg": round(kcg, 6),
        "noc": round(noc, 6),
        "ntk_kernel_reg_unseen_acc": round(kr_acc, 6),
    }


def analytic_relu3_ntk_batched_gpu(X_batch: torch.Tensor) -> torch.Tensor:
    """Exact infinite-width Analytic NTK for a 3-layer ReLU MLP (2 hidden ReLU layers + linear readout).

    Input:
      X_batch : (B, N, D) float64 tensor on GPU.
    Returns:
      K_ntk   : (B, N, N) float64 PSD NTK Gram tensor on GPU.
    """
    in_dim = X_batch.shape[2]
    # Layer 0 pre-activation covariance: Sigma_0 = (X X^T) / D + 1.0
    sig0 = torch.bmm(X_batch, X_batch.transpose(1, 2)) / float(in_dim) + 1.0  # (B, N, N)

    def relu_cov_and_dot(sig: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        d_vec = torch.sqrt(torch.clamp(torch.diagonal(sig, dim1=1, dim2=2), min=1e-15))  # (B, N)
        denom = d_vec.unsqueeze(2) * d_vec.unsqueeze(1)  # (B, N, N)
        u = torch.clamp(sig / denom, -1.0 + 1e-14, 1.0 - 1e-14)
        # Enforce exact u = 1 on diagonal so acos(1) == 0 without 1e-7 sqrt slope error
        eye_mask = torch.eye(sig.shape[1], dtype=torch.bool, device=sig.device).unsqueeze(0)
        theta = torch.where(eye_mask, torch.zeros_like(u), torch.acos(u))
        sin_t = torch.where(eye_mask, torch.zeros_like(u), torch.sqrt(torch.clamp(1.0 - u * u, min=0.0)))
        # Dual ReLU activation covariance & derivative kernel (Jacot et al. 2018)
        cov_next = (denom * (sin_t + (math.pi - theta) * u)) / (2.0 * math.pi) + 1.0
        dot_sig = (math.pi - theta) / (2.0 * math.pi)
        return cov_next, dot_sig

    sig1, dot1 = relu_cov_and_dot(sig0)
    sig2, dot2 = relu_cov_and_dot(sig1)
    # 3-layer NTK recursion: Theta^{(1)} = Sigma^{(0)}; Theta^{(2)} = Theta^{(1)} * dot1 + Sigma^{(1)};
    # Theta^{(3)} = Theta^{(2)} * dot2 + Sigma^{(2)}
    theta1 = sig0
    theta2 = theta1 * dot1 + sig1
    theta3 = theta2 * dot2 + sig2
    return theta3


# ============================================================================
# 1. I02-T: Theorem I1 — Exact 8-Point Transport vs Isolated Counterexample
# ============================================================================
def run_i02_t_theorem_i1() -> Dict[str, Any]:
    """Verify exact 8-point counterexample:
    8 points = 4 in Class +1 (indices 0..3) and 4 in Class -1 (indices 4..7).
    Base per-class 4x4 block: B_0 = diag([[1, 0.9], [0.9, 1]], [[1, 0.9], [0.9, 1]]).
    Full 8x8 kernel K = diag(B_0, B_0).
      - Split 1 (Transport): Train T = [0, 2, 4, 6], Unseen U = [1, 3, 5, 7]
        (each unseen point is paired with correlation 0.9 to its training partner!).
      - Split 2 (Isolated) : Train T = [0, 1, 4, 5], Unseen U = [2, 3, 6, 7]
        (equivalently, intra-class permutation P swapping 1 <-> 2 and 5 <-> 6 on fixed T, U!).
    Both share:
      - Exact eigenvalues {1.9, 1.9, 1.9, 1.9, 0.1, 0.1, 0.1, 0.1}
      - Exact KTA(K, y y^T) = 1.9 / sqrt(14.48) = 0.49930892... (~0.4993)
    Yet separate cleanly on:
      - GTE : 0.010000 (Transport) vs 1.000000 (Isolated)
      - KCG : 0.190000 (Transport) vs 1.000000 (Isolated)
    """
    B_0 = np.array(
        [
            [1.0, 0.9, 0.0, 0.0],
            [0.9, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.9],
            [0.0, 0.0, 0.9, 1.0],
        ],
        dtype=np.float64,
    )
    K_iso = np.kron(np.eye(2, dtype=np.float64), B_0)

    # Permute indices (1 <-> 2) in class 0 and (5 <-> 6) in class 1 so fixed split T=[0,1,4,5], U=[2,3,6,7]
    # sees Transport vs Isolated as two 8x8 kernels on the EXACT SAME index split (T, U)!
    perm_within_class = [0, 2, 1, 3, 4, 6, 5, 7]
    K_trans = K_iso[np.ix_(perm_within_class, perm_within_class)]

    labels = np.array([0, 0, 0, 0, 1, 1, 1, 1], dtype=np.int64)
    train_idx = np.array([0, 1, 4, 5], dtype=np.int64)
    unseen_idx = np.array([2, 3, 6, 7], dtype=np.int64)

    eigs_trans = np.sort(np.linalg.eigvalsh(K_trans))
    eigs_iso = np.sort(np.linalg.eigvalsh(K_iso))
    eig_diff = float(np.max(np.abs(eigs_trans - eigs_iso)))
    require(eig_diff < 1e-14, f"Eigenvalues differed: {eig_diff}")

    d_trans = compute_four_block_kernel_diagnostics(
        K_trans, labels, train_idx, unseen_idx, num_classes=2, ridge=0.0
    )
    d_iso = compute_four_block_kernel_diagnostics(
        K_iso, labels, train_idx, unseen_idx, num_classes=2, ridge=0.0
    )

    require(abs(d_trans["kta_signed"] - d_iso["kta_signed"]) < 1e-12, "KTA mismatch in Theorem I1")
    require(abs(d_trans["kta_signed"] - 0.499309) < 1e-5, f"Unexpected KTA={d_trans['kta_signed']}")
    require(abs(d_trans["gte"] - 0.01) < 1e-12 and abs(d_iso["gte"] - 1.00) < 1e-12, "GTE != 0.01 vs 1.00")
    require(abs(d_trans["kcg"] - 0.19) < 1e-12 and abs(d_iso["kcg"] - 1.00) < 1e-12, "KCG != 0.19 vs 1.00")

    return {
        "sub_experiment": "I02-T_Theorem_I1_8Point_Transport_vs_Isolated_Counterexample",
        "verified": True,
        "eigenvalues_sorted": [round(float(x), 8) for x in eigs_trans.tolist()],
        "max_eigenvalue_difference": eig_diff,
        "transport_kernel": d_trans,
        "isolated_kernel": d_iso,
    }


# ============================================================================
# Shared Finite-Width MLP & Frozen Random-Feature Readout Evaluators on GPU
# ============================================================================
def evaluate_frozen_rf_and_full_mlp_gpu(
    X_act: torch.Tensor,
    y_act: torch.Tensor,
    train_idx: np.ndarray,
    unseen_idx: np.ndarray,
    num_classes: int,
    num_seeds: int = 32,
    hidden_dim: int = 128,
    steps: int = 1000,
    lr: float = 0.008,
    seed: int = 20261210,
) -> Dict[str, float]:
    """Compare (ii) Frozen 2-hidden-layer Random-Feature Ridge Readout vs (iii) Full End-to-End MLP."""
    device = X_act.device
    in_dim = X_act.shape[1]
    X_tr = X_act[train_idx]
    y_tr = y_act[train_idx]
    X_te = X_act[unseen_idx]
    y_te = y_act[unseen_idx]
    n_tr = X_tr.shape[0]
    n_te = X_te.shape[0]

    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)

    W1_init = torch.randn((num_seeds, in_dim, hidden_dim), device=device) / math.sqrt(in_dim)
    b1_init = torch.zeros((num_seeds, 1, hidden_dim), device=device)
    W2_init = torch.randn((num_seeds, hidden_dim, hidden_dim), device=device) / math.sqrt(hidden_dim)
    b2_init = torch.zeros((num_seeds, 1, hidden_dim), device=device)
    W3_init = torch.randn((num_seeds, hidden_dim, num_classes), device=device) / math.sqrt(hidden_dim)
    b3_init = torch.zeros((num_seeds, 1, num_classes), device=device)

    X_tr_b = X_tr.unsqueeze(0).expand(num_seeds, n_tr, in_dim)
    X_te_b = X_te.unsqueeze(0).expand(num_seeds, n_te, in_dim)

    # (ii) Frozen Random-Feature Linear Readout via closed-form ridge regression in float64
    with torch.no_grad():
        h1_tr = F.relu(torch.bmm(X_tr_b, W1_init) + b1_init)
        h2_tr = F.relu(torch.bmm(h1_tr, W2_init) + b2_init).to(torch.float64)  # (S, N_tr, H)
        ones_tr = torch.ones((num_seeds, n_tr, 1), dtype=torch.float64, device=device)
        phi_tr = torch.cat([h2_tr, ones_tr], dim=2)  # (S, N_tr, H+1)

        h1_te = F.relu(torch.bmm(X_te_b, W1_init) + b1_init)
        h2_te = F.relu(torch.bmm(h1_te, W2_init) + b2_init).to(torch.float64)
        ones_te = torch.ones((num_seeds, n_te, 1), dtype=torch.float64, device=device)
        phi_te = torch.cat([h2_te, ones_te], dim=2)

        Y_tr_oh = F.one_hot(y_tr, num_classes=num_classes).to(torch.float64).unsqueeze(0).expand(num_seeds, n_tr, num_classes)
        gram_rf = torch.bmm(phi_tr.transpose(1, 2), phi_tr) + 1e-4 * torch.eye(
            hidden_dim + 1, dtype=torch.float64, device=device
        ).unsqueeze(0)
        rhs_rf = torch.bmm(phi_tr.transpose(1, 2), Y_tr_oh)
        w_readout = torch.linalg.solve(gram_rf.cpu(), rhs_rf.cpu()).to(gram_rf.device)
        preds_rf = torch.argmax(torch.bmm(phi_te, w_readout), dim=2)
        rf_acc_seeds = (preds_rf == y_te.unsqueeze(0)).float().mean(dim=1)

    # (iii) Full End-to-End 3-layer MLP Adam training
    W1 = W1_init.clone().requires_grad_(True)
    b1 = b1_init.clone().requires_grad_(True)
    W2 = W2_init.clone().requires_grad_(True)
    b2 = b2_init.clone().requires_grad_(True)
    W3 = W3_init.clone().requires_grad_(True)
    b3 = b3_init.clone().requires_grad_(True)
    opt = torch.optim.Adam([W1, b1, W2, b2, W3, b3], lr=lr)
    y_tr_flat = y_tr.unsqueeze(0).expand(num_seeds, n_tr).reshape(-1)

    for _ in range(steps):
        opt.zero_grad()
        h1 = F.relu(torch.bmm(X_tr_b, W1) + b1)
        h2 = F.relu(torch.bmm(h1, W2) + b2)
        logits = torch.bmm(h2, W3) + b3
        loss = F.cross_entropy(logits.reshape(-1, num_classes), y_tr_flat, reduction="sum") / n_tr
        loss.backward()
        opt.step()

    with torch.no_grad():
        eh1 = F.relu(torch.bmm(X_te_b, W1) + b1)
        eh2 = F.relu(torch.bmm(eh1, W2) + b2)
        e_logits = torch.bmm(eh2, W3) + b3
        mlp_acc_seeds = (torch.argmax(e_logits, dim=2) == y_te.unsqueeze(0)).float().mean(dim=1)

        th1 = F.relu(torch.bmm(X_tr_b, W1) + b1)
        th2 = F.relu(torch.bmm(th1, W2) + b2)
        t_logits = torch.bmm(th2, W3) + b3
        mlp_train_acc = float((torch.argmax(t_logits, dim=2) == y_tr.unsqueeze(0)).float().mean().item())

    return {
        "frozen_rf_unseen_acc_mean": round(float(rf_acc_seeds.mean().item()), 6),
        "frozen_rf_unseen_acc_std": round(float(rf_acc_seeds.std().item()), 6),
        "full_mlp_train_acc_mean": round(mlp_train_acc, 6),
        "full_mlp_unseen_acc_mean": round(float(mlp_acc_seeds.mean().item()), 6),
        "full_mlp_unseen_acc_std": round(float(mlp_acc_seeds.std().item()), 6),
    }


# ============================================================================
# 2. I02-A: 4-Block Fixed-NTK Dissection on Sprint 01's 5 Representations
# ============================================================================
def run_i02_a_five_rep_dissection(device: torch.device, seed: int) -> Dict[str, Any]:
    t0 = time.time()
    channels_cfg = [(5, 2, 5), (5, 3, 10), (7, 2, 10)]
    out_channels: Dict[str, Any] = {}

    for n, d, k_cw in channels_cfg:
        ch = build_zero_error_channel(n, d, k_cw)
        reps = build_sprint01_five_representations(ch, seed=seed)

        act_ids = ch["active_state_ids"]
        labels_np = np.array(ch["active_labels"], dtype=np.int64)
        offsets_np = np.array(ch["active_offset_idx"], dtype=np.int64)
        heldout_corner = ch["ball_size"] - 1
        train_idx = np.flatnonzero(offsets_np != heldout_corner)
        unseen_idx = np.flatnonzero(offsets_np == heldout_corner)
        y_act_t = torch.tensor(labels_np, dtype=torch.long, device=device)

        rep_table: Dict[str, Any] = {}
        for r_i, (r_name, feat_all_np) in enumerate(reps.items()):
            X_act_np = feat_all_np[act_ids]
            X_act_64 = torch.tensor(X_act_np, dtype=torch.float64, device=device).unsqueeze(0)
            K_ntk_np = analytic_relu3_ntk_batched_gpu(X_act_64)[0].detach().cpu().numpy()

            diag_4blk = compute_four_block_kernel_diagnostics(
                K_ntk_np, labels_np, train_idx, unseen_idx, num_classes=k_cw, ridge=1e-7
            )
            X_act_32 = torch.tensor(X_act_np, dtype=torch.float32, device=device)
            mlp_cmp = evaluate_frozen_rf_and_full_mlp_gpu(
                X_act=X_act_32,
                y_act=y_act_t,
                train_idx=train_idx,
                unseen_idx=unseen_idx,
                num_classes=k_cw,
                num_seeds=32,
                hidden_dim=128,
                steps=1000,
                lr=0.008,
                seed=seed + 2000 + 37 * r_i,
            )
            rep_table[r_name] = {
                **diag_4blk,
                **mlp_cmp,
            }

        out_channels[f"C{n}_d{d}_K{k_cw}"] = {
            "num_active_states": ch["num_active_states"],
            "num_train_states": int(train_idx.size),
            "num_unseen_states": int(unseen_idx.size),
            "representations": rep_table,
        }

    return {
        "sub_experiment": "I02-A_Four_Block_NTK_Dissection_Across_5_Representations",
        "elapsed_sec": round(time.time() - t0, 3),
        "channels": out_channels,
    }


# ============================================================================
# 3. I02-B: 10,000-Bijection GPU Sweep Decoupling KTA vs Generalization
# ============================================================================
def generate_stratified_10k_bijections(
    channel: Dict[str, Any], num_total: int, seed: int
) -> Tuple[np.ndarray, List[str]]:
    """Generate `num_total` (10,000) strictly verified bijections pi in S_{n^d} across 4 structural families:
      - 25% `torus_swap_walk`   : 1..25 random transpositions from native cyclic coordinates
      - 25% `axis_factored`     : Cartesian product permutations (pi_0 x pi_1) in S_n x S_n + cyclic shifts
      - 25% `lex_fiber_aligned` : Rep-C-like 1D ball-contiguous base-n fiber packings (high KTA, carry-broken!)
      - 25% `uniform_random`    : Haar uniform permutations in S_{n^d}
    """
    rng = np.random.default_rng(seed + 9001 * channel["n"])
    n = channel["n"]
    d = channel["d"]
    require(d == 2, "I02-B stratified generator targets 2D strong powers C_5^2 and C_7^2")
    num_states = channel["num_total_states"]
    balls = channel["balls"]

    perms = np.empty((num_total, num_states), dtype=np.int64)
    families: List[str] = []
    q1 = num_total // 4
    q2 = 2 * q1
    q3 = 3 * q1

    base_id = np.arange(num_states, dtype=np.int64)

    # Family 1: torus_swap_walk
    for idx in range(0, q1):
        p = base_id.copy()
        n_sw = int(rng.integers(1, max(2, num_states // 2)))
        for _ in range(n_sw):
            i, j = rng.choice(num_states, size=2, replace=False)
            p[i], p[j] = p[j], p[i]
        perms[idx] = p
        families.append("torus_swap_walk")

    # Family 2: axis_factored (pi_0 x pi_1) preserving Cartesian product structure while breaking cyclic distance
    for idx in range(q1, q2):
        p0 = rng.permutation(n)
        p1 = rng.permutation(n)
        p = np.empty((num_states,), dtype=np.int64)
        for s_id, (c0, c1) in enumerate(channel["all_states"]):
            p[s_id] = int(p0[c0]) * n + int(p1[c1])
        # Optionally add 0..3 random swaps so the cloud has continuous density
        extra_sw = int(rng.integers(0, 4))
        for _ in range(extra_sw):
            i, j = rng.choice(num_states, size=2, replace=False)
            p[i], p[j] = p[j], p[i]
        perms[idx] = p
        families.append("axis_factored")

    # Family 3: lex_fiber_aligned (Rep-C family: permute ball order, intra-ball order, and row/col base-n labels)
    inactive_ids = [
        s for s in range(num_states) if s not in set(channel["active_state_ids"])
    ]
    for idx in range(q2, q3):
        ball_order = rng.permutation(len(balls))
        row_perm = rng.permutation(n)
        col_perm = rng.permutation(n)
        cursor_targets: List[int] = []
        for r_val in row_perm:
            for c_val in col_perm:
                cursor_targets.append(int(r_val) * n + int(c_val))

        p = np.full((num_states,), -1, dtype=np.int64)
        cur = 0
        for b_i in ball_order:
            b_states = list(balls[int(b_i)])
            # Keep held-out corner last half the time, shuffle intra-ball order half the time
            if idx % 2 == 0:
                intra = list(rng.permutation(len(b_states) - 1)) + [len(b_states) - 1]
            else:
                intra = list(rng.permutation(len(b_states)))
            for pos in intra:
                p[b_states[pos]] = cursor_targets[cur]
                cur += 1
        for s_inact in inactive_ids:
            p[s_inact] = cursor_targets[cur]
            cur += 1
        perms[idx] = p
        families.append("lex_fiber_aligned")

    # Family 4: uniform_random
    for idx in range(q3, num_total):
        perms[idx] = rng.permutation(num_states)
        families.append("uniform_random")

    # Verify every row is a valid bijection of 0..num_states-1
    sorted_p = np.sort(perms, axis=1)
    require(bool(np.all(sorted_p == base_id[None, :])), "Non-bijective row generated in I02-B!")
    return perms, families


def batched_ntk_metrics_for_bijections_gpu(
    perms_np: np.ndarray,
    base_onehot_np: np.ndarray,
    act_ids: Sequence[int],
    labels_np: np.ndarray,
    train_idx: np.ndarray,
    unseen_idx: np.ndarray,
    num_classes: int,
    device: torch.device,
    chunk_size: int = 1000,
) -> Dict[str, np.ndarray]:
    """Evaluate exact analytic 3-layer ReLU NTK metrics + unseen kernel-regression accuracy for 10,000 bijections."""
    n_bij = perms_np.shape[0]
    n_act = len(act_ids)
    feat_dim = base_onehot_np.shape[1]

    base_oh_t = torch.tensor(base_onehot_np, dtype=torch.float64, device=device)  # (S_tot, D)
    act_ids_np = np.array(act_ids, dtype=np.int64)

    Y_oh = np.eye(num_classes, dtype=np.float64)[labels_np]
    Y_c = Y_oh - (1.0 / num_classes)
    M_c = torch.tensor(Y_c @ Y_c.T, dtype=torch.float64, device=device)  # (N, N)
    H = torch.eye(n_act, dtype=torch.float64, device=device) - (1.0 / n_act)
    Mc_c = H @ M_c @ H
    norm_Mc = float(torch.linalg.matrix_norm(M_c, ord="fro").item())
    norm_Mcc = float(torch.linalg.matrix_norm(Mc_c, ord="fro").item())

    tr_t = torch.tensor(train_idx, dtype=torch.long, device=device)
    un_t = torch.tensor(unseen_idx, dtype=torch.long, device=device)
    Y_T_t = torch.tensor(Y_c[train_idx], dtype=torch.float64, device=device)  # (N_T, C)
    Y_U_t = torch.tensor(Y_c[unseen_idx], dtype=torch.float64, device=device)  # (N_U, C)
    true_u_t = torch.tensor(labels_np[unseen_idx], dtype=torch.long, device=device)
    y_u_sq_sum = float(torch.sum(Y_U_t * Y_U_t).item())
    eye_tr = torch.eye(len(train_idx), dtype=torch.float64, device=device).unsqueeze(0)

    kta_arr = np.empty((n_bij,), dtype=np.float64)
    ckta_arr = np.empty((n_bij,), dtype=np.float64)
    gte_arr = np.empty((n_bij,), dtype=np.float64)
    kcg_arr = np.empty((n_bij,), dtype=np.float64)
    acc_arr = np.empty((n_bij,), dtype=np.float64)

    for start in range(0, n_bij, chunk_size):
        end = min(start + chunk_size, n_bij)
        b_cnt = end - start
        p_act = torch.tensor(perms_np[start:end][:, act_ids_np], dtype=torch.long, device=device)  # (B, N_act)
        X_b = base_oh_t[p_act]  # (B, N_act, D)
        require(X_b.shape == (b_cnt, n_act, feat_dim), "Batched bijection feature shape mismatch")

        K_b = analytic_relu3_ntk_batched_gpu(X_b)  # (B, N_act, N_act)
        norm_Kb = torch.linalg.matrix_norm(K_b, ord="fro")
        kta_b = torch.sum(K_b * M_c.unsqueeze(0), dim=(1, 2)) / (norm_Kb * norm_Mc)

        Kc_b = torch.bmm(torch.bmm(H.unsqueeze(0).expand(b_cnt, -1, -1), K_b), H.unsqueeze(0).expand(b_cnt, -1, -1))
        norm_Kcb = torch.linalg.matrix_norm(Kc_b, ord="fro")
        ckta_b = torch.sum(Kc_b * Mc_c.unsqueeze(0), dim=(1, 2)) / (norm_Kcb * norm_Mcc)

        K_TT = K_b[:, tr_t, :][:, :, tr_t]  # (B, N_T, N_T)
        K_UT = K_b[:, un_t, :][:, :, tr_t]  # (B, N_U, N_T)
        K_UU = K_b[:, un_t, :][:, :, un_t]  # (B, N_U, N_U)

        # Solve (K_TT + 1e-7 I) X = [Y_T, K_TU]
        reg_KTT = K_TT + 1e-7 * eye_tr
        alpha_Y = torch.linalg.solve(reg_KTT, Y_T_t.unsqueeze(0).expand(b_cnt, -1, -1))  # (B, N_T, C)
        Y_U_hat = torch.bmm(K_UT, alpha_Y)  # (B, N_U, C)

        gte_b = torch.sum((Y_U_t.unsqueeze(0) - Y_U_hat) ** 2, dim=(1, 2)) / y_u_sq_sum
        sol_KTU = torch.linalg.solve(reg_KTT, K_UT.transpose(1, 2))  # (B, N_T, N_U)
        proj_UU = torch.bmm(K_UT, sol_KTU)
        tr_proj = torch.diagonal(proj_UU, dim1=1, dim2=2).sum(dim=1)
        tr_uu = torch.diagonal(K_UU, dim1=1, dim2=2).sum(dim=1)
        kcg_b = torch.clamp(1.0 - tr_proj / torch.clamp(tr_uu, min=1e-15), 0.0, 2.0)

        preds_u = torch.argmax(Y_U_hat, dim=2)
        acc_b = (preds_u == true_u_t.unsqueeze(0)).to(torch.float64).mean(dim=1)

        kta_arr[start:end] = kta_b.detach().cpu().numpy()
        ckta_arr[start:end] = ckta_b.detach().cpu().numpy()
        gte_arr[start:end] = gte_b.detach().cpu().numpy()
        kcg_arr[start:end] = kcg_b.detach().cpu().numpy()
        acc_arr[start:end] = acc_b.detach().cpu().numpy()

    return {
        "kta": kta_arr,
        "ckta": ckta_arr,
        "gte": gte_arr,
        "kcg": kcg_arr,
        "ntk_unseen_acc": acc_arr,
    }


def pearson_corr_np(a: np.ndarray, b: np.ndarray) -> float:
    if a.std() < 1e-14 or b.std() < 1e-14:
        return 0.0
    return float(np.corrcoef(a, b)[0, 1])


def run_i02_b_10k_bijection_sweep(
    device: torch.device, num_bijections: int = 10000, seed: int = 20261210
) -> Dict[str, Any]:
    t0 = time.time()
    out_by_graph: Dict[str, Any] = {}

    for n, d, k_cw in ((5, 2, 5), (7, 2, 10)):
        ch = build_zero_error_channel(n, d, k_cw)
        feat_dim = d * n
        base_onehot = np.zeros((ch["num_total_states"], feat_dim), dtype=np.float32)
        for sid, coords in enumerate(ch["all_states"]):
            for axis, val in enumerate(coords):
                base_onehot[sid, axis * n + val] = 1.0

        act_ids = ch["active_state_ids"]
        labels_np = np.array(ch["active_labels"], dtype=np.int64)
        offsets_np = np.array(ch["active_offset_idx"], dtype=np.int64)
        heldout_corner = ch["ball_size"] - 1
        train_idx = np.flatnonzero(offsets_np != heldout_corner)
        unseen_idx = np.flatnonzero(offsets_np == heldout_corner)

        perms_np, families = generate_stratified_10k_bijections(ch, num_bijections, seed=seed)
        metrics = batched_ntk_metrics_for_bijections_gpu(
            perms_np=perms_np,
            base_onehot_np=base_onehot,
            act_ids=act_ids,
            labels_np=labels_np,
            train_idx=train_idx,
            unseen_idx=unseen_idx,
            num_classes=k_cw,
            device=device,
            chunk_size=1000,
        )

        ckta = metrics["ckta"]
        gte = metrics["gte"]
        kcg = metrics["kcg"]
        acc = metrics["ntk_unseen_acc"]

        # Find extreme matched-CKTA decoupling pair in the top 25% CKTA quartile:
        # High CKTA + High Gen (acc == 1.0) vs High CKTA + Low Gen (minimal acc) with |Delta CKTA| <= 0.015
        q75_ckta = float(np.quantile(ckta, 0.75))
        high_ckta_idx = np.flatnonzero(ckta >= q75_ckta)
        high_gen_pool = high_ckta_idx[acc[high_ckta_idx] >= 0.90]
        low_gen_pool = high_ckta_idx[acc[high_ckta_idx] <= 0.50]

        best_pair: Optional[Tuple[int, int]] = None
        best_gap = -1.0
        if high_gen_pool.size > 0 and low_gen_pool.size > 0:
            for hi_i in high_gen_pool[:300]:
                diffs = np.abs(ckta[low_gen_pool] - ckta[hi_i])
                close_mask = diffs <= 0.015
                if close_mask.any():
                    cand_lows = low_gen_pool[close_mask]
                    lo_i = int(cand_lows[np.argmin(acc[cand_lows])])
                    gap = float(acc[hi_i] - acc[lo_i])
                    if gap > best_gap:
                        best_gap = gap
                        best_pair = (int(hi_i), lo_i)

        if best_pair is None:
            hi_fb = int(high_ckta_idx[np.argmax(acc[high_ckta_idx])])
            lo_fb = int(high_ckta_idx[np.argmin(acc[high_ckta_idx])])
            best_pair = (hi_fb, lo_fb)

        idx_hi, idx_lo = best_pair
        y_act_t = torch.tensor(labels_np, dtype=torch.long, device=device)

        # Confirm both members of the extreme matched-CKTA pair with 32-seed full MLP training!
        X_hi_32 = torch.tensor(base_onehot[perms_np[idx_hi]][act_ids], dtype=torch.float32, device=device)
        X_lo_32 = torch.tensor(base_onehot[perms_np[idx_lo]][act_ids], dtype=torch.float32, device=device)
        mlp_hi = evaluate_frozen_rf_and_full_mlp_gpu(
            X_hi_32, y_act_t, train_idx, unseen_idx, k_cw, num_seeds=32, steps=800, seed=seed + 51
        )
        mlp_lo = evaluate_frozen_rf_and_full_mlp_gpu(
            X_lo_32, y_act_t, train_idx, unseen_idx, k_cw, num_seeds=32, steps=800, seed=seed + 52
        )

        # Downsampled 200-point scatter cloud (50 per family) for lightweight JSON visualization
        scatter_sample = []
        step_stride = max(1, num_bijections // 200)
        for s_i in range(0, num_bijections, step_stride):
            scatter_sample.append(
                {
                    "idx": int(s_i),
                    "family": families[s_i],
                    "ckta": round(float(ckta[s_i]), 5),
                    "gte": round(float(gte[s_i]), 5),
                    "kcg": round(float(kcg[s_i]), 5),
                    "ntk_unseen_acc": round(float(acc[s_i]), 4),
                }
            )

        out_by_graph[f"C{n}_d{d}_K{k_cw}"] = {
            "num_bijections_evaluated": num_bijections,
            "correlations_with_ntk_unseen_acc": {
                "pearson_ckta_vs_acc": round(pearson_corr_np(ckta, acc), 5),
                "pearson_kta_vs_acc": round(pearson_corr_np(metrics["kta"], acc), 5),
                "pearson_neg_gte_vs_acc": round(pearson_corr_np(-gte, acc), 5),
                "pearson_neg_kcg_vs_acc": round(pearson_corr_np(-kcg, acc), 5),
            },
            "family_means": {
                fam: {
                    "mean_ckta": round(float(ckta[[i for i, f in enumerate(families) if f == fam]].mean()), 5),
                    "mean_gte": round(float(gte[[i for i, f in enumerate(families) if f == fam]].mean()), 5),
                    "mean_kcg": round(float(kcg[[i for i, f in enumerate(families) if f == fam]].mean()), 5),
                    "mean_ntk_unseen_acc": round(float(acc[[i for i, f in enumerate(families) if f == fam]].mean()), 5),
                }
                for fam in ("torus_swap_walk", "axis_factored", "lex_fiber_aligned", "uniform_random")
            },
            "extreme_matched_ckta_decoupling_pair": {
                "high_ckta_high_gen": {
                    "bijection_idx": idx_hi,
                    "family": families[idx_hi],
                    "ckta": round(float(ckta[idx_hi]), 6),
                    "gte": round(float(gte[idx_hi]), 6),
                    "kcg": round(float(kcg[idx_hi]), 6),
                    "ntk_unseen_acc": round(float(acc[idx_hi]), 6),
                    **mlp_hi,
                },
                "high_ckta_low_gen_repC_type": {
                    "bijection_idx": idx_lo,
                    "family": families[idx_lo],
                    "ckta": round(float(ckta[idx_lo]), 6),
                    "gte": round(float(gte[idx_lo]), 6),
                    "kcg": round(float(kcg[idx_lo]), 6),
                    "ntk_unseen_acc": round(float(acc[idx_lo]), 6),
                    **mlp_lo,
                },
            },
            "scatter_cloud_200_subsample": scatter_sample,
        }

    return {
        "sub_experiment": "I02-B_10000_Bijection_KTA_vs_Generalization_Decoupling",
        "elapsed_sec": round(time.time() - t0, 3),
        "graphs": out_by_graph,
    }


# ============================================================================
# 4. I02-C: Gradual Destruction of Noise Geometry — Swap Count Sweep
# ============================================================================
def run_i02_c_swap_destruction_sweep(
    device: torch.device, num_trajectories: int = 32, seed: int = 20261210
) -> Dict[str, Any]:
    t0 = time.time()
    swap_counts = [0, 1, 2, 5, 10, 20, 50, 100]
    rng = np.random.default_rng(seed + 31415)

    out_curves: Dict[str, Any] = {}

    for n, d, k_cw in ((5, 2, 5), (5, 3, 10), (7, 2, 10)):
        ch = build_zero_error_channel(n, d, k_cw)
        reps_base = build_sprint01_five_representations(ch, seed=seed)
        num_states = ch["num_total_states"]
        edges = ch["edges"]
        adj_mat = ch["adj_mat"]
        num_edges = max(1, len(edges))

        act_ids = np.array(ch["active_state_ids"], dtype=np.int64)
        labels_np = np.array(ch["active_labels"], dtype=np.int64)
        offsets_np = np.array(ch["active_offset_idx"], dtype=np.int64)
        heldout_corner = ch["ball_size"] - 1
        train_idx = np.flatnonzero(offsets_np != heldout_corner)
        unseen_idx = np.flatnonzero(offsets_np == heldout_corner)
        y_act_t = torch.tensor(labels_np, dtype=torch.long, device=device)

        u_edges = np.array([e[0] for e in edges], dtype=np.int64)
        v_edges = np.array([e[1] for e in edges], dtype=np.int64)

        # Pre-generate `num_trajectories` swap paths up to 100 cumulative random transpositions
        perms_by_swap: Dict[int, np.ndarray] = {
            s: np.empty((num_trajectories, num_states), dtype=np.int64) for s in swap_counts
        }
        e_pi_by_swap: Dict[int, float] = {}

        cur_perms = np.tile(np.arange(num_states, dtype=np.int64), (num_trajectories, 1))
        cur_s = 0
        for target_s in swap_counts:
            while cur_s < target_s:
                for tr_i in range(num_trajectories):
                    a, b = rng.choice(num_states, size=2, replace=False)
                    cur_perms[tr_i, a], cur_perms[tr_i, b] = cur_perms[tr_i, b], cur_perms[tr_i, a]
                cur_s += 1
            perms_by_swap[target_s] = cur_perms.copy()
            # Confusion-graph edge preservation rate E(pi)
            preserved = adj_mat[cur_perms[:, u_edges], cur_perms[:, v_edges]]  # (T, |E|)
            e_pi_by_swap[target_s] = float(preserved.mean())

        rep_curves: Dict[str, List[Dict[str, Any]]] = {}
        for r_name in ("Rep_A_onehot", "Rep_A_sincos"):
            base_feat = reps_base[r_name]
            curve_pts: List[Dict[str, Any]] = []
            for s_cnt in swap_counts:
                p_mat = perms_by_swap[s_cnt]
                ntk_m = batched_ntk_metrics_for_bijections_gpu(
                    perms_np=p_mat,
                    base_onehot_np=base_feat,
                    act_ids=act_ids.tolist(),
                    labels_np=labels_np,
                    train_idx=train_idx,
                    unseen_idx=unseen_idx,
                    num_classes=k_cw,
                    device=device,
                    chunk_size=num_trajectories,
                )
                # Also train batched MLP (1 init per trajectory -> `num_trajectories` parallel MLPs)
                feat_t = torch.tensor(base_feat, dtype=torch.float32, device=device)
                p_act_t = torch.tensor(p_mat[:, act_ids], dtype=torch.long, device=device)
                X_b = feat_t[p_act_t]  # (T, N_act, D)
                X_tr_b = X_b[:, train_idx, :]
                X_te_b = X_b[:, unseen_idx, :]

                in_dim = X_b.shape[2]
                hid = 128
                torch.manual_seed(seed + 700 + s_cnt)
                W1 = (torch.randn((num_trajectories, in_dim, hid), device=device) / math.sqrt(in_dim)).requires_grad_(True)
                b1 = torch.zeros((num_trajectories, 1, hid), device=device, requires_grad=True)
                W2 = (torch.randn((num_trajectories, hid, hid), device=device) / math.sqrt(hid)).requires_grad_(True)
                b2 = torch.zeros((num_trajectories, 1, hid), device=device, requires_grad=True)
                W3 = (torch.randn((num_trajectories, hid, k_cw), device=device) / math.sqrt(hid)).requires_grad_(True)
                b3 = torch.zeros((num_trajectories, 1, k_cw), device=device, requires_grad=True)
                opt = torch.optim.Adam([W1, b1, W2, b2, W3, b3], lr=0.008)
                y_tr_flat = y_act_t[train_idx].unsqueeze(0).expand(num_trajectories, -1).reshape(-1)
                n_tr = len(train_idx)

                for _ in range(700):
                    opt.zero_grad()
                    h1 = F.relu(torch.bmm(X_tr_b, W1) + b1)
                    h2 = F.relu(torch.bmm(h1, W2) + b2)
                    lg = torch.bmm(h2, W3) + b3
                    loss = F.cross_entropy(lg.reshape(-1, k_cw), y_tr_flat, reduction="sum") / n_tr
                    loss.backward()
                    opt.step()

                with torch.no_grad():
                    eh1 = F.relu(torch.bmm(X_te_b, W1) + b1)
                    eh2 = F.relu(torch.bmm(eh1, W2) + b2)
                    elg = torch.bmm(eh2, W3) + b3
                    mlp_acc = float(
                        (torch.argmax(elg, dim=2) == y_act_t[unseen_idx].unsqueeze(0)).float().mean().item()
                    )

                curve_pts.append(
                    {
                        "num_swaps": s_cnt,
                        "edge_preservation_E_pi": round(e_pi_by_swap[s_cnt], 6),
                        "kta_mean": round(float(ntk_m["kta"].mean()), 6),
                        "ckta_mean": round(float(ntk_m["ckta"].mean()), 6),
                        "kcg_mean": round(float(ntk_m["kcg"].mean()), 6),
                        "gte_mean": round(float(ntk_m["gte"].mean()), 6),
                        "ntk_unseen_acc_mean": round(float(ntk_m["ntk_unseen_acc"].mean()), 6),
                        "mlp_unseen_acc_mean": round(mlp_acc, 6),
                    }
                )
            rep_curves[r_name] = curve_pts

        out_curves[f"C{n}_d{d}_K{k_cw}"] = {
            "num_confusion_edges": num_edges,
            "num_trajectories": num_trajectories,
            "curves": rep_curves,
        }

    return {
        "sub_experiment": "I02-C_Swap_Destruction_Transition_Curves",
        "swap_counts": swap_counts,
        "elapsed_sec": round(time.time() - t0, 3),
        "channels": out_curves,
    }


# ============================================================================
# 5. I02-D: 3-Axis Seed Separation (32x8x4 = 1,024 Runs) & Sample Complexity m_95
# ============================================================================
def run_i02_d_three_axis_seeds_and_m95(
    device: torch.device, seed: int = 20261210
) -> Dict[str, Any]:
    t0 = time.time()
    n_rep_seeds = 32
    n_split_seeds = 8
    n_init_seeds = 4
    total_combos = n_rep_seeds * n_split_seeds * n_init_seeds  # 1,024 parallel MLPs!

    anti_gen_results: Dict[str, Any] = {}

    for n, d, k_cw in ((5, 3, 10), (7, 2, 10), (5, 2, 5)):
        ch = build_zero_error_channel(n, d, k_cw)
        num_states = ch["num_total_states"]
        feat_dim = d * n
        ball_size = ch["ball_size"]
        act_ids = np.array(ch["active_state_ids"], dtype=np.int64)
        labels_np = np.array(ch["active_labels"], dtype=np.int64)
        offsets_np = np.array(ch["active_offset_idx"], dtype=np.int64)

        base_onehot = np.zeros((num_states, feat_dim), dtype=np.float32)
        for sid, coords in enumerate(ch["all_states"]):
            for axis, val in enumerate(coords):
                base_onehot[sid, axis * n + val] = 1.0
        base_oh_t = torch.tensor(base_onehot, dtype=torch.float32, device=device)

        rng = np.random.default_rng(seed + 5555 * n + 99 * d)
        # 32 independent random bijections pi_r in S_{n^d}
        rep_perms = np.stack([rng.permutation(num_states) for _ in range(n_rep_seeds)], axis=0)

        # 8 distinct 1-per-ball holdout splits:
        # For ball_size == 8 (C_5^3), hold out each of the 8 exact corners 0..7!
        # For ball_size == 4 (C_5^2, C_7^2), splits 0..3 hold out uniform corners 0..3, splits 4..7 hold out random per-ball corners.
        split_train_indices: List[np.ndarray] = []
        split_test_indices: List[np.ndarray] = []
        for sp_i in range(n_split_seeds):
            if sp_i < ball_size:
                is_te = offsets_np == sp_i
            else:
                chosen_per_cw = rng.integers(0, ball_size, size=k_cw)
                is_te = np.array(
                    [offsets_np[idx] == chosen_per_cw[labels_np[idx]] for idx in range(len(labels_np))],
                    dtype=np.bool_,
                )
            tr_i = np.flatnonzero(~is_te)
            te_i = np.flatnonzero(is_te)
            require(len(te_i) == k_cw and len(tr_i) == (ball_size - 1) * k_cw, "Invalid 1-per-ball split")
            split_train_indices.append(tr_i)
            split_test_indices.append(te_i)

        n_tr = (ball_size - 1) * k_cw
        n_te = k_cw

        # Assemble batched (1024, N_tr, D) and (1024, N_te, D) tensors on GPU!
        X_tr_list: List[torch.Tensor] = []
        X_te_list: List[torch.Tensor] = []
        y_tr_list: List[torch.Tensor] = []
        y_te_list: List[torch.Tensor] = []
        y_all_t = torch.tensor(labels_np, dtype=torch.long, device=device)

        for r_idx in range(n_rep_seeds):
            p_act = torch.tensor(rep_perms[r_idx, act_ids], dtype=torch.long, device=device)
            X_rep = base_oh_t[p_act]  # (N_act, D)
            for sp_idx in range(n_split_seeds):
                tr_arr = split_train_indices[sp_idx]
                te_arr = split_test_indices[sp_idx]
                x_tr_cur = X_rep[tr_arr]
                x_te_cur = X_rep[te_arr]
                y_tr_cur = y_all_t[tr_arr]
                y_te_cur = y_all_t[te_arr]
                for _ in range(n_init_seeds):
                    X_tr_list.append(x_tr_cur)
                    X_te_list.append(x_te_cur)
                    y_tr_list.append(y_tr_cur)
                    y_te_list.append(y_te_cur)

        X_tr_1024 = torch.stack(X_tr_list, dim=0)  # (1024, N_tr, D)
        X_te_1024 = torch.stack(X_te_list, dim=0)  # (1024, N_te, D)
        Y_tr_1024 = torch.stack(y_tr_list, dim=0)  # (1024, N_tr)
        Y_te_1024 = torch.stack(y_te_list, dim=0)  # (1024, N_te)

        hid = 128
        torch.manual_seed(seed + 8888 + n * 13 + d)
        W1 = (torch.randn((total_combos, feat_dim, hid), device=device) / math.sqrt(feat_dim)).requires_grad_(True)
        b1 = torch.zeros((total_combos, 1, hid), device=device, requires_grad=True)
        W2 = (torch.randn((total_combos, hid, hid), device=device) / math.sqrt(hid)).requires_grad_(True)
        b2 = torch.zeros((total_combos, 1, hid), device=device, requires_grad=True)
        W3 = (torch.randn((total_combos, hid, k_cw), device=device) / math.sqrt(hid)).requires_grad_(True)
        b3 = torch.zeros((total_combos, 1, k_cw), device=device, requires_grad=True)
        opt = torch.optim.Adam([W1, b1, W2, b2, W3, b3], lr=0.008)
        y_tr_flat = Y_tr_1024.reshape(-1)

        for _ in range(700):
            opt.zero_grad()
            h1 = F.relu(torch.bmm(X_tr_1024, W1) + b1)
            h2 = F.relu(torch.bmm(h1, W2) + b2)
            lg = torch.bmm(h2, W3) + b3
            loss = F.cross_entropy(lg.reshape(-1, k_cw), y_tr_flat, reduction="sum") / n_tr
            loss.backward()
            opt.step()

        with torch.no_grad():
            eh1 = F.relu(torch.bmm(X_te_1024, W1) + b1)
            eh2 = F.relu(torch.bmm(eh1, W2) + b2)
            elg = torch.bmm(eh2, W3) + b3
            acc_flat = (torch.argmax(elg, dim=2) == Y_te_1024).float().mean(dim=1).detach().cpu().numpy()

        # Reshape into 3D ANOVA cube (32 rep_seeds, 8 split_seeds, 4 init_seeds)
        acc_cube = acc_flat.reshape(n_rep_seeds, n_split_seeds, n_init_seeds)
        grand_mean = float(acc_cube.mean())
        chance_1_over_K = 1.0 / k_cw

        # Per-representation mean across splits & inits -> 95% Student-t / normal CI over 32 independent bijections
        rep_means = acc_cube.mean(axis=(1, 2))  # (32,)
        se_rep = float(rep_means.std(ddof=1) / math.sqrt(n_rep_seeds))
        ci95_low = grand_mean - 2.0395 * se_rep  # t_{0.975, df=31} = 2.0395
        ci95_high = grand_mean + 2.0395 * se_rep

        # Variance decomposition: Var_total = Var_rep + Var_rep_x_split + Var_init_residual
        total_var = float(acc_cube.var())
        var_between_rep = float(rep_means.var())
        rep_split_means = acc_cube.mean(axis=2)  # (32, 8)
        var_split_within_rep = float((rep_split_means - rep_means[:, None]).var())
        var_init_residual = float((acc_cube - rep_split_means[:, :, None]).var())

        anti_gen_results[f"C{n}_d{d}_K{k_cw}"] = {
            "chance_level_1_over_K": round(chance_1_over_K, 6),
            "grand_mean_unseen_acc_across_1024_runs": round(grand_mean, 6),
            "rep_seed_95pct_t_ci": [round(ci95_low, 6), round(ci95_high, 6)],
            "systematic_anti_generalization_below_chance": (ci95_high < chance_1_over_K),
            "min_rep_seed_mean_acc": round(float(rep_means.min()), 6),
            "max_rep_seed_mean_acc": round(float(rep_means.max()), 6),
            "fraction_of_32_bijections_below_chance": round(float((rep_means < chance_1_over_K).mean()), 4),
            "variance_decomposition": {
                "total_variance": round(total_var, 6),
                "var_representation_seed": round(var_between_rep, 6),
                "var_split_within_rep": round(var_split_within_rep, 6),
                "var_init_seed_residual": round(var_init_residual, 6),
                "share_rep_plus_split_pct": round(
                    100.0 * (var_between_rep + var_split_within_rep) / max(total_var, 1e-12), 2
                ),
                "share_init_seed_pct": round(100.0 * var_init_residual / max(total_var, 1e-12), 2),
            },
        }

    # Part 2: Within-ball Sample Complexity m_95 on C_5^3 (ball_size = 8, m = 1..7) and C_7^2 (ball_size = 4, m = 1..3)
    sample_complexity: Dict[str, Any] = {}
    for n, d, k_cw in ((5, 3, 10), (7, 2, 10)):
        ch = build_zero_error_channel(n, d, k_cw)
        reps = build_sprint01_five_representations(ch, seed=seed)
        ball_size = ch["ball_size"]
        act_ids = np.array(ch["active_state_ids"], dtype=np.int64)
        labels_np = np.array(ch["active_labels"], dtype=np.int64)
        offsets_np = np.array(ch["active_offset_idx"], dtype=np.int64)
        y_act_t = torch.tensor(labels_np, dtype=torch.long, device=device)

        rng_m = np.random.default_rng(seed + 4242 * d)
        n_trials_m = 16  # 16 random m-subsets per ball * 2 inits = 32 parallel runs

        m_curves_by_rep: Dict[str, Any] = {}
        for r_name, feat_all in reps.items():
            X_act_t = torch.tensor(feat_all[act_ids], dtype=torch.float32, device=device)
            in_dim = X_act_t.shape[1]
            acc_by_m: Dict[str, float] = {}
            m_95_val: Optional[int] = None

            for m_obs in range(1, ball_size):
                X_tr_m_list: List[torch.Tensor] = []
                Y_tr_m_list: List[torch.Tensor] = []
                X_te_m_list: List[torch.Tensor] = []
                Y_te_m_list: List[torch.Tensor] = []

                for _ in range(n_trials_m):
                    # Pick m_obs observed noise offsets per codeword ball independently
                    tr_mask = np.zeros((len(labels_np),), dtype=np.bool_)
                    for cw_i in range(k_cw):
                        cw_pos = np.flatnonzero(labels_np == cw_i)
                        picked = rng_m.choice(cw_pos, size=m_obs, replace=False)
                        tr_mask[picked] = True
                    tr_i = np.flatnonzero(tr_mask)
                    te_i = np.flatnonzero(~tr_mask)
                    for _ in range(2):
                        X_tr_m_list.append(X_act_t[tr_i])
                        Y_tr_m_list.append(y_act_t[tr_i])
                        X_te_m_list.append(X_act_t[te_i])
                        Y_te_m_list.append(y_act_t[te_i])

                b_runs = len(X_tr_m_list)
                X_tr_b = torch.stack(X_tr_m_list, dim=0)
                Y_tr_b = torch.stack(Y_tr_m_list, dim=0)
                X_te_b = torch.stack(X_te_m_list, dim=0)
                Y_te_b = torch.stack(Y_te_m_list, dim=0)

                hid = 128
                torch.manual_seed(seed + 9100 + m_obs * 17)
                W1 = (torch.randn((b_runs, in_dim, hid), device=device) / math.sqrt(in_dim)).requires_grad_(True)
                b1 = torch.zeros((b_runs, 1, hid), device=device, requires_grad=True)
                W2 = (torch.randn((b_runs, hid, hid), device=device) / math.sqrt(hid)).requires_grad_(True)
                b2 = torch.zeros((b_runs, 1, hid), device=device, requires_grad=True)
                W3 = (torch.randn((b_runs, hid, k_cw), device=device) / math.sqrt(hid)).requires_grad_(True)
                b3 = torch.zeros((b_runs, 1, k_cw), device=device, requires_grad=True)
                opt = torch.optim.Adam([W1, b1, W2, b2, W3, b3], lr=0.008)
                n_tr_cur = X_tr_b.shape[1]
                y_flat = Y_tr_b.reshape(-1)

                for _ in range(700):
                    opt.zero_grad()
                    h1 = F.relu(torch.bmm(X_tr_b, W1) + b1)
                    h2 = F.relu(torch.bmm(h1, W2) + b2)
                    lg = torch.bmm(h2, W3) + b3
                    loss = F.cross_entropy(lg.reshape(-1, k_cw), y_flat, reduction="sum") / n_tr_cur
                    loss.backward()
                    opt.step()

                with torch.no_grad():
                    eh1 = F.relu(torch.bmm(X_te_b, W1) + b1)
                    eh2 = F.relu(torch.bmm(eh1, W2) + b2)
                    elg = torch.bmm(eh2, W3) + b3
                    mean_acc_m = float((torch.argmax(elg, dim=2) == Y_te_b).float().mean().item())

                acc_by_m[f"m_{m_obs}"] = round(mean_acc_m, 6)
                if m_95_val is None and mean_acc_m >= 0.95:
                    m_95_val = m_obs

            m_curves_by_rep[r_name] = {
                "ball_size": ball_size,
                "m_95_min_observed_per_ball": m_95_val,  # None means > ball_size - 1 (requires full memorization m = 2^d)
                "unseen_acc_by_m": acc_by_m,
            }
        sample_complexity[f"C{n}_d{d}_K{k_cw}"] = m_curves_by_rep

    return {
        "sub_experiment": "I02-D_Three_Axis_Seed_ANOVA_and_Sample_Complexity_m95",
        "elapsed_sec": round(time.time() - t0, 3),
        "rep_b_anti_generalization_audit_32x8x4": anti_gen_results,
        "within_ball_sample_complexity_m95": sample_complexity,
    }


def run_experiment(
    out_dir: str = DEFAULT_OUT_DIR,
    num_bijections_i02b: int = 10000,
    seed: int = 20261210,
) -> Dict[str, Any]:
    t_start = time.time()
    out_path = pathlib.Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print(f"[NAC-02 SUITE] Starting Track I Suite on device={device}")

    i02_t = run_i02_t_theorem_i1()
    print(
        f"[NAC-02] I02-T (Theorem I1): verified={i02_t['verified']}, "
        f"KTA={i02_t['transport_kernel']['kta_signed']} vs {i02_t['isolated_kernel']['kta_signed']}, "
        f"GTE={i02_t['transport_kernel']['gte']} vs {i02_t['isolated_kernel']['gte']}, "
        f"KCG={i02_t['transport_kernel']['kcg']} vs {i02_t['isolated_kernel']['kcg']}"
    )

    i02_a = run_i02_a_five_rep_dissection(device=device, seed=seed)
    c7_rep_c = i02_a["channels"]["C7_d2_K10"]["representations"]["Rep_C_aligned"]
    print(
        f"[NAC-02] I02-A (4-Block NTK on C7^2 Rep_C): CKTA={c7_rep_c['ckta']}, GTE={c7_rep_c['gte']}, "
        f"KCG={c7_rep_c['kcg']}, NTK_Acc={c7_rep_c['ntk_kernel_reg_unseen_acc']}, "
        f"MLP_Acc={c7_rep_c['full_mlp_unseen_acc_mean']} ({i02_a['elapsed_sec']}s)"
    )

    i02_b = run_i02_b_10k_bijection_sweep(device=device, num_bijections=num_bijections_i02b, seed=seed)
    c7_b = i02_b["graphs"]["C7_d2_K10"]
    print(
        f"[NAC-02] I02-B (10k Bijections C7^2): corr(CKTA,Acc)={c7_b['correlations_with_ntk_unseen_acc']['pearson_ckta_vs_acc']}, "
        f"corr(-GTE,Acc)={c7_b['correlations_with_ntk_unseen_acc']['pearson_neg_gte_vs_acc']} ({i02_b['elapsed_sec']}s)"
    )

    i02_c = run_i02_c_swap_destruction_sweep(device=device, num_trajectories=32, seed=seed)
    print(f"[NAC-02] I02-C (Swap Destruction Curves) completed in {i02_c['elapsed_sec']}s")

    i02_d = run_i02_d_three_axis_seeds_and_m95(device=device, seed=seed)
    ag_c53 = i02_d["rep_b_anti_generalization_audit_32x8x4"]["C5_d3_K10"]
    print(
        f"[NAC-02] I02-D (3-Axis 1,024-Run Rep_B C5^3): grand_mean={ag_c53['grand_mean_unseen_acc_across_1024_runs']} "
        f"(95% CI={ag_c53['rep_seed_95pct_t_ci']}, chance={ag_c53['chance_level_1_over_K']}, "
        f"below_chance={ag_c53['systematic_anti_generalization_below_chance']}) ({i02_d['elapsed_sec']}s)"
    )

    result: Dict[str, Any] = {
        "experiment_id": "NAC_02_SUITE",
        "title": "4-Block NTK Transport Theory, 10k-Bijection Decoupling, Swap Transitions, and Anti-Generalization ANOVA",
        "device": str(device),
        "seed": seed,
        "total_elapsed_sec": round(time.time() - t_start, 3),
        "I02_T_theorem_i1": i02_t,
        "I02_A_four_block_dissection": i02_a,
        "I02_B_10k_bijection_sweep": i02_b,
        "I02_C_swap_destruction": i02_c,
        "I02_D_seed_anova_and_m95": i02_d,
        "highlights": {
            "theorem_i1_verified": i02_t["verified"],
            "theorem_i1_GTE_transport_vs_isolated": [
                i02_t["transport_kernel"]["gte"],
                i02_t["isolated_kernel"]["gte"],
            ],
            "theorem_i1_KCG_transport_vs_isolated": [
                i02_t["transport_kernel"]["kcg"],
                i02_t["isolated_kernel"]["kcg"],
            ],
            "c7_repC_ntk_reg_vs_frozen_rf_vs_full_mlp_acc": [
                c7_rep_c["ntk_kernel_reg_unseen_acc"],
                c7_rep_c["frozen_rf_unseen_acc_mean"],
                c7_rep_c["full_mlp_unseen_acc_mean"],
            ],
            "c7_10k_corr_ckta_vs_neg_gte_vs_neg_kcg": [
                c7_b["correlations_with_ntk_unseen_acc"]["pearson_ckta_vs_acc"],
                c7_b["correlations_with_ntk_unseen_acc"]["pearson_neg_gte_vs_acc"],
                c7_b["correlations_with_ntk_unseen_acc"]["pearson_neg_kcg_vs_acc"],
            ],
            "c5_cube_repB_grand_mean_1024_runs": ag_c53["grand_mean_unseen_acc_across_1024_runs"],
            "c5_cube_repB_95pct_ci": ag_c53["rep_seed_95pct_t_ci"],
            "c5_cube_m95_by_rep": {
                r_k: r_v["m_95_min_observed_per_ball"]
                for r_k, r_v in i02_d["within_ball_sample_complexity_m95"]["C5_d3_K10"].items()
            },
        },
    }

    dest = out_path / "nac02_suite.json"
    dest.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[NAC-02 SUITE] Saved results to {dest} ({result['total_elapsed_sec']}s)")
    return result


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Project JANUS Sprint 02 - NAC-02 Suite")
    parser.add_argument("--out-dir", type=str, default=DEFAULT_OUT_DIR)
    parser.add_argument("--num-bijections", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=20261210)
    args, _ = parser.parse_known_args(argv)
    return args


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    run_experiment(
        out_dir=args.out_dir,
        num_bijections_i02b=args.num_bijections,
        seed=args.seed,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
