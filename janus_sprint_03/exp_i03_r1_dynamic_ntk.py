#!/usr/bin/env python3
"""Project JANUS Sprint 03 Wave 1 - Part B (`exp_i03_r1_dynamic_ntk.py`): Dynamic NTK Trajectory (`I03-R1`).

Colab GPU Experiment (`I03-R1` — Lazy-to-Rich Reversal Anatomy via Empirical Dynamic NTK K(t)):
  Evaluates C_7^{\\boxtimes 2} (primary, K=10: 30 train + 10 unseen) and C_5^{\\boxtimes 3}
  (secondary, K=10: 70 train + 10 unseen) across the 3 key bijective representations:
    - `Rep_A_onehot`     (native cyclic coordinate one-hot)
    - `Rep_C_aligned`    (1D base-n lexicographic ball packing with carry-rollover collisions)
    - `Rep_D_carry_free` (non-trivial carry-free Cartesian subcube bijection)

  Trains 8 parallel seeds of identical 3-layer ReLU MLPs (shared initial weights across all 3
  representations per seed; Adam lr=0.008, total_steps=1000). At every checkpoint
    step in [0, 1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1000 ("final")]
  computes the exact empirical parameter-Jacobian NTK
    K^{(s)}(t) = J_theta^{(s)}(t) J_theta^{(s)}(t)^T  (summed over all K output logits & 6 param tensors,
    verified against `torch.autograd.grad` at startup)
  and records 8-seed mean +- std (plus per-seed trajectories) of:
    - `train_loss`, `train_acc`, `held_out_acc` (MLP unseen-corner accuracy)
    - `kernel_drift_rel_fro`: ||K(t) - K(0)||_F / ||K(0)||_F, and `kernel_cosine_dist`
    - `CKTA(t)`, `GTE(t)` (centered & one-hot), `KCG(t)`, `TRI(t) = GTE(t) / KCG(t)`
    - `repair_cost(t)`, `repair_to_train_norm_ratio(t)`, `repairable_fraction(t)`, `repair_rank(t)`
    - Unseen true-class logit margin `mean_margin(t)` (MLP & instantaneous NTK) and
      maximum cross-class mis-transport `max_mis_transport_M_ab(t)` = max_{a != b} M_{ab}(t).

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
DEFAULT_CHECKPOINTS = (0, 1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1000)


def require(cond: bool, msg: str) -> None:
    if not cond:
        raise RuntimeError(f"[I03-R1 DYNAMIC-NTK CHECK FAILED] {msg}")


# ============================================================================
# Exact Channel & Bijective Representation Builder (Parity with I03-3 & X04)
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


def build_three_target_representations(
    n: int, d: int, k_cw: int
) -> Tuple[Dict[str, Any], Dict[str, np.ndarray]]:
    all_states = list(itertools.product(range(n), repeat=d))
    state_to_id = {s: i for i, s in enumerate(all_states)}
    num_states = len(all_states)

    codewords = find_codebook_bitmask(n, d, k_cw, order_mode="sprint01")
    offsets = list(itertools.product((0, 1), repeat=d))
    ball_size = len(offsets)

    balls: List[List[int]] = []
    owner = [-1] * num_states
    for m_idx, cw in enumerate(codewords):
        b_ids: List[int] = []
        for eps in offsets:
            sid = state_to_id[tuple((cw[i] + eps[i]) % n for i in range(d))]
            require(owner[sid] == -1, "Ball disjointness violated")
            owner[sid] = m_idx
            b_ids.append(sid)
        balls.append(b_ids)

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

    # 1. Rep_A_onehot
    perm_a = np.arange(num_states, dtype=np.int64)

    # 2. Rep_C_aligned (1D base-n lexicographic ball packing)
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

    # 3. Rep_D_carry_free (non-trivial carry-free Cartesian subcube bijection)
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

    for name, pi in (("Rep_A_onehot", perm_a), ("Rep_C_aligned", perm_c), ("Rep_D_carry_free", perm_d_cf)):
        require(len(set(pi.tolist())) == num_states, f"{name} bijection check failed")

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
    }
    return ch_info, reps_act


# ============================================================================
# Exact Empirical Parameter-Jacobian NTK K^{(s)}(t) = J_theta(t) J_theta(t)^T
# ============================================================================
def compute_batched_empirical_ntk_f64(
    X_act_f64: torch.Tensor,
    W1: torch.Tensor,
    b1: torch.Tensor,
    W2: torch.Tensor,
    b2: torch.Tensor,
    W3: torch.Tensor,
    b3: torch.Tensor,
) -> torch.Tensor:
    """Compute exact empirical parameter-Jacobian NTK in float64 across S parallel seeds.

    Args:
      X_act_f64 : (N, D) float64 input matrix (train + unseen active points)
      W1, b1    : (S, D, H), (S, 1, H)
      W2, b2    : (S, H, H), (S, 1, H)
      W3, b3    : (S, H, K), (S, 1, K)

    Returns:
      K_emp     : (S, N, N) float64 tensor where
                  K_emp[s, i, j] = sum_{c=0}^{K-1} <grad_theta f_c(x_i), grad_theta f_c(x_j)>.
    """
    with torch.no_grad():
        S = W1.shape[0]
        N, D = X_act_f64.shape
        K_cls = W3.shape[2]

        W1_d = W1.detach().to(torch.float64)
        b1_d = b1.detach().to(torch.float64)
        W2_d = W2.detach().to(torch.float64)
        b2_d = b2.detach().to(torch.float64)
        W3_d = W3.detach().to(torch.float64)

        X_b = X_act_f64.unsqueeze(0).expand(S, N, D)  # (S, N, D)
        z1 = torch.bmm(X_b, W1_d) + b1_d              # (S, N, H)
        m1 = (z1 > 0.0).to(torch.float64)             # (S, N, H)
        h1 = z1 * m1                                  # (S, N, H)

        z2 = torch.bmm(h1, W2_d) + b2_d               # (S, N, H)
        m2 = (z2 > 0.0).to(torch.float64)             # (S, N, H)
        h2 = z2 * m2                                  # (S, N, H)

        # Layer 3 (W3, b3): sum_c (h2_i . h2_j + 1) = K * (h2 h2^T + 1)
        gram_x = (X_act_f64 @ X_act_f64.T + 1.0).unsqueeze(0)  # (1, N, N)
        gram_h1 = torch.bmm(h1, h1.transpose(1, 2)) + 1.0      # (S, N, N)
        gram_h2 = torch.bmm(h2, h2.transpose(1, 2)) + 1.0      # (S, N, N)
        K_L3 = float(K_cls) * gram_h2

        # Layer 2 (W2, b2): g2[s, i, c, m] = m2[s, i, m] * W3[s, m, c] -> shape (S, N, K, H)
        # W3_d.transpose(1, 2) has shape (S, K, H)
        g2 = m2.unsqueeze(2) * W3_d.transpose(1, 2).unsqueeze(1)  # (S, N, K, H)
        g2_flat = g2.reshape(S, N, -1)                            # (S, N, K*H)
        dot_g2 = torch.bmm(g2_flat, g2_flat.transpose(1, 2))      # (S, N, N)
        K_L2 = gram_h1 * dot_g2

        # Layer 1 (W1, b1): g1[s, i, c, p] = m1[s, i, p] * sum_m g2[s, i, c, m] * W2[s, p, m]
        # sum_m g2[s, i, c, m] * W2^T[s, m, p]: reshape g2 to (S, N*K, H) @ W2_d.transpose(1, 2) (S, H, H)
        back1 = torch.bmm(g2.reshape(S, N * K_cls, -1), W2_d.transpose(1, 2)).reshape(S, N, K_cls, -1)
        g1 = m1.unsqueeze(2) * back1                              # (S, N, K, H)
        g1_flat = g1.reshape(S, N, -1)                            # (S, N, K*H)
        dot_g1 = torch.bmm(g1_flat, g1_flat.transpose(1, 2))      # (S, N, N)
        K_L1 = gram_x * dot_g1

        K_tot = K_L1 + K_L2 + K_L3
        return 0.5 * (K_tot + K_tot.transpose(1, 2))


def verify_empirical_ntk_against_autograd(device: torch.device) -> float:
    """Startup self-audit confirming `compute_batched_empirical_ntk_f64` matches explicit autograd."""
    torch.manual_seed(98765)
    D, H, K_cls, N = 6, 10, 4, 3
    X = torch.randn((N, D), dtype=torch.float64, device=device)
    W1 = (torch.randn((1, D, H), dtype=torch.float64, device=device) * 0.4).requires_grad_(True)
    b1 = (torch.randn((1, 1, H), dtype=torch.float64, device=device) * 0.1).requires_grad_(True)
    W2 = (torch.randn((1, H, H), dtype=torch.float64, device=device) * 0.4).requires_grad_(True)
    b2 = (torch.randn((1, 1, H), dtype=torch.float64, device=device) * 0.1).requires_grad_(True)
    W3 = (torch.randn((1, H, K_cls), dtype=torch.float64, device=device) * 0.4).requires_grad_(True)
    b3 = (torch.randn((1, 1, K_cls), dtype=torch.float64, device=device) * 0.1).requires_grad_(True)
    params = [W1, b1, W2, b2, W3, b3]

    K_fast = compute_batched_empirical_ntk_f64(X, W1, b1, W2, b2, W3, b3)[0]

    h1 = F.relu(torch.bmm(X.unsqueeze(0), W1) + b1)
    h2 = F.relu(torch.bmm(h1, W2) + b2)
    out = (torch.bmm(h2, W3) + b3)[0]  # (N, K_cls)

    jac_rows: List[torch.Tensor] = []
    for i in range(N):
        vecs_i: List[torch.Tensor] = []
        for c in range(K_cls):
            grads = torch.autograd.grad(out[i, c], params, retain_graph=True)
            vecs_i.append(torch.cat([g.reshape(-1) for g in grads]))
        jac_rows.append(torch.stack(vecs_i, dim=0))  # (K_cls, P)

    K_ref = torch.zeros((N, N), dtype=torch.float64, device=device)
    for i in range(N):
        for j in range(N):
            K_ref[i, j] = torch.sum(jac_rows[i] * jac_rows[j])

    rel_err = float(torch.linalg.norm(K_fast - K_ref) / torch.linalg.norm(K_ref))
    require(rel_err < 1e-11, f"Empirical NTK formula mismatch vs autograd: rel_err={rel_err}")
    return rel_err


# ============================================================================
# Dynamic Kernel Block Audit (GTE, KCG, TRI, Repair Cost, Mis-Transport, Drift)
# ============================================================================
def sym_pinv_eigh_np(A: np.ndarray, relative_tol: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    A_sym = 0.5 * (A + A.T)
    eigs, vecs = np.linalg.eigh(A_sym)
    idx = np.argsort(eigs)[::-1]
    eigs_d = eigs[idx]
    vecs_d = vecs[:, idx]
    scale = max(float(eigs_d[0]), 0.0)
    cutoff = relative_tol * scale if scale > 0.0 else 0.0
    act = eigs_d > max(cutoff, 1e-30)
    rank = int(np.sum(act))
    if rank == 0:
        n = A.shape[0]
        return np.zeros_like(A_sym), np.zeros((n, n), dtype=np.float64), eigs_d, 0
    V_act = vecs_d[:, act]
    A_pinv = (V_act * (1.0 / eigs_d[act])[None, :]) @ V_act.T
    P_act = V_act @ V_act.T
    return A_pinv, P_act, eigs_d, rank


def evaluate_single_kernel_snapshot_np(
    K_t: np.ndarray,
    K_0: np.ndarray,
    Y_01: np.ndarray,
    Y_c: np.ndarray,
    M_ideal_cc: np.ndarray,
    M_ideal_cc_norm: float,
    n_train: int,
    unseen_labels: np.ndarray,
    relative_tol: float = 1e-10,
) -> Dict[str, float]:
    N = K_t.shape[0]
    num_classes = Y_01.shape[1]

    # Drift relative to K(0)
    k0_norm = max(float(np.linalg.norm(K_0, "fro")), 1e-30)
    kt_norm = max(float(np.linalg.norm(K_t, "fro")), 1e-30)
    drift_rel_fro = float(np.linalg.norm(K_t - K_0, "fro")) / k0_norm
    cos_sim = float(np.sum(K_t * K_0)) / (kt_norm * k0_norm)
    cos_dist = max(0.0, 1.0 - cos_sim)

    # Centered KTA
    H_c = np.eye(N, dtype=np.float64) - np.ones((N, N), dtype=np.float64) / float(N)
    K_tc = H_c @ K_t @ H_c
    ktc_norm = float(np.linalg.norm(K_tc, "fro"))
    ckta = float(np.sum(K_tc * M_ideal_cc)) / max(ktc_norm * M_ideal_cc_norm, 1e-30)

    # 4-block decomposition
    K_TT = K_t[:n_train, :n_train]
    K_UT = K_t[n_train:, :n_train]
    K_UU = K_t[n_train:, n_train:]
    Y_T_01 = Y_01[:n_train]
    Y_U_01 = Y_01[n_train:]
    Y_T_c = Y_c[:n_train]
    Y_U_c = Y_c[n_train:]

    K_TT_pinv, _, _, rank_TT = sym_pinv_eigh_np(K_TT, relative_tol=relative_tol)
    W_UT = K_UT @ K_TT_pinv

    S_U_raw = K_UU - W_UT @ K_UT.T
    S_U = 0.5 * (S_U_raw + S_U_raw.T)
    eigs_S_asc, vecs_S_asc = np.linalg.eigh(S_U)
    idx_desc = np.argsort(eigs_S_asc)[::-1]
    eigs_S = eigs_S_asc[idx_desc]
    vecs_S = vecs_S_asc[:, idx_desc]

    ref_scale = max(float(np.mean(np.diag(K_UU))), float(eigs_S[0]), 1e-30)
    act_S = eigs_S > (relative_tol * ref_scale)
    repair_rank = int(np.sum(act_S))
    if repair_rank > 0:
        V_rep = vecs_S[:, act_S]
        S_U_pinv = (V_rep * (1.0 / eigs_S[act_S])[None, :]) @ V_rep.T
        P_rep = V_rep @ V_rep.T
    else:
        n_u = K_UU.shape[0]
        S_U_pinv = np.zeros_like(S_U)
        P_rep = np.zeros((n_u, n_u), dtype=np.float64)
    P_perp = np.eye(K_UU.shape[0], dtype=np.float64) - P_rep

    tr_SU_pos = float(np.sum(np.clip(eigs_S, 0.0, None)))
    kcg = max(0.0, tr_SU_pos / max(float(np.trace(K_UU)), 1e-30))

    # Centered & one-hot transport errors + RKHS repair cost
    Y_hat_c = W_UT @ Y_T_c
    E_U_c = Y_U_c - Y_hat_c
    gte_c = float(np.sum(E_U_c * E_U_c)) / max(float(np.sum(Y_U_c * Y_U_c)), 1e-30)
    tri_c = gte_c / max(kcg, 1e-15)

    M_trans_01 = W_UT @ Y_T_01
    E_U_01 = Y_U_01 - M_trans_01
    gte_01 = float(np.sum(E_U_01 * E_U_01)) / max(float(np.sum(Y_U_01 * Y_U_01)), 1e-30)
    tri_01 = gte_01 / max(kcg, 1e-15)

    err_c_sq = float(np.sum(E_U_c * E_U_c))
    if err_c_sq < 1e-26:
        rep_frac = 1.0
        c_repair_c = 0.0
    else:
        E_rep = P_rep @ E_U_c
        E_perp = P_perp @ E_U_c
        rep_sq = float(np.sum(E_rep * E_rep))
        perp_sq = float(np.sum(E_perp * E_perp))
        rep_frac = rep_sq / max(rep_sq + perp_sq, 1e-30)
        c_repair_c = math.sqrt(max(0.0, float(np.trace(E_U_c.T @ S_U_pinv @ E_U_c))))

    c_repair_01 = math.sqrt(max(0.0, float(np.trace(E_U_01.T @ S_U_pinv @ E_U_01))))
    train_norm_c = math.sqrt(max(0.0, float(np.trace(Y_T_c.T @ K_TT_pinv @ Y_T_c))))
    repair_to_train_ratio = c_repair_c / max(train_norm_c, 1e-15)

    # Instantaneous NTK accuracy, margins, and inter-class mis-transport M_{ab}(t)
    row_norms = np.linalg.norm(Y_hat_c, axis=1)
    ntk_preds = np.argmax(Y_hat_c, axis=1)
    ntk_acc = float(np.mean((ntk_preds == unseen_labels) & (row_norms > 1e-12)))

    ntk_margins = [
        float(Y_hat_c[i, unseen_labels[i]] - max(Y_hat_c[i, b] for b in range(num_classes) if b != unseen_labels[i]))
        for i in range(len(unseen_labels))
    ]
    self_trans_mean = float(np.mean(np.diag(M_trans_01)))
    off_mat = M_trans_01 - np.diag(np.diag(M_trans_01))
    max_mis_trans = float(np.max(off_mat))

    return {
        "kernel_drift_rel_fro": drift_rel_fro,
        "kernel_cosine_dist": cos_dist,
        "ckta": ckta,
        "gte_centered": gte_c,
        "gte_onehot": gte_01,
        "kcg": kcg,
        "tri_centered": tri_c,
        "tri_onehot": tri_01,
        "repair_cost_centered": c_repair_c,
        "repair_cost_onehot": c_repair_01,
        "repair_to_train_norm_ratio": repair_to_train_ratio,
        "repairable_fraction": rep_frac,
        "repair_rank": float(repair_rank),
        "rank_K_TT": float(rank_TT),
        "ntk_t_held_out_acc": ntk_acc,
        "ntk_t_mean_margin": float(np.mean(ntk_margins)),
        "mean_self_transport_M_aa": self_trans_mean,
        "max_mis_transport_M_ab": max_mis_trans,
    }


def train_and_track_dynamic_ntk(
    X_act_np: np.ndarray,
    ch_info: Dict[str, Any],
    init_weights: Tuple[torch.Tensor, ...],
    checkpoints: Sequence[int],
    total_steps: int,
    lr: float,
    device: torch.device,
) -> Dict[str, Any]:
    n_tr = ch_info["n_train"]
    n_u = ch_info["n_unseen"]
    k_cw = ch_info["num_classes"]
    tr_labels_np = ch_info["train_labels"]
    u_labels_np = ch_info["unseen_labels"]
    all_labels_np = np.concatenate([tr_labels_np, u_labels_np], axis=0)

    Y_01 = np.eye(k_cw, dtype=np.float64)[all_labels_np]
    Y_c = Y_01 - (1.0 / float(k_cw))
    N_tot = len(all_labels_np)
    H_c = np.eye(N_tot, dtype=np.float64) - np.ones((N_tot, N_tot), dtype=np.float64) / float(N_tot)
    M_ideal_c = np.where(all_labels_np[:, None] == all_labels_np[None, :], 1.0, -1.0 / float(k_cw - 1))
    M_ideal_cc = H_c @ M_ideal_c @ H_c
    M_ideal_cc_norm = max(float(np.linalg.norm(M_ideal_cc, "fro")), 1e-30)

    X_act_f32 = torch.tensor(X_act_np, dtype=torch.float32, device=device)
    X_act_f64 = torch.tensor(X_act_np, dtype=torch.float64, device=device)
    in_dim = X_act_f32.shape[1]

    W1_0, b1_0, W2_0, b2_0, W3_0, b3_0 = init_weights
    num_seeds = W1_0.shape[0]

    X_tr_b = X_act_f32[:n_tr].unsqueeze(0).expand(num_seeds, n_tr, in_dim)
    X_u_b = X_act_f32[n_tr:].unsqueeze(0).expand(num_seeds, n_u, in_dim)
    y_tr = torch.tensor(tr_labels_np, dtype=torch.long, device=device)
    y_u = torch.tensor(u_labels_np, dtype=torch.long, device=device)
    y_tr_flat = y_tr.unsqueeze(0).expand(num_seeds, n_tr).reshape(-1)

    W1 = W1_0.clone().requires_grad_(True)
    b1 = b1_0.clone().requires_grad_(True)
    W2 = W2_0.clone().requires_grad_(True)
    b2 = b2_0.clone().requires_grad_(True)
    W3 = W3_0.clone().requires_grad_(True)
    b3 = b3_0.clone().requires_grad_(True)
    opt = torch.optim.Adam([W1, b1, W2, b2, W3, b3], lr=lr)

    ckpt_set = set(checkpoints)
    K0_per_seed_np: Optional[np.ndarray] = None
    K0_mean_np: Optional[np.ndarray] = None
    trajectory_records: List[Dict[str, Any]] = []

    def record_checkpoint(step_idx: int) -> None:
        nonlocal K0_per_seed_np, K0_mean_np
        with torch.no_grad():
            th1 = F.relu(torch.bmm(X_tr_b, W1) + b1)
            th2 = F.relu(torch.bmm(th1, W2) + b2)
            t_logits = torch.bmm(th2, W3) + b3  # (S, n_tr, K)

            losses_s: List[float] = []
            for s in range(num_seeds):
                losses_s.append(float(F.cross_entropy(t_logits[s], y_tr).item()))
            tr_acc_s = (torch.argmax(t_logits, dim=2) == y_tr.unsqueeze(0)).float().mean(dim=1).cpu().numpy()

            uh1 = F.relu(torch.bmm(X_u_b, W1) + b1)
            uh2 = F.relu(torch.bmm(uh1, W2) + b2)
            u_logits = torch.bmm(uh2, W3) + b3  # (S, n_u, K)
            u_acc_s = (torch.argmax(u_logits, dim=2) == y_u.unsqueeze(0)).float().mean(dim=1).cpu().numpy()

            u_logits_np = u_logits.detach().cpu().numpy()
            mlp_margins_s: List[float] = []
            for s in range(num_seeds):
                ms = [
                    float(
                        u_logits_np[s, i, u_labels_np[i]]
                        - max(u_logits_np[s, i, b] for b in range(k_cw) if b != u_labels_np[i])
                    )
                    for i in range(n_u)
                ]
                mlp_margins_s.append(float(np.mean(ms)))

        K_emp_np = compute_batched_empirical_ntk_f64(X_act_f64, W1, b1, W2, b2, W3, b3).detach().cpu().numpy()
        K_mean_np = np.mean(K_emp_np, axis=0)
        if K0_per_seed_np is None:
            K0_per_seed_np = K_emp_np.copy()
            K0_mean_np = K_mean_np.copy()

        per_seed_snaps = [
            evaluate_single_kernel_snapshot_np(
                K_t=K_emp_np[s],
                K_0=K0_per_seed_np[s],
                Y_01=Y_01,
                Y_c=Y_c,
                M_ideal_cc=M_ideal_cc,
                M_ideal_cc_norm=M_ideal_cc_norm,
                n_train=n_tr,
                unseen_labels=u_labels_np,
                relative_tol=1e-10,
            )
            for s in range(num_seeds)
        ]
        ensemble_snap = evaluate_single_kernel_snapshot_np(
            K_t=K_mean_np,
            K_0=K0_mean_np,
            Y_01=Y_01,
            Y_c=Y_c,
            M_ideal_cc=M_ideal_cc,
            M_ideal_cc_norm=M_ideal_cc_norm,
            n_train=n_tr,
            unseen_labels=u_labels_np,
            relative_tol=1e-10,
        )

        def mean_std(vals: Sequence[float]) -> Tuple[float, float]:
            arr = np.asarray(vals, dtype=np.float64)
            return round(float(np.mean(arr)), 6), round(float(np.std(arr)), 6)

        metric_keys = list(per_seed_snaps[0].keys())
        agg: Dict[str, Any] = {
            "step": step_idx,
            "checkpoint_label": "final" if step_idx == total_steps else str(step_idx),
        }
        agg["train_loss_mean"], agg["train_loss_std"] = mean_std(losses_s)
        agg["train_acc_mean"], agg["train_acc_std"] = mean_std(tr_acc_s.tolist())
        agg["held_out_acc_mean"], agg["held_out_acc_std"] = mean_std(u_acc_s.tolist())
        agg["mean_margin_mean"], agg["mean_margin_std"] = mean_std(mlp_margins_s)

        for mk in metric_keys:
            m_val, s_val = mean_std([ps[mk] for ps in per_seed_snaps])
            agg[f"{mk}_mean"] = m_val
            agg[f"{mk}_std"] = s_val

        agg["ensemble_mean_kernel_metrics"] = {k: round(float(v), 6) for k, v in ensemble_snap.items()}
        agg["per_seed_held_out_acc"] = [round(float(x), 4) for x in u_acc_s.tolist()]
        agg["per_seed_gte_centered"] = [round(float(ps["gte_centered"]), 6) for ps in per_seed_snaps]
        agg["per_seed_repair_cost"] = [round(float(ps["repair_cost_centered"]), 6) for ps in per_seed_snaps]
        agg["per_seed_kernel_drift"] = [round(float(ps["kernel_drift_rel_fro"]), 6) for ps in per_seed_snaps]
        agg["per_seed_max_mis_transport"] = [round(float(ps["max_mis_transport_M_ab"]), 6) for ps in per_seed_snaps]
        trajectory_records.append(agg)

    if 0 in ckpt_set:
        record_checkpoint(0)

    for step in range(1, total_steps + 1):
        opt.zero_grad()
        h1 = F.relu(torch.bmm(X_tr_b, W1) + b1)
        h2 = F.relu(torch.bmm(h1, W2) + b2)
        logits = torch.bmm(h2, W3) + b3
        loss = F.cross_entropy(logits.reshape(-1, k_cw), y_tr_flat, reduction="sum") / float(n_tr)
        loss.backward()
        opt.step()

        if step in ckpt_set:
            record_checkpoint(step)

    t0_rec = trajectory_records[0]
    tf_rec = trajectory_records[-1]
    crossover_step: Optional[int] = None
    for rec in trajectory_records:
        if rec["held_out_acc_mean"] >= 0.80:
            crossover_step = int(rec["step"])
            break

    return {
        "summary": {
            "t0_held_out_acc_mean": t0_rec["held_out_acc_mean"],
            "final_held_out_acc_mean": tf_rec["held_out_acc_mean"],
            "final_held_out_acc_std": tf_rec["held_out_acc_std"],
            "t0_ntk_held_out_acc_mean": t0_rec["ntk_t_held_out_acc_mean"],
            "final_ntk_held_out_acc_mean": tf_rec["ntk_t_held_out_acc_mean"],
            "first_step_reaching_80pct_held_out_acc": crossover_step,
            "final_kernel_drift_rel_fro_mean": tf_rec["kernel_drift_rel_fro_mean"],
            "final_kernel_cosine_dist_mean": tf_rec["kernel_cosine_dist_mean"],
            "t0_to_final_ckta": [t0_rec["ckta_mean"], tf_rec["ckta_mean"]],
            "t0_to_final_gte_centered": [t0_rec["gte_centered_mean"], tf_rec["gte_centered_mean"]],
            "t0_to_final_kcg": [t0_rec["kcg_mean"], tf_rec["kcg_mean"]],
            "t0_to_final_tri_centered": [t0_rec["tri_centered_mean"], tf_rec["tri_centered_mean"]],
            "t0_to_final_repair_cost": [
                t0_rec["repair_cost_centered_mean"],
                tf_rec["repair_cost_centered_mean"],
            ],
            "t0_to_final_max_mis_transport_M_ab": [
                t0_rec["max_mis_transport_M_ab_mean"],
                tf_rec["max_mis_transport_M_ab_mean"],
            ],
            "t0_to_final_mean_margin": [t0_rec["mean_margin_mean"], tf_rec["mean_margin_mean"]],
        },
        "checkpoints": trajectory_records,
    }


def run_experiment(
    out_dir: str = DEFAULT_OUT_DIR,
    num_seeds: int = 8,
    hidden_dim: int = 128,
    total_steps: int = 1000,
    lr: float = 0.008,
    seed: int = 20261210,
) -> Dict[str, Any]:
    t0 = time.time()
    out_path = pathlib.Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    autograd_rel_err = verify_empirical_ntk_against_autograd(device=device)
    print(
        f"[I03-R1 DYNAMIC NTK] device={device} | autograd_ntk_check_rel_err={autograd_rel_err:.2e} "
        f"| seeds={num_seeds}, steps={total_steps}"
    )

    ckpts = sorted(set([c for c in DEFAULT_CHECKPOINTS if c <= total_steps] + [0, total_steps]))
    channels_out: Dict[str, Any] = {}
    highlights: Dict[str, Any] = {}

    for n, d, k_cw in ((7, 2, 10), (5, 3, 10)):
        ch_key = f"C{n}_d{d}_K{k_cw}"
        ch_info, reps_act = build_three_target_representations(n=n, d=d, k_cw=k_cw)
        in_dim = ch_info["feat_dim"]

        # Shared 8-seed initialization across all 3 representations!
        torch.manual_seed(seed + 101 * n + 37 * d)
        if device.type == "cuda":
            torch.cuda.manual_seed_all(seed + 101 * n + 37 * d)

        init_weights = (
            torch.randn((num_seeds, in_dim, hidden_dim), device=device) / math.sqrt(in_dim),
            torch.zeros((num_seeds, 1, hidden_dim), device=device),
            torch.randn((num_seeds, hidden_dim, hidden_dim), device=device) / math.sqrt(hidden_dim),
            torch.zeros((num_seeds, 1, hidden_dim), device=device),
            torch.randn((num_seeds, hidden_dim, k_cw), device=device) / math.sqrt(hidden_dim),
            torch.zeros((num_seeds, 1, k_cw), device=device),
        )

        rep_results: Dict[str, Any] = {}
        ch_hl: Dict[str, Any] = {}
        for r_name, X_act_np in reps_act.items():
            res_r = train_and_track_dynamic_ntk(
                X_act_np=X_act_np,
                ch_info=ch_info,
                init_weights=init_weights,
                checkpoints=ckpts,
                total_steps=total_steps,
                lr=lr,
                device=device,
            )
            rep_results[r_name] = res_r
            s = res_r["summary"]
            ch_hl[r_name] = s
            print(
                f"  [{ch_key} | {r_name:16s}] Acc(0->final)={s['t0_held_out_acc_mean']:.3f}->{s['final_held_out_acc_mean']:.4f} "
                f"(NTK_t: {s['t0_ntk_held_out_acc_mean']:.3f}->{s['final_ntk_held_out_acc_mean']:.4f}) | "
                f"D_K={s['final_kernel_drift_rel_fro_mean']:.3f} | "
                f"GTE={s['t0_to_final_gte_centered'][0]:.3f}->{s['t0_to_final_gte_centered'][1]:.3f} | "
                f"C_rep={s['t0_to_final_repair_cost'][0]:.2f}->{s['t0_to_final_repair_cost'][1]:.2f} | "
                f"M_ab_max={s['t0_to_final_max_mis_transport_M_ab'][0]:.3f}->{s['t0_to_final_max_mis_transport_M_ab'][1]:.3f}"
            )

        channels_out[ch_key] = {
            "channel_spec": {
                "n": n,
                "d": d,
                "num_states": ch_info["num_states"],
                "feat_dim": ch_info["feat_dim"],
                "num_classes": k_cw,
                "n_train": ch_info["n_train"],
                "n_unseen": ch_info["n_unseen"],
            },
            "representations": rep_results,
        }
        highlights[ch_key] = ch_hl

    payload = {
        "experiment_id": "I03_R1_DYNAMIC_NTK_LAZY_RICH_REVERSAL_TRAJECTORY",
        "device": str(device),
        "t4_cusolver_cpu_fallback_installed": True,
        "autograd_empirical_ntk_self_check_rel_err": autograd_rel_err,
        "config": {
            "num_seeds": num_seeds,
            "hidden_dim": hidden_dim,
            "total_steps": total_steps,
            "lr": lr,
            "checkpoints": ckpts,
            "seed": seed,
        },
        "total_elapsed_sec": round(time.time() - t0, 3),
        "highlights": highlights,
        "channels": channels_out,
    }

    dest = out_path / "i03_r1_dynamic_ntk.json"
    dest.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[I03-R1] Completed in {payload['total_elapsed_sec']}s -> saved {dest}")
    return payload


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Project JANUS Sprint 03 - I03-R1 Dynamic NTK Trajectory")
    parser.add_argument("--out-dir", type=str, default=DEFAULT_OUT_DIR)
    parser.add_argument("--num-seeds", type=int, default=8)
    parser.add_argument("--hidden-dim", type=int, default=128)
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--lr", type=float, default=0.008)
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
        lr=args.lr,
        seed=args.seed,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
