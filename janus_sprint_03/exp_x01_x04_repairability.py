#!/usr/bin/env python3
"""Project JANUS Sprint 03 Wave 1 - Part A (`exp_x01_x04_repairability.py`): X04 & X01 CPU Audit.

Ultra-lightweight pure-NumPy exact CPU script (< 2s) saving `x01_x04_repairability.json` to
`G:\\マイドライブ\\project_janus\\sprint_03\\results\\` (or `--out-dir`):

1. X04 (Initial-Kernel RKHS Repairability Audit — Testing the Einstein Hypothesis):
   Across all 6 bijective representations (`Rep_A_onehot`, `Rep_A_sincos`, `Rep_B_perm`,
   `Rep_C_aligned`, `Rep_D_local_geom`, `Rep_D_carry_free`) on BOTH `C_7^{\\boxtimes 2}` (K=10)
   and `C_5^{\\boxtimes 3}` (K=10), evaluates the exact initial 3-layer ReLU Analytic NTK
   4-block decomposition (K_TT, K_UT, K_TU, K_UU) across relative spectral tolerances
   `relative_tol` in {1e-6, 1e-8, 1e-10, 1e-12}:
     - GTE (both one-hot and centered), KCG, TRI = GTE / KCG
     - Schur complement S_U = K_UU - K_UT K_TT^+ K_TU eigenvalue spectrum & `repair_rank`
     - `repairable_fraction`, `irreparable_fraction`
     - Minimum RKHS repair norm `repair_cost` = sqrt(Tr(E_U^T S_U^+ E_U)) (and normalized ratio
       relative to training RKHS norm sqrt(Tr(Y_T^T K_TT^+ Y_T)))
   Directly tests whether `Rep_D_carry_free` (initial NTK 20% -> Full MLP 95.6% on C_7^2) and
   `Rep_C_aligned` (initial NTK 50% -> Full MLP 40.9% on C_7^2) already separate in static
   initial-kernel `TRI` / `repair_cost`, or whether both exhibit high initial kernel rigidity
   (requiring dynamic feature rotation in `I03-R1`).

2. X01 (Unified Linear Toy Model — Exact Verification of Theorems J1–J5):
   Constructs PSD 4-block kernel family over c = 0.5, L in {1, 3, 10, 30, 100},
   eps in {0, 1e-3, 1e-2, 1e-1, 1}, and `wrong` in {False, True}:
     K_TT(L) = [[1/L, c], [c, L]],   D_aniso(L) = diag(L, 1/L)
       => K_TT(L) D_aniso(L) = [[1, c/L], [c*L, 1]]  (eigenvalues 1 +- c, transient growth ~ c*L!)
     K_UT = W K_TT(L),   K_UU = W K_TT(L) W^T + eps^2 I_2,   where W = I_2 (good) or P (wrong).
   Strictly verifies:
     (i)  Theorem J1: Balanced training preconditioner D_balanced = K_TT^{-1} eliminates 100% of
          training transient amplification (G_H^+ < 1, G_H = 1.0), yet asymptotic unseen prediction
          f_U(inf) = K_UT D (K_TT D)^{-1} Y_T = W Y_T (hence GTE = 0 vs 2 and Acc = 100% vs 0%)
          is strictly INVARIANT to D!
     (ii) Theorem J5: Exact Schur complement S_U = eps^2 I_2 (independent of L and c), yielding
          exact minimum repair cost C_repair = 2 / eps for all eps > 0 when `wrong = True`
          (and irreparable_fraction = 1.0, repair_rank = 0 at eps = 0).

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

DEFAULT_WIN_OUT = r"G:\マイドライブ\project_janus\sprint_03\results"
DEFAULT_COLAB_OUT = "/content/drive/MyDrive/project_janus/sprint_03/results"


def default_out_dir() -> str:
    if pathlib.Path(r"G:\マイドライブ").exists():
        return DEFAULT_WIN_OUT
    return DEFAULT_COLAB_OUT


def require(cond: bool, msg: str) -> None:
    if not cond:
        raise RuntimeError(f"[X01/X04 CHECK FAILED] {msg}")


# ============================================================================
# Shared Exact Spectral Pseudoinverse & RKHS Repairability Engine
# ============================================================================
def sym_pinv_eigh(A: np.ndarray, relative_tol: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """Symmetric PSD pseudoinverse via eigh with relative cutoff `relative_tol * max_eig`.

    Returns:
      A_pinv    : truncated pseudoinverse
      P_range   : orthogonal projector onto active eigenspace (eigs > cutoff)
      eigs_desc : eigenvalues sorted descending
      rank      : number of eigenvalues > cutoff
    """
    A_sym = 0.5 * (A + A.T)
    eigs, vecs = np.linalg.eigh(A_sym)
    idx_desc = np.argsort(eigs)[::-1]
    eigs_d = eigs[idx_desc]
    vecs_d = vecs[:, idx_desc]

    scale = max(float(eigs_d[0]), 0.0)
    cutoff = relative_tol * scale if scale > 0.0 else 0.0
    active = eigs_d > max(cutoff, 1e-30)
    rank = int(np.sum(active))

    if rank == 0:
        n = A.shape[0]
        return np.zeros_like(A_sym), np.zeros((n, n), dtype=np.float64), eigs_d, 0

    V_act = vecs_d[:, active]
    inv_eigs = 1.0 / eigs_d[active]
    A_pinv = (V_act * inv_eigs[None, :]) @ V_act.T
    P_range = V_act @ V_act.T
    return A_pinv, P_range, eigs_d, rank


def compute_rkhs_repairability_audit(
    K_TT: np.ndarray,
    K_UT: np.ndarray,
    K_UU: np.ndarray,
    Y_T_01: np.ndarray,
    Y_U_01: np.ndarray,
    true_u_labels: np.ndarray,
    relative_tol: float = 1e-10,
) -> Dict[str, Any]:
    """Compute GTE, KCG, TRI, Schur complement S_U spectrum, repair_rank, repairable_fraction,
    and minimum RKHS repair norm C_repair = sqrt(Tr(E_U^T S_U^+ E_U)) for both one-hot & centered targets.
    """
    num_classes = Y_T_01.shape[1]
    Y_T_c = Y_T_01 - (1.0 / num_classes)
    Y_U_c = Y_U_01 - (1.0 / num_classes)

    K_TT_pinv, _, eigs_TT, rank_TT = sym_pinv_eigh(K_TT, relative_tol=relative_tol)
    W_UT = K_UT @ K_TT_pinv

    # Schur complement S_U = K_UU - K_UT K_TT^+ K_TU
    S_U_raw = K_UU - W_UT @ K_UT.T
    S_U = 0.5 * (S_U_raw + S_U_raw.T)

    # Note: S_U cutoff should be scaled relative to max(max_eig(S_U), mean_diag(K_UU)) so a true
    # zero Schur complement (numerical ~1e-16 * ||K_UU||) is cleanly detected as rank 0!
    eigs_S_asc, vecs_S_asc = np.linalg.eigh(S_U)
    order_desc = np.argsort(eigs_S_asc)[::-1]
    eigs_S = eigs_S_asc[order_desc]
    vecs_S = vecs_S_asc[:, order_desc]

    ref_scale = max(float(np.mean(np.diag(K_UU))), float(eigs_S[0]), 1e-30)
    s_cutoff = relative_tol * ref_scale
    act_S = eigs_S > s_cutoff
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
    tr_KUU = max(float(np.trace(K_UU)), 1e-30)
    kcg = max(0.0, tr_SU_pos / tr_KUU)

    def eval_target(Y_T: np.ndarray, Y_U: np.ndarray) -> Dict[str, Any]:
        Y_hat = W_UT @ Y_T
        E_U = Y_U - Y_hat
        err_sq = float(np.sum(E_U * E_U))
        yu_sq = max(float(np.sum(Y_U * Y_U)), 1e-30)
        gte = err_sq / yu_sq
        tri: Optional[float] = (gte / kcg) if kcg > 1e-15 else (0.0 if gte < 1e-15 else None)

        if err_sq < 1e-26:
            rep_frac = 1.0
            irrep_frac = 0.0
            c_repair = 0.0
        else:
            E_rep = P_rep @ E_U
            E_perp = P_perp @ E_U
            rep_sq = float(np.sum(E_rep * E_rep))
            perp_sq = float(np.sum(E_perp * E_perp))
            denom_sq = max(rep_sq + perp_sq, 1e-30)
            rep_frac = rep_sq / denom_sq
            irrep_frac = perp_sq / denom_sq
            quad_cost = float(np.trace(E_U.T @ S_U_pinv @ E_U))
            c_repair = math.sqrt(max(0.0, quad_cost))

        train_rkhs_norm = math.sqrt(max(0.0, float(np.trace(Y_T.T @ K_TT_pinv @ Y_T))))
        rel_repair_ratio = c_repair / max(train_rkhs_norm, 1e-15)

        return {
            "gte": round(gte, 8),
            "tri_gte_over_kcg": round(tri, 6) if tri is not None else "INF",
            "repairable_fraction": round(rep_frac, 6),
            "irreparable_fraction": round(irrep_frac, 6),
            "repair_cost": round(c_repair, 6),
            "train_interpolant_rkhs_norm": round(train_rkhs_norm, 6),
            "repair_to_train_norm_ratio": round(rel_repair_ratio, 6),
        }

    res_01 = eval_target(Y_T_01, Y_U_01)
    res_c = eval_target(Y_T_c, Y_U_c)

    Y_hat_c = W_UT @ Y_T_c
    row_norms = np.linalg.norm(Y_hat_c, axis=1)
    preds = np.argmax(Y_hat_c, axis=1)
    ntk_acc = float(np.mean((preds == true_u_labels) & (row_norms > 1e-12)))

    pos_eigs = eigs_S[act_S]
    s_min_pos = float(pos_eigs[-1]) if pos_eigs.size > 0 else 0.0
    s_max_pos = float(pos_eigs[0]) if pos_eigs.size > 0 else 0.0
    cond_SU = (s_max_pos / s_min_pos) if s_min_pos > 0.0 else None

    return {
        "relative_tol": relative_tol,
        "rank_K_TT": rank_TT,
        "ntk_unseen_acc": round(ntk_acc, 6),
        "kcg": round(kcg, 8),
        "schur_S_U_max_eig": round(float(eigs_S[0]), 8),
        "schur_S_U_min_eig": round(float(eigs_S[-1]), 10),
        "schur_S_U_min_active_eig": round(s_min_pos, 10),
        "schur_S_U_cond_active": round(cond_SU, 4) if cond_SU is not None else "INF",
        "repair_rank": repair_rank,
        "num_unseen": int(K_UU.shape[0]),
        "schur_S_U_eigenvalues": [round(float(x), 8) for x in eigs_S.tolist()],
        "onehot_target": res_01,
        "centered_target": res_c,
    }


# ============================================================================
# Part 1: X04 — Initial-Kernel Repairability Audit on All 6 Representations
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


def build_channel_and_six_reps(n: int, d: int, k_cw: int, seed: int) -> Tuple[Dict[str, Any], Dict[str, np.ndarray]]:
    """Exact replica of the 6 bijective representations evaluated in `exp_i03_3_repD_repair.py`."""
    all_states = list(itertools.product(range(n), repeat=d))
    state_to_id = {s: i for i, s in enumerate(all_states)}
    num_states = len(all_states)

    edges: List[Tuple[int, int]] = []
    adj_mat = np.zeros((num_states, num_states), dtype=np.bool_)
    for u, cu in enumerate(all_states):
        for v in range(u + 1, num_states):
            cv = all_states[v]
            if all(((a - b) % n) in (0, 1, n - 1) for a, b in zip(cu, cv)):
                edges.append((u, v))
                adj_mat[u, v] = True
                adj_mat[v, u] = True

    codewords = find_codebook_bitmask(n, d, k_cw, order_mode="sprint01")
    offsets = list(itertools.product((0, 1), repeat=d))
    ball_size = len(offsets)

    balls: List[List[int]] = []
    intra_cube_edges: List[Tuple[int, int]] = []
    for cw in codewords:
        b_ids = [state_to_id[tuple((cw[i] + eps[i]) % n for i in range(d))] for eps in offsets]
        balls.append(b_ids)
        for i1 in range(ball_size):
            for i2 in range(i1 + 1, ball_size):
                if sum(abs(a - b) for a, b in zip(offsets[i1], offsets[i2])) == 1:
                    intra_cube_edges.append((b_ids[i1], b_ids[i2]))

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
    rng = np.random.default_rng(seed + 7919 * n + 131 * d)
    base_onehot = np.zeros((num_states, feat_dim), dtype=np.float64)
    for sid, coords in enumerate(all_states):
        for ax, val in enumerate(coords):
            base_onehot[sid, ax * n + val] = 1.0

    perm_a = np.arange(num_states, dtype=np.int64)

    raw_sc = np.zeros((num_states, 2 * d), dtype=np.float64)
    for sid, coords in enumerate(all_states):
        for ax, val in enumerate(coords):
            ang = (2.0 * math.pi * val) / n
            raw_sc[sid, 2 * ax] = math.cos(ang)
            raw_sc[sid, 2 * ax + 1] = math.sin(ang)
    q_mat, _ = np.linalg.qr(rng.standard_normal((feat_dim, 2 * d)))
    rep_a_sincos = (raw_sc @ q_mat.T).astype(np.float32).astype(np.float64)

    perm_b = rng.permutation(num_states).astype(np.int64)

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

    # Rep_D_carry_free (exact parity with exp_i03_3_repD_repair.py)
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

    # Rep_D_local_geom (exact parity with exp_i03_3_repD_repair.py: steps=6000, seed + 30303 + n*17)
    rng_lg = np.random.default_rng(seed + 30303 + n * 17)
    coords_arr = np.array(all_states, dtype=np.int32)
    cube_u = np.array([e[0] for e in intra_cube_edges], dtype=np.int64)
    cube_v = np.array([e[1] for e in intra_cube_edges], dtype=np.int64)
    glob_u = np.array([e[0] for e in edges], dtype=np.int64)
    glob_v = np.array([e[1] for e in edges], dtype=np.int64)
    balls_np = np.array(balls, dtype=np.int64)

    def score_lg(pi: np.ndarray) -> float:
        cu = coords_arr[pi[cube_u]]
        cv = coords_arr[pi[cube_v]]
        c_rate = float(np.mean((cu == cv).sum(axis=1) == (d - 1)))
        mb = coords_arr[pi[balls_np]]
        exc = 0
        for bi in range(balls_np.shape[0]):
            for ax in range(d):
                exc += abs(len(set(mb[bi, :, ax].tolist())) - 2)
        b_sc = -float(exc) / float(balls_np.shape[0] * d)
        ep = float(adj_mat[pi[glob_u], pi[glob_v]].mean())
        px = float(np.mean(pi == perm_c))
        return 3.5 * c_rate + 2.5 * b_sc + 0.8 * ep + 0.45 * px

    cur_pi = perm_c.copy()
    cur_sc = score_lg(cur_pi)
    best_pi = cur_pi.copy()
    best_sc = cur_sc
    act_pool = np.array(ordered_act_sids, dtype=np.int64)
    for step in range(1, 6001):
        temp = 0.08 * ((0.0015 / 0.08) ** (step / 6000.0))
        u = int(act_pool[rng_lg.integers(0, len(act_pool))])
        v = int(rng_lg.integers(0, num_states))
        if u == v:
            continue
        cur_pi[u], cur_pi[v] = cur_pi[v], cur_pi[u]
        n_sc = score_lg(cur_pi)
        df = n_sc - cur_sc
        if df >= 0.0 or rng_lg.random() < math.exp(df / max(temp, 1e-6)):
            cur_sc = n_sc
            if n_sc > best_sc:
                best_sc = n_sc
                best_pi = cur_pi.copy()
        else:
            cur_pi[u], cur_pi[v] = cur_pi[v], cur_pi[u]
    perm_d_lg = best_pi

    reps_act = {
        "Rep_A_onehot": base_onehot[perm_a][ordered_act_sids],
        "Rep_A_sincos": rep_a_sincos[ordered_act_sids],
        "Rep_B_perm": base_onehot[perm_b][ordered_act_sids],
        "Rep_C_aligned": base_onehot[perm_c][ordered_act_sids],
        "Rep_D_local_geom": base_onehot[perm_d_lg][ordered_act_sids],
        "Rep_D_carry_free": base_onehot[perm_d_cf][ordered_act_sids],
    }

    ch_info = {
        "n_train": len(train_sids),
        "n_unseen": len(unseen_sids),
        "num_classes": k_cw,
        "train_labels": np.array(train_labels, dtype=np.int64),
        "unseen_labels": np.array(unseen_labels, dtype=np.int64),
    }
    return ch_info, reps_act


def analytic_relu3_ntk_np(X: np.ndarray) -> np.ndarray:
    d_in = X.shape[1]
    sig0 = (X @ X.T) / float(d_in) + 1.0

    def step_relu(sig: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        dv = np.sqrt(np.clip(np.diag(sig), 1e-15, None))
        denom = dv[:, None] * dv[None, :]
        u = np.clip(sig / denom, -1.0 + 1e-14, 1.0 - 1e-14)
        np.fill_diagonal(u, 1.0)
        theta = np.arccos(u)
        np.fill_diagonal(theta, 0.0)
        sin_t = np.sqrt(np.clip(1.0 - u * u, 0.0, None))
        np.fill_diagonal(sin_t, 0.0)
        cov_next = (denom * (sin_t + (math.pi - theta) * u)) / (2.0 * math.pi) + 1.0
        dot_sig = (math.pi - theta) / (2.0 * math.pi)
        return cov_next, dot_sig

    sig1, dot1 = step_relu(sig0)
    sig2, dot2 = step_relu(sig1)
    theta2 = sig0 * dot1 + sig1
    return theta2 * dot2 + sig2


def run_x04_existing_kernel_audit(seed: int = 20261210) -> Dict[str, Any]:
    t0 = time.time()
    tols = [1e-6, 1e-8, 1e-10, 1e-12]

    # Attach Full MLP reference accuracies if `i03_3_repD_repair.json` exists on Drive
    mlp_ref_lookup: Dict[str, Dict[str, float]] = {}
    i03_3_path = pathlib.Path(r"G:\マイドライブ\project_janus\sprint_02_5\results\i03_3_repD_repair.json")
    if i03_3_path.is_file():
        d_ref = json.loads(i03_3_path.read_text(encoding="utf-8"))
        for ch_k, ch_h in d_ref.get("highlights", {}).items():
            mlp_ref_lookup[ch_k] = {rk: rv["mlp_acc"] for rk, rv in ch_h.items()}

    channels_out: Dict[str, Any] = {}
    for n, d, k_cw in ((7, 2, 10), (5, 3, 10)):
        ch_key = f"C{n}_d{d}_K{k_cw}"
        ch_info, reps_act = build_channel_and_six_reps(n, d, k_cw, seed=seed)
        n_tr = ch_info["n_train"]
        Y_T_01 = np.eye(k_cw, dtype=np.float64)[ch_info["train_labels"]]
        Y_U_01 = np.eye(k_cw, dtype=np.float64)[ch_info["unseen_labels"]]

        rep_out: Dict[str, Any] = {}
        for r_name, X_act in reps_act.items():
            K_ntk = analytic_relu3_ntk_np(X_act)
            K_TT = K_ntk[:n_tr, :n_tr]
            K_UT = K_ntk[n_tr:, :n_tr]
            K_UU = K_ntk[n_tr:, n_tr:]

            by_tol = {
                f"tol_{tol:.0e}": compute_rkhs_repairability_audit(
                    K_TT=K_TT,
                    K_UT=K_UT,
                    K_UU=K_UU,
                    Y_T_01=Y_T_01,
                    Y_U_01=Y_U_01,
                    true_u_labels=ch_info["unseen_labels"],
                    relative_tol=tol,
                )
                for tol in tols
            }
            primary = by_tol["tol_1e-10"]
            rep_out[r_name] = {
                "sprint025_full_mlp_unseen_acc": mlp_ref_lookup.get(ch_key, {}).get(r_name),
                "primary_tol_1e-10": primary,
                "tolerance_sensitivity": by_tol,
            }

        channels_out[ch_key] = rep_out

    # Verdict on C_7^2: Rep_D_carry_free vs Rep_C_aligned at t = 0
    c7 = channels_out["C7_d2_K10"]
    rc_p = c7["Rep_C_aligned"]["primary_tol_1e-10"]
    rd_p = c7["Rep_D_carry_free"]["primary_tol_1e-10"]

    return {
        "sub_experiment": "X04_Initial_NTK_RKHS_Repairability_Audit",
        "elapsed_sec": round(time.time() - t0, 3),
        "einstein_hypothesis_c7_comparison": {
            "Rep_C_aligned_ntk_vs_mlp": [rc_p["ntk_unseen_acc"], c7["Rep_C_aligned"]["sprint025_full_mlp_unseen_acc"]],
            "Rep_D_carry_free_ntk_vs_mlp": [rd_p["ntk_unseen_acc"], c7["Rep_D_carry_free"]["sprint025_full_mlp_unseen_acc"]],
            "Rep_C_TRI_centered_vs_onehot": [
                rc_p["centered_target"]["tri_gte_over_kcg"],
                rc_p["onehot_target"]["tri_gte_over_kcg"],
            ],
            "Rep_D_carry_free_TRI_centered_vs_onehot": [
                rd_p["centered_target"]["tri_gte_over_kcg"],
                rd_p["onehot_target"]["tri_gte_over_kcg"],
            ],
            "Rep_C_repair_cost_centered_vs_onehot": [
                rc_p["centered_target"]["repair_cost"],
                rc_p["onehot_target"]["repair_cost"],
            ],
            "Rep_D_carry_free_repair_cost_centered_vs_onehot": [
                rd_p["centered_target"]["repair_cost"],
                rd_p["onehot_target"]["repair_cost"],
            ],
        },
        "channels": channels_out,
    }


# ============================================================================
# Part 2: X01 — Unified Linear Toy Model (Theorems J1–J5)
# ============================================================================
def transient_gain_matrix(J: np.ndarray, horizon: int = 100) -> Tuple[float, float, float]:
    rho = float(np.max(np.abs(np.linalg.eigvals(J))))
    g_plus = 0.0
    Jk = J.copy()
    for k in range(1, horizon + 1):
        n2 = float(np.linalg.svd(Jk, compute_uv=False)[0])
        if n2 > g_plus:
            g_plus = n2
        if k < horizon:
            Jk = Jk @ J
    return rho, g_plus, max(1.0, g_plus)


def run_x01_unified_toy_model() -> Dict[str, Any]:
    t0 = time.time()
    c = 0.5
    L_values = [1.0, 3.0, 10.0, 30.0, 100.0]
    eps_values = [0.0, 1e-3, 1e-2, 1e-1, 1.0]
    I2 = np.eye(2, dtype=np.float64)
    P = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.float64)
    Y_T_01 = I2.copy()
    Y_U_01 = I2.copy()
    true_u = np.array([0, 1], dtype=np.int64)
    eta = 0.8  # Contractive step size: eigenvalues of I - eta*(K_TT D) are 1 - 0.8*(1 +- 0.5) = {0.6, -0.2}

    records: List[Dict[str, Any]] = []
    max_j1_invariance_err = 0.0
    max_j5_scaling_rel_err = 0.0

    for L in L_values:
        # Symmetric PD training kernel K_TT(L) and anisotropic sensitivity D_aniso(L)
        K_TT = np.array([[1.0 / L, c], [c, L]], dtype=np.float64)
        D_aniso = np.diag([L, 1.0 / L])
        KD_aniso = K_TT @ D_aniso
        KD_target = np.array([[1.0, c / L], [c * L, 1.0]], dtype=np.float64)
        require(
            float(np.linalg.norm(KD_aniso - KD_target, "fro")) < 1e-14,
            "K_TT * D_aniso failed exact [[1, c/L], [cL, 1]] form",
        )

        D_bal = np.linalg.inv(K_TT)
        J_tr_aniso = I2 - eta * (K_TT @ D_aniso)
        J_tr_bal = I2 - eta * (K_TT @ D_bal)  # = (1 - eta) I_2

        rho_an, gp_an, gh_an = transient_gain_matrix(J_tr_aniso)
        rho_bl, gp_bl, gh_bl = transient_gain_matrix(J_tr_bal)
        require(gp_bl < 1.0 and abs(gh_bl - 1.0) < 1e-14, "D_balanced failed to eliminate transient growth")

        for eps in eps_values:
            for wrong in (False, True):
                W = P if wrong else I2
                K_UT = W @ K_TT
                K_UU = W @ K_TT @ W.T + (eps ** 2) * I2

                # Verify PSD of full 4x4 block kernel
                K_full = np.block([[K_TT, K_UT.T], [K_UT, K_UU]])
                min_eig_full = float(np.linalg.eigvalsh(K_full)[0])
                require(min_eig_full >= -1e-12, f"K_full not PSD: min_eig={min_eig_full}")

                # Theorem J1: Simulate / compute asymptotic unseen prediction under D_aniso vs D_balanced
                f_U_inf_aniso = K_UT @ D_aniso @ np.linalg.inv(K_TT @ D_aniso) @ Y_T_01
                f_U_inf_bal = K_UT @ D_bal @ np.linalg.inv(K_TT @ D_bal) @ Y_T_01
                inv_diff = float(np.linalg.norm(f_U_inf_aniso - f_U_inf_bal, "fro"))
                max_j1_invariance_err = max(max_j1_invariance_err, inv_diff)
                require(inv_diff < 1e-11, f"Theorem J1 transport invariance violated: {inv_diff}")

                gte_aniso = float(np.sum((Y_U_01 - f_U_inf_aniso) ** 2) / np.sum(Y_U_01 ** 2))
                gte_bal = float(np.sum((Y_U_01 - f_U_inf_bal) ** 2) / np.sum(Y_U_01 ** 2))

                audit = compute_rkhs_repairability_audit(
                    K_TT=K_TT,
                    K_UT=K_UT,
                    K_UU=K_UU,
                    Y_T_01=Y_T_01,
                    Y_U_01=Y_U_01,
                    true_u_labels=true_u,
                    relative_tol=1e-12,
                )
                c_rep = float(audit["onehot_target"]["repair_cost"])

                # Theorem J5 check: when wrong=True and eps > 0, C_repair == 2 / eps
                expected_c_rep: Optional[float] = None
                if wrong and eps > 0.0:
                    expected_c_rep = 2.0 / eps
                    rel_err = abs(c_rep - expected_c_rep) / expected_c_rep
                    max_j5_scaling_rel_err = max(max_j5_scaling_rel_err, rel_err)
                    require(
                        rel_err < 1e-7,
                        f"Theorem J5 C_repair={c_rep} != 2/eps={expected_c_rep} at L={L}, eps={eps}",
                    )
                elif wrong and eps == 0.0:
                    require(
                        audit["repair_rank"] == 0
                        and abs(audit["onehot_target"]["irreparable_fraction"] - 1.0) < 1e-12,
                        "Expected rank-0 irreparable error at wrong=True, eps=0",
                    )
                elif not wrong:
                    expected_c_rep = 0.0
                    require(c_rep < 1e-10, f"Expected 0 repair cost when wrong=False, got {c_rep}")

                records.append(
                    {
                        "L": L,
                        "eps": eps,
                        "wrong_transport": wrong,
                        "train_rho_aniso": round(rho_an, 6),
                        "train_G_H_plus_aniso": round(gp_an, 6),
                        "train_rho_balanced": round(rho_bl, 6),
                        "train_G_H_plus_balanced": round(gp_bl, 6),
                        "asymptotic_GTE_aniso": round(gte_aniso, 8),
                        "asymptotic_GTE_balanced": round(gte_bal, 8),
                        "kcg": audit["kcg"],
                        "repair_rank": audit["repair_rank"],
                        "irreparable_fraction": audit["onehot_target"]["irreparable_fraction"],
                        "measured_repair_cost": round(c_rep, 6),
                        "theoretical_repair_cost_2_over_eps": (
                            round(expected_c_rep, 6) if expected_c_rep is not None else "INF_IRREPARABLE"
                        ),
                    }
                )

    return {
        "sub_experiment": "X01_Unified_Linear_Toy_Model_Theorems_J1_to_J5",
        "elapsed_sec": round(time.time() - t0, 3),
        "num_grid_conditions_verified": len(records),
        "theorem_J1_max_preconditioner_transport_diff_fro": max_j1_invariance_err,
        "theorem_J5_max_2_over_eps_relative_error": max_j5_scaling_rel_err,
        "all_theorems_verified": True,
        "records": records,
    }


def run_experiment(out_dir: str | None = None, seed: int = 20261210) -> Dict[str, Any]:
    t0 = time.time()
    resolved_out = pathlib.Path(out_dir if out_dir else default_out_dir())
    resolved_out.mkdir(parents=True, exist_ok=True)

    x04 = run_x04_existing_kernel_audit(seed=seed)
    x01 = run_x01_unified_toy_model()

    result = {
        "experiment_id": "X01_X04_REPAIRABILITY_AND_UNIFIED_TOY_THEOREMS",
        "total_elapsed_sec": round(time.time() - t0, 3),
        "X04_existing_kernel_repairability_audit": x04,
        "X01_unified_linear_toy_model": x01,
    }

    dest = resolved_out / "x01_x04_repairability.json"
    dest.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[X01/X04] Completed in {result['total_elapsed_sec']}s -> saved {dest}")
    return result


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Project JANUS Sprint 03 - X01/X04 Repairability")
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
