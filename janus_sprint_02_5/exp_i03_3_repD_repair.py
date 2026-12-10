#!/usr/bin/env python3
"""Project JANUS Sprint 02.5 - Part B (`exp_i03_3_repD_repair.py`): Transport-Aware Representation Repair (`Rep_D`).

Colab GPU Experiment (`I03-3`):
  Tests whether repairing the 1D carry-rollover and Cartesian-box destruction of `Rep_C_aligned`
  restores fixed-NTK transport (collapsing cross-class mis-transport M_{ab}, lowering GTE) AND
  recovers 32-seed Full MLP zero-error unseen-noise generalization on:
    - C_7^{\\boxtimes 2} (49 states, K = 10 codewords, 2x2 balls: 30 train + 10 unseen)
    - C_5^{\\boxtimes 3} (125 states, K = 10 codewords, 2x2x2 balls: 70 train + 10 unseen)

Compared Strictly Bijective Representations (all verified 1-to-1 on Z_n^d, identical R^{d*n} dim):
  1. `Rep_A_onehot`     : Native cyclic coordinate one-hot baseline.
  2. `Rep_A_sincos`     : Native cyclic (cos, sin) isometric embedding baseline.
  3. `Rep_B_perm`       : Random bijection pi in S_{n^d} composed with one-hot.
  4. `Rep_C_aligned`    : 1D base-n lexicographic ball packing (high CKTA, carry-rollover broken).
  5. `Rep_D_carry_free` : Repair A — Non-trivial carry-free Cartesian subcube ball bijection
                          mapping each {0, 1}^d ball homomorphically onto a disjoint 2^d product
                          box in Z_n^d (eliminating 100% of carry-orphan coordinate jumps while
                          displacing >85% of states from Rep_A).
  6. `Rep_D_local_geom` : Repair B — Proximity-constrained local swap repair starting directly
                          from `Rep_C_aligned` (holdout-blind: treats all 2^d states of each ball
                          symmetrically), restoring intra-ball cube-edge fiber sharing and global
                          confusion-edge preservation E(pi) while minimizing Hamming distance from Rep_C.

Includes Colab T4 cuSOLVER safety fallback patch on `torch.linalg.solve` at module load.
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
from typing import Any, Dict, List, Sequence, Tuple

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

DEFAULT_OUT_DIR = "/content/drive/MyDrive/project_janus/sprint_02_5/results"


def require(cond: bool, msg: str) -> None:
    if not cond:
        raise RuntimeError(f"[I03-3 REP-D CHECK FAILED] {msg}")


# ============================================================================
# Channel & Bijection Constructions
# ============================================================================
def find_codebook_bitmask(
    n: int, d: int, target_k: int, order_mode: str = "sprint01"
) -> List[Tuple[int, ...]]:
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
            range(num_v),
            key=lambda idx: sum((k + 2) * coords[idx][k] for k in range(d)) % (n + 2),
        )
    elif order_mode == "carry_free_canonical":
        # Prefer interior non-wrapping box anchors (c_i <= n - 2) first, with reversed axis priority
        # so the resulting 10 disjoint 2^d product boxes maximize non-wrapping cells and differ from C_0!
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
    require(ok and len(sol) == 1, f"Failed to find size-{target_k} packing ({order_mode}) in C_{n}^{d}")
    return [coords[v] for v in range(num_v) if (sol[0] >> v) & 1]


def build_channel_with_cube_edges(n: int, d: int, num_codewords: int) -> Dict[str, Any]:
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

    codewords = find_codebook_bitmask(n, d, num_codewords, order_mode="sprint01")
    offsets = list(itertools.product((0, 1), repeat=d))
    ball_size = len(offsets)

    balls: List[List[int]] = []
    intra_ball_cube_edges: List[Tuple[int, int]] = []
    owner = [-1] * num_states

    for m_idx, cw in enumerate(codewords):
        b_ids: List[int] = []
        for eps in offsets:
            sid = state_to_id[tuple((cw[i] + eps[i]) % n for i in range(d))]
            require(owner[sid] == -1, "Disjointness violated")
            owner[sid] = m_idx
            b_ids.append(sid)
        balls.append(b_ids)
        # Symmetric Hamming-1 edges of {0, 1}^d inside ball m_idx (holdout-blind!)
        for i1 in range(ball_size):
            for i2 in range(i1 + 1, ball_size):
                if sum(abs(a - b) for a, b in zip(offsets[i1], offsets[i2])) == 1:
                    intra_ball_cube_edges.append((b_ids[i1], b_ids[i2]))

    # Order active states cleanly: 0 .. K*(B-1)-1 are training states, last K are unseen corners (classes 0..K-1)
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

    return {
        "name": f"C_{n}^{{\\boxtimes {d}}}",
        "n": n,
        "d": d,
        "num_states": num_states,
        "num_codewords": num_codewords,
        "ball_size": ball_size,
        "all_states": all_states,
        "state_to_id": state_to_id,
        "edges": edges,
        "adj_mat": adj_mat,
        "codewords": codewords,
        "offsets": offsets,
        "balls": balls,
        "intra_ball_cube_edges": intra_ball_cube_edges,
        "ordered_active_sids": train_sids + unseen_sids,
        "train_labels": train_labels,
        "unseen_labels": unseen_labels,
    }


def optimize_local_geom_repair_from_repC(
    perm_c: np.ndarray,
    channel: Dict[str, Any],
    seed: int,
    steps: int = 5000,
) -> np.ndarray:
    """Repair B (`Rep_D_local_geom`): Holdout-blind local swap repair starting from `Rep_C_aligned`.

    Maximizes symmetric intra-ball {0,1}^d cube-edge coordinate sharing (requiring Hamming-1
    neighbors in each noise ball to share d - 1 coordinates in mapped Z_n^d) + global confusion
    edge preservation E(pi), regularized by proximity (staying close to `Rep_C_aligned`!).
    Note: Uses ZERO knowledge of which ball vertex is held out for testing.
    """
    rng = np.random.default_rng(seed + 30303 + channel["n"] * 17)
    num_states = channel["num_states"]
    d = channel["d"]
    coords_arr = np.array(channel["all_states"], dtype=np.int32)  # (S, d)
    adj_mat = channel["adj_mat"]

    cube_u = np.array([e[0] for e in channel["intra_ball_cube_edges"]], dtype=np.int64)
    cube_v = np.array([e[1] for e in channel["intra_ball_cube_edges"]], dtype=np.int64)
    glob_u = np.array([e[0] for e in channel["edges"]], dtype=np.int64)
    glob_v = np.array([e[1] for e in channel["edges"]], dtype=np.int64)

    # Also penalize distinct coordinate values per axis inside each ball (a true 2^d product box uses
    # exactly 2 coordinate values on each of the d axes -> sum of unique counts = 2*d; 1D lines use > 2*d
    # or 1+4 = 5 with orphan jumps!). This is 100% symmetric across all 2^d vertices of each ball!
    balls_np = np.array(channel["balls"], dtype=np.int64)  # (K, 2^d)

    def score_perm(pi: np.ndarray) -> float:
        # 1) Fraction of intra-ball Hamming-1 cube edges whose mapped coords share >= d - 1 axes
        cu = coords_arr[pi[cube_u]]
        cv = coords_arr[pi[cube_v]]
        shared_axes = (cu == cv).sum(axis=1)
        cube_fiber_rate = float(np.mean(shared_axes == (d - 1)))

        # 2) Symmetric Cartesian box compactness across all K balls (target: <= 2 values per axis per ball)
        mapped_balls = coords_arr[pi[balls_np]]  # (K, 2^d, d)
        excess_symbols = 0
        for b_idx in range(balls_np.shape[0]):
            for ax in range(d):
                uniq_cnt = len(set(mapped_balls[b_idx, :, ax].tolist()))
                excess_symbols += abs(uniq_cnt - 2)
        box_score = -float(excess_symbols) / float(balls_np.shape[0] * d)

        # 3) Global confusion-graph edge preservation E(pi)
        e_pi = float(adj_mat[pi[glob_u], pi[glob_v]].mean())

        # 4) Proximity to Rep_C_aligned (fraction of states unchanged from perm_c)
        prox_c = float(np.mean(pi == perm_c))

        return 3.5 * cube_fiber_rate + 2.5 * box_score + 0.8 * e_pi + 0.45 * prox_c

    cur_pi = perm_c.copy()
    cur_sc = score_perm(cur_pi)
    best_pi = cur_pi.copy()
    best_sc = cur_sc

    active_pool = np.array(channel["ordered_active_sids"], dtype=np.int64)
    t_init, t_final = 0.08, 0.0015

    for step in range(1, steps + 1):
        temp = t_init * ((t_final / t_init) ** (step / steps))
        # Bias one endpoint toward active states so swaps focus on repairing ball geometry
        u = int(active_pool[rng.integers(0, len(active_pool))])
        v = int(rng.integers(0, num_states))
        if u == v:
            continue
        cur_pi[u], cur_pi[v] = cur_pi[v], cur_pi[u]
        new_sc = score_perm(cur_pi)
        diff = new_sc - cur_sc
        if diff >= 0.0 or rng.random() < math.exp(diff / max(temp, 1e-6)):
            cur_sc = new_sc
            if new_sc > best_sc:
                best_sc = new_sc
                best_pi = cur_pi.copy()
        else:
            cur_pi[u], cur_pi[v] = cur_pi[v], cur_pi[u]

    return best_pi


def build_six_representations(
    channel: Dict[str, Any], seed: int
) -> Tuple[Dict[str, np.ndarray], Dict[str, Dict[str, Any]]]:
    """Construct all 6 representations and strictly verify 100% bijective injectivity."""
    n = channel["n"]
    d = channel["d"]
    num_states = channel["num_states"]
    all_states = channel["all_states"]
    state_to_id = channel["state_to_id"]
    balls = channel["balls"]
    offsets = channel["offsets"]
    feat_dim = d * n

    rng = np.random.default_rng(seed + 7919 * n + 131 * d)

    base_onehot = np.zeros((num_states, feat_dim), dtype=np.float32)
    for sid, coords in enumerate(all_states):
        for ax, val in enumerate(coords):
            base_onehot[sid, ax * n + val] = 1.0

    # 1. Rep_A_onehot (pi = identity)
    perm_a = np.arange(num_states, dtype=np.int64)

    # 2. Rep_A_sincos
    raw_sc = np.zeros((num_states, 2 * d), dtype=np.float64)
    for sid, coords in enumerate(all_states):
        for ax, val in enumerate(coords):
            ang = (2.0 * math.pi * val) / n
            raw_sc[sid, 2 * ax] = math.cos(ang)
            raw_sc[sid, 2 * ax + 1] = math.sin(ang)
    q_mat, _ = np.linalg.qr(rng.standard_normal((feat_dim, 2 * d)))
    rep_a_sincos = (raw_sc @ q_mat.T).astype(np.float32)

    # 3. Rep_B_perm (exact Sprint 01 RNG draw sequence)
    perm_b = rng.permutation(num_states).astype(np.int64)

    # 4. Rep_C_aligned (1D base-n lexicographic cursor)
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

    # 5. Rep_D_carry_free (Repair A: non-trivial canonical disjoint 2^d Cartesian box packing)
    # Construct canonical target box anchors distinct from the channel's codebook, permute ball order
    # via (3*m + 4) mod K, reverse coordinate axes, and map each {0,1}^d ball homomorphically!
    target_anchors = find_codebook_bitmask(
        n, d, channel["num_codewords"], order_mode="carry_free_canonical"
    )
    k_cw = channel["num_codewords"]
    perm_d_cf = np.full((num_states,), -1, dtype=np.int64)
    used_cf = set()
    for m_idx, b_ids in enumerate(balls):
        tgt_anchor = target_anchors[(3 * m_idx + 4) % k_cw]
        for off_idx, eps in enumerate(offsets):
            # Reversed-axis homomorphic product map preserves 2^d Cartesian box with zero carry break
            eps_perm = tuple(eps[d - 1 - ax] for ax in range(d))
            tgt_coord = tuple((tgt_anchor[ax] + eps_perm[ax]) % n for ax in range(d))
            tgt_sid = state_to_id[tgt_coord]
            require(tgt_sid not in used_cf, "Target Cartesian boxes overlapped in Rep_D_carry_free")
            perm_d_cf[b_ids[off_idx]] = tgt_sid
            used_cf.add(tgt_sid)

    rem_targets = [t for t in range(num_states) if t not in used_cf]
    rem_cursor = 0
    for sid in range(num_states):
        if perm_d_cf[sid] == -1:
            perm_d_cf[sid] = rem_targets[rem_cursor]
            rem_cursor += 1

    # 6. Rep_D_local_geom (Repair B: holdout-blind local swap repair anchored near Rep_C_aligned)
    perm_d_lg = optimize_local_geom_repair_from_repC(perm_c, channel, seed=seed, steps=6000)

    # Structural audit of every permutation-based representation
    glob_u = np.array([e[0] for e in channel["edges"]], dtype=np.int64)
    glob_v = np.array([e[1] for e in channel["edges"]], dtype=np.int64)
    cube_u = np.array([e[0] for e in channel["intra_ball_cube_edges"]], dtype=np.int64)
    cube_v = np.array([e[1] for e in channel["intra_ball_cube_edges"]], dtype=np.int64)
    coords_arr = np.array(all_states, dtype=np.int32)
    adj_mat = channel["adj_mat"]

    perm_map = {
        "Rep_A_onehot": perm_a,
        "Rep_B_perm": perm_b,
        "Rep_C_aligned": perm_c,
        "Rep_D_carry_free": perm_d_cf,
        "Rep_D_local_geom": perm_d_lg,
    }

    rep_features: Dict[str, np.ndarray] = {}
    rep_meta: Dict[str, Dict[str, Any]] = {}

    for r_name, pi in perm_map.items():
        require(
            bool(np.all(np.sort(pi) == perm_a)),
            f"{r_name} is NOT a valid bijection on Z_{n}^{d}!",
        )
        rep_features[r_name] = base_onehot[pi]
        e_pi = float(adj_mat[pi[glob_u], pi[glob_v]].mean())
        cu = coords_arr[pi[cube_u]]
        cv = coords_arr[pi[cube_v]]
        cube_fiber_pres = float(np.mean((cu == cv).sum(axis=1) == (d - 1)))

        # Count how many balls have 100% Cartesian marginal coverage for EVERY vertex of the ball
        cartesian_covered_balls = 0
        for b_ids in balls:
            b_coords = coords_arr[pi[np.array(b_ids, dtype=np.int64)]]  # (2^d, d)
            all_vertices_covered = True
            for v_i in range(len(b_ids)):
                other_coords = np.delete(b_coords, v_i, axis=0)
                for ax in range(d):
                    if b_coords[v_i, ax] not in set(other_coords[:, ax].tolist()):
                        all_vertices_covered = False
                        break
                if not all_vertices_covered:
                    break
            if all_vertices_covered:
                cartesian_covered_balls += 1

        rep_meta[r_name] = {
            "is_verified_bijection": True,
            "edge_preservation_E_pi": round(e_pi, 6),
            "intra_ball_cube_edge_fiber_sharing": round(cube_fiber_pres, 6),
            "balls_with_full_marginal_coverage_out_of_K": cartesian_covered_balls,
            "hamming_fraction_diff_from_RepA": round(float(np.mean(pi != perm_a)), 4),
            "hamming_fraction_diff_from_RepC": round(float(np.mean(pi != perm_c)), 4),
        }

    # Add Rep_A_sincos (verify row-uniqueness injectivity)
    uniq_sc = np.unique(np.round(rep_a_sincos, decimals=5), axis=0)
    require(uniq_sc.shape[0] == num_states, "Rep_A_sincos failed injectivity check")
    rep_features["Rep_A_sincos"] = rep_a_sincos
    rep_meta["Rep_A_sincos"] = {
        "is_verified_bijection": True,
        "edge_preservation_E_pi": 1.0,
        "intra_ball_cube_edge_fiber_sharing": 1.0,
        "balls_with_full_marginal_coverage_out_of_K": channel["num_codewords"],
        "hamming_fraction_diff_from_RepA": 0.0,
        "hamming_fraction_diff_from_RepC": round(float(np.mean(perm_a != perm_c)), 4),
    }

    ordered_names = [
        "Rep_A_onehot",
        "Rep_A_sincos",
        "Rep_B_perm",
        "Rep_C_aligned",
        "Rep_D_carry_free",
        "Rep_D_local_geom",
    ]
    return {k: rep_features[k] for k in ordered_names}, {k: rep_meta[k] for k in ordered_names}


# ============================================================================
# Fixed NTK (4-Block + 10x10 Transport Matrix) & 32-Seed Full MLP Evaluators
# ============================================================================
def analytic_relu3_ntk_gpu(X: torch.Tensor) -> torch.Tensor:
    """Exact float64 infinite-width 3-layer ReLU NTK on GPU for X of shape (N, D)."""
    d_in = X.shape[1]
    sig0 = (X @ X.T) / float(d_in) + 1.0

    def step_relu(sig: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        dv = torch.sqrt(torch.clamp(torch.diagonal(sig), min=1e-15))
        denom = dv.unsqueeze(1) * dv.unsqueeze(0)
        u = torch.clamp(sig / denom, -1.0 + 1e-14, 1.0 - 1e-14)
        eye_b = torch.eye(sig.shape[0], dtype=torch.bool, device=sig.device)
        theta = torch.where(eye_b, torch.zeros_like(u), torch.acos(u))
        sin_t = torch.where(eye_b, torch.zeros_like(u), torch.sqrt(torch.clamp(1.0 - u * u, min=0.0)))
        cov_next = (denom * (sin_t + (math.pi - theta) * u)) / (2.0 * math.pi) + 1.0
        dot_sig = (math.pi - theta) / (2.0 * math.pi)
        return cov_next, dot_sig

    sig1, dot1 = step_relu(sig0)
    sig2, dot2 = step_relu(sig1)
    theta2 = sig0 * dot1 + sig1
    return theta2 * dot2 + sig2


def evaluate_ntk_and_transport_matrix(
    X_act_np: np.ndarray,
    train_labels: Sequence[int],
    unseen_labels: Sequence[int],
    num_classes: int,
    device: torch.device,
    ridge: float = 1e-7,
) -> Dict[str, Any]:
    n_tr = len(train_labels)
    n_un = len(unseen_labels)
    n_tot = n_tr + n_un
    labels_all = np.array(list(train_labels) + list(unseen_labels), dtype=np.int64)

    X_64 = torch.tensor(X_act_np, dtype=torch.float64, device=device)
    K_np = analytic_relu3_ntk_gpu(X_64).detach().cpu().numpy()

    Y_oh = np.eye(num_classes, dtype=np.float64)[labels_all]
    Y_c = Y_oh - (1.0 / num_classes)
    M_01 = Y_oh @ Y_oh.T
    M_c = Y_c @ Y_c.T
    H = np.eye(n_tot, dtype=np.float64) - (1.0 / n_tot)
    Kc = H @ K_np @ H
    Mcc = H @ M_c @ H

    kta_signed = float(np.sum(K_np * M_c) / (np.linalg.norm(K_np, "fro") * np.linalg.norm(M_c, "fro")))
    kta_01 = float(np.sum(K_np * M_01) / (np.linalg.norm(K_np, "fro") * np.linalg.norm(M_01, "fro")))
    ckta = float(np.sum(Kc * Mcc) / (np.linalg.norm(Kc, "fro") * np.linalg.norm(Mcc, "fro")))

    K_TT = K_np[:n_tr, :n_tr]
    K_UT = K_np[n_tr:, :n_tr]
    K_UU = K_np[n_tr:, n_tr:]
    W_UT = K_UT @ np.linalg.solve(K_TT + ridge * np.eye(n_tr), np.eye(n_tr))

    Y_T_01 = Y_oh[:n_tr]
    Y_U_01 = Y_oh[n_tr:]  # I_K since unseen points are ordered 0..K-1
    Y_T_c = Y_c[:n_tr]
    Y_U_c = Y_c[n_tr:]

    M_trans_01 = W_UT @ Y_T_01  # (K, K) inter-class transport matrix!
    Y_U_hat_c = W_UT @ Y_T_c

    gte_onehot = float(np.sum((Y_U_01 - M_trans_01) ** 2) / np.sum(Y_U_01 ** 2))
    gte_centered = float(np.sum((Y_U_c - Y_U_hat_c) ** 2) / np.sum(Y_U_c ** 2))
    kcg = float(np.clip(1.0 - np.trace(W_UT @ K_UT.T) / max(float(np.trace(K_UU)), 1e-15), 0.0, 2.0))

    preds = np.argmax(Y_U_hat_c, axis=1)
    true_u = np.array(unseen_labels, dtype=np.int64)
    ntk_acc = float(np.mean(preds == true_u))

    diag_self = float(np.mean(np.diag(M_trans_01)))
    off_mat = M_trans_01 - np.diag(np.diag(M_trans_01))
    off_max = float(np.max(off_mat))
    margins = [
        float(Y_U_hat_c[a, a] - max(Y_U_hat_c[a, b] for b in range(num_classes) if b != a))
        for a in range(num_classes)
    ]

    return {
        "kta_signed": round(kta_signed, 6),
        "kta_01": round(kta_01, 6),
        "ckta": round(ckta, 6),
        "gte_onehot": round(gte_onehot, 6),
        "gte_centered": round(gte_centered, 6),
        "kcg": round(kcg, 6),
        "ntk_unseen_acc": round(ntk_acc, 6),
        "mean_self_transport_M_aa": round(diag_self, 6),
        "max_cross_class_mis_transport_M_ab": round(off_max, 6),
        "mean_true_margin": round(float(np.mean(margins)), 6),
        "min_true_margin": round(float(np.min(margins)), 6),
        "inter_class_transport_matrix_M_10x10": [
            [round(float(v), 5) for v in row] for row in M_trans_01.tolist()
        ],
    }


def evaluate_32seed_rf_and_mlp_gpu(
    X_act_np: np.ndarray,
    train_labels: Sequence[int],
    unseen_labels: Sequence[int],
    num_classes: int,
    device: torch.device,
    num_seeds: int = 32,
    hidden_dim: int = 128,
    steps: int = 1000,
    lr: float = 0.008,
    seed: int = 20261210,
) -> Dict[str, Any]:
    n_tr = len(train_labels)
    n_te = len(unseen_labels)
    X_act = torch.tensor(X_act_np, dtype=torch.float32, device=device)
    in_dim = X_act.shape[1]

    X_tr = X_act[:n_tr]
    X_te = X_act[n_tr:]
    y_tr = torch.tensor(train_labels, dtype=torch.long, device=device)
    y_te = torch.tensor(unseen_labels, dtype=torch.long, device=device)

    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)

    W1_0 = torch.randn((num_seeds, in_dim, hidden_dim), device=device) / math.sqrt(in_dim)
    b1_0 = torch.zeros((num_seeds, 1, hidden_dim), device=device)
    W2_0 = torch.randn((num_seeds, hidden_dim, hidden_dim), device=device) / math.sqrt(hidden_dim)
    b2_0 = torch.zeros((num_seeds, 1, hidden_dim), device=device)
    W3_0 = torch.randn((num_seeds, hidden_dim, num_classes), device=device) / math.sqrt(hidden_dim)
    b3_0 = torch.zeros((num_seeds, 1, num_classes), device=device)

    X_tr_b = X_tr.unsqueeze(0).expand(num_seeds, n_tr, in_dim)
    X_te_b = X_te.unsqueeze(0).expand(num_seeds, n_te, in_dim)

    # Frozen Random-Feature ridge readout (uses T4-safe patched torch.linalg.solve!)
    with torch.no_grad():
        h1_tr = F.relu(torch.bmm(X_tr_b, W1_0) + b1_0)
        h2_tr = F.relu(torch.bmm(h1_tr, W2_0) + b2_0).to(torch.float64)
        phi_tr = torch.cat([h2_tr, torch.ones((num_seeds, n_tr, 1), dtype=torch.float64, device=device)], dim=2)

        h1_te = F.relu(torch.bmm(X_te_b, W1_0) + b1_0)
        h2_te = F.relu(torch.bmm(h1_te, W2_0) + b2_0).to(torch.float64)
        phi_te = torch.cat([h2_te, torch.ones((num_seeds, n_te, 1), dtype=torch.float64, device=device)], dim=2)

        Y_oh_tr = F.one_hot(y_tr, num_classes=num_classes).to(torch.float64).unsqueeze(0).expand(num_seeds, n_tr, num_classes)
        gram = torch.bmm(phi_tr.transpose(1, 2), phi_tr) + 1e-4 * torch.eye(
            hidden_dim + 1, dtype=torch.float64, device=device
        ).unsqueeze(0)
        rhs = torch.bmm(phi_tr.transpose(1, 2), Y_oh_tr)
        w_rf = torch.linalg.solve(gram, rhs)
        rf_preds = torch.argmax(torch.bmm(phi_te, w_rf), dim=2)
        rf_acc = (rf_preds == y_te.unsqueeze(0)).float().mean(dim=1)

    # Full 3-Layer MLP Adam training
    W1 = W1_0.clone().requires_grad_(True)
    b1 = b1_0.clone().requires_grad_(True)
    W2 = W2_0.clone().requires_grad_(True)
    b2 = b2_0.clone().requires_grad_(True)
    W3 = W3_0.clone().requires_grad_(True)
    b3 = b3_0.clone().requires_grad_(True)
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
        elg = torch.bmm(eh2, W3) + b3
        mlp_acc = (torch.argmax(elg, dim=2) == y_te.unsqueeze(0)).float().mean(dim=1)
        zero_err_frac = (mlp_acc >= 1.0 - 1e-6).float().mean()

        th1 = F.relu(torch.bmm(X_tr_b, W1) + b1)
        th2 = F.relu(torch.bmm(th1, W2) + b2)
        tlg = torch.bmm(th2, W3) + b3
        train_acc = (torch.argmax(tlg, dim=2) == y_tr.unsqueeze(0)).float().mean()

    return {
        "frozen_rf_unseen_acc_mean": round(float(rf_acc.mean().item()), 6),
        "frozen_rf_unseen_acc_std": round(float(rf_acc.std().item()), 6),
        "full_mlp_train_acc_mean": round(float(train_acc.item()), 6),
        "full_mlp_unseen_acc_mean": round(float(mlp_acc.mean().item()), 6),
        "full_mlp_unseen_acc_std": round(float(mlp_acc.std().item()), 6),
        "full_mlp_100pct_zero_error_seed_fraction": round(float(zero_err_frac.item()), 4),
    }


def run_experiment(
    out_dir: str = DEFAULT_OUT_DIR,
    num_seeds: int = 32,
    steps: int = 1000,
    seed: int = 20261210,
) -> Dict[str, Any]:
    t_start = time.time()
    out_path = pathlib.Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print(
        f"[I03-3 REP-D REPAIR] Starting Transport-Aware Representation Repair on device={device} "
        f"(T4 linalg.solve fallback active)"
    )

    channels_out: Dict[str, Any] = {}
    highlights: Dict[str, Any] = {}

    for n, d, k_cw in ((7, 2, 10), (5, 3, 10)):
        t_ch = time.time()
        ch = build_channel_with_cube_edges(n, d, k_cw)
        rep_feats, rep_meta = build_six_representations(ch, seed=seed)
        act_sids = ch["ordered_active_sids"]

        rep_records: Dict[str, Any] = {}
        for r_idx, (r_name, feat_all) in enumerate(rep_feats.items()):
            X_act_np = feat_all[act_sids]
            ntk_res = evaluate_ntk_and_transport_matrix(
                X_act_np=X_act_np,
                train_labels=ch["train_labels"],
                unseen_labels=ch["unseen_labels"],
                num_classes=k_cw,
                device=device,
            )
            mlp_res = evaluate_32seed_rf_and_mlp_gpu(
                X_act_np=X_act_np,
                train_labels=ch["train_labels"],
                unseen_labels=ch["unseen_labels"],
                num_classes=k_cw,
                device=device,
                num_seeds=num_seeds,
                steps=steps,
                seed=seed + 3000 + 41 * r_idx,
            )
            rep_records[r_name] = {
                "structural_audit": rep_meta[r_name],
                "fixed_ntk_and_transport": ntk_res,
                "neural_training_32seeds": mlp_res,
            }
            print(
                f"[I03-3] {ch['name']} | {r_name:16s} | E(pi)={rep_meta[r_name]['edge_preservation_E_pi']:.3f}, "
                f"covBalls={rep_meta[r_name]['balls_with_full_marginal_coverage_out_of_K']:2d}/10 | "
                f"CKTA={ntk_res['ckta']:.4f}, GTE={ntk_res['gte_centered']:.4f}, "
                f"NTK_Acc={ntk_res['ntk_unseen_acc']:.3f}, MLP_Acc={mlp_res['full_mlp_unseen_acc_mean']:.4f}"
            )

        ch_key = f"C{n}_d{d}_K{k_cw}"
        channels_out[ch_key] = {
            "channel_graph": ch["name"],
            "num_total_states": ch["num_states"],
            "num_active_states": len(act_sids),
            "num_codewords": k_cw,
            "elapsed_sec": round(time.time() - t_ch, 3),
            "representations": rep_records,
        }
        highlights[ch_key] = {
            r_n: {
                "ckta": rep_records[r_n]["fixed_ntk_and_transport"]["ckta"],
                "gte_centered": rep_records[r_n]["fixed_ntk_and_transport"]["gte_centered"],
                "ntk_acc": rep_records[r_n]["fixed_ntk_and_transport"]["ntk_unseen_acc"],
                "mlp_acc": rep_records[r_n]["neural_training_32seeds"]["full_mlp_unseen_acc_mean"],
                "E_pi": rep_records[r_n]["structural_audit"]["edge_preservation_E_pi"],
                "diff_from_RepC": rep_records[r_n]["structural_audit"]["hamming_fraction_diff_from_RepC"],
            }
            for r_n in rep_records
        }

    result = {
        "experiment_id": "I03_3_TRANSPORT_AWARE_REP_D_REPAIR",
        "device": str(device),
        "t4_linalg_solve_fallback_enabled": True,
        "seed": seed,
        "num_seeds": num_seeds,
        "steps": steps,
        "total_elapsed_sec": round(time.time() - t_start, 3),
        "channels": channels_out,
        "highlights": highlights,
    }

    dest = out_path / "i03_3_repD_repair.json"
    dest.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[I03-3 REP-D REPAIR] Saved results to {dest} ({result['total_elapsed_sec']}s)")
    return result


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Project JANUS Sprint 02.5 - I03-3 Rep_D Repair")
    parser.add_argument("--out-dir", type=str, default=DEFAULT_OUT_DIR)
    parser.add_argument("--num-seeds", type=int, default=32)
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=20261210)
    args, _ = parser.parse_known_args(argv)
    return args


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    run_experiment(
        out_dir=args.out_dir,
        num_seeds=args.num_seeds,
        steps=args.steps,
        seed=args.seed,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
