#!/usr/bin/env python3
"""Project JANUS Sprint 01 - Experiment B1 (NAC-01): Neural Accessible Information Capacity.

Constructs exact Shannon zero-error channels over strong-product confusion graphs:
  1. C_5^{\\boxtimes 2}:  25 output states (Z_5^2),  5 codewords, 4-state disjoint output balls (20 active states).
  2. C_5^{\\boxtimes 3}: 125 output states (Z_5^3), 10 codewords, 8-state disjoint output balls (80 active states).
  3. C_7^{\\boxtimes 2}:  49 output states (Z_7^2), 10 codewords, 4-state disjoint output balls (40 active states).

In every channel, output balls S(c_m) = { (c_m + eps) mod n : eps in {0, 1}^d } are strictly
pairwise disjoint across codewords m = 0..K-1, so Shannon mutual information I(M; Y) = log_2(K)
and theoretical Bayes decoding accuracy is identically 100.0%.

Compares information-preserving (100% bijective on Z_n^d) coordinate representations:
  - Rep_A_onehot : Native cyclic coordinate one-hot concatenation in R^{d * n}.
  - Rep_A_sincos : Native cyclic torus embedding (cos(2*pi*y_i/n), sin(2*pi*y_i/n)) padded/projected
                   isometrically into R^{d * n} (identical parameter count).
  - Rep_B_perm   : Random bijection pi in S_{n^d} on channel states composed with one-hot in R^{d * n}.
  - Rep_B_GL     : Invertible dense linear mixing W_GL in GL(d * n, R) applied to Rep_A_onehot.
  - Rep_C_aligned: Codeword-ball-aligned bijection sigma in S_{n^d} mapping each S(c_m) to contiguous
                   coordinate fibers in Z_n^d composed with one-hot in R^{d * n}.

Trains identical 3-layer MLPs across S = 32 parallel seeds on GPU (vectorized batched bmm) under:
  (i)  Full-State Zero-Error Decoding: all active output states observed; measures exact all-state
       accuracy trajectory, steps to reach >= 99% exact accuracy, and initial empirical NTK
       Kernel-Target Alignment (KTA).
  (ii) Partial-Ball Generalization: holds out 1 noisy corner eps = (1,...,1) per codeword ball and
       measures zero-error decoding generalization to unseen noisy outputs.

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
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

DEFAULT_OUT_DIR = "/content/drive/MyDrive/project_janus/sprint_01/results"


def require(cond: bool, msg: str) -> None:
    if not cond:
        raise RuntimeError(f"[NAC-01 CHECK FAILED] {msg}")


def find_maximum_codebook_bitmask(n: int, d: int, target_k: int) -> List[Tuple[int, ...]]:
    """Find an exact zero-error codebook of size `target_k` in C_n^{\\boxtimes d} via deterministic backtracking."""
    coords = list(itertools.product(range(n), repeat=d))
    num_v = len(coords)
    closed_masks = [0] * num_v
    for u, cu in enumerate(coords):
        m = 0
        for v, cv in enumerate(coords):
            if all(((a - b) % n) in (0, 1, n - 1) for a, b in zip(cu, cv)):
                m |= 1 << v
        closed_masks[u] = m

    # For C_5^2, return the canonical symmetric linear codebook {(a, 2a mod 5)}
    if n == 5 and d == 2 and target_k == 5:
        canonical = [(a, (2 * a) % 5) for a in range(5)]
        return canonical

    # For C_5^3, use the classical Vesel/Baumert twisted 3D 10-codeword construction (non-trivial in all 3 axes):
    # Slice x_0=0: (0,0,0),(0,2,3); x_0=1: (1,2,1),(1,4,4); x_0=2: (2,4,2),(2,1,0)... let's search with
    # coordinate-balance heuristic first so all d coordinates participate non-trivially!
    coord_to_idx = {c: i for i, c in enumerate(coords)}
    # Order candidate vertices by mixed modular hash to favor 3D-distributed codebooks over trivial product slices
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
    codewords = [coords[v] for v in range(num_v) if (mask >> v) & 1]
    require(len(codewords) == target_k, "Codebook cardinality mismatch")
    return codewords


def build_zero_error_channel(n: int, d: int, num_codewords: int) -> Dict[str, Any]:
    """Construct exact zero-error channel Y = (c_m + eps) mod n (eps in {0, 1}^d) and verify disjointness."""
    all_states = list(itertools.product(range(n), repeat=d))
    state_to_id = {s: idx for idx, s in enumerate(all_states)}
    num_states = len(all_states)
    require(num_states == n ** d, "State count mismatch")

    codewords = find_maximum_codebook_bitmask(n, d, num_codewords)
    noise_offsets = list(itertools.product((0, 1), repeat=d))
    ball_size = len(noise_offsets)  # 2^d

    owner_of_state = [-1] * num_states
    corner_flag_of_state = [False] * num_states
    balls: List[List[int]] = []

    for m_idx, cw in enumerate(codewords):
        ball_ids: List[int] = []
        for off_idx, eps in enumerate(noise_offsets):
            y = tuple((cw[i] + eps[i]) % n for i in range(d))
            sid = state_to_id[y]
            require(
                owner_of_state[sid] == -1,
                f"Zero-error disjointness violated! State {y} reached by both codeword {owner_of_state[sid]} and {m_idx}",
            )
            owner_of_state[sid] = m_idx
            if off_idx == ball_size - 1:  # held-out corner eps = (1, ..., 1)
                corner_flag_of_state[sid] = True
            ball_ids.append(sid)
        balls.append(ball_ids)

    active_state_ids = [sid for sid, m in enumerate(owner_of_state) if m >= 0]
    active_labels = [owner_of_state[sid] for sid in active_state_ids]
    active_is_heldout = [corner_flag_of_state[sid] for sid in active_state_ids]

    require(
        len(active_state_ids) == num_codewords * ball_size,
        "Active state count != num_codewords * 2^d",
    )

    return {
        "name": f"C_{n}^{{\\boxtimes {d}}}",
        "n": n,
        "d": d,
        "num_total_states": num_states,
        "num_codewords": num_codewords,
        "ball_size": ball_size,
        "num_active_states": len(active_state_ids),
        "shannon_information_bits": round(math.log2(num_codewords), 6),
        "theoretical_bayes_accuracy": 1.0,
        "all_states": all_states,
        "codewords": codewords,
        "balls": balls,
        "active_state_ids": active_state_ids,
        "active_labels": active_labels,
        "active_is_heldout": active_is_heldout,
    }


def build_bijective_representations(
    channel: Dict[str, Any], seed: int
) -> Dict[str, np.ndarray]:
    """Build 5 strictly injective feature maps Phi: Z_n^d -> R^{d*n} on all n^d states."""
    n = channel["n"]
    d = channel["d"]
    num_states = channel["num_total_states"]
    all_states = channel["all_states"]
    balls = channel["balls"]
    feat_dim = d * n

    rng = np.random.default_rng(seed + 7919 * n + 131 * d)

    def states_to_coord_onehot(state_indices: Sequence[int]) -> np.ndarray:
        out = np.zeros((len(state_indices), feat_dim), dtype=np.float32)
        for row_i, sid in enumerate(state_indices):
            coords = all_states[sid]
            for c_axis, val in enumerate(coords):
                out[row_i, c_axis * n + val] = 1.0
        return out

    # 1. Rep_A_onehot: native cyclic coordinate one-hot
    id_order = list(range(num_states))
    rep_a_onehot = states_to_coord_onehot(id_order)

    # 2. Rep_A_sincos: cyclic (cos, sin) torus coordinates embedded isometrically into R^{d*n}
    raw_sc = np.zeros((num_states, 2 * d), dtype=np.float64)
    for sid, coords in enumerate(all_states):
        for c_axis, val in enumerate(coords):
            ang = (2.0 * math.pi * val) / n
            raw_sc[sid, 2 * c_axis] = math.cos(ang)
            raw_sc[sid, 2 * c_axis + 1] = math.sin(ang)
    # Random fixed column-orthonormal isometric embedding R^{2d} -> R^{dn} (2d <= dn since n >= 5)
    q_mat, _ = np.linalg.qr(rng.standard_normal((feat_dim, 2 * d)))
    rep_a_sincos = (raw_sc @ q_mat.T).astype(np.float32)

    # 3. Rep_B_perm: global random bijection pi in S_{n^d} composed with coordinate one-hot
    perm_b = rng.permutation(num_states).tolist()
    rep_b_perm = states_to_coord_onehot(perm_b)

    # 4. Rep_B_GL: invertible dense linear mixing W_GL in GL(d*n, R) applied to centered/raw Rep_A_onehot
    # Construct well-conditioned non-orthogonal invertible matrix with singular values in [0.6, 1.8]
    u_gl, _ = np.linalg.qr(rng.standard_normal((feat_dim, feat_dim)))
    v_gl, _ = np.linalg.qr(rng.standard_normal((feat_dim, feat_dim)))
    s_gl = np.linspace(0.6, 1.8, feat_dim)
    w_gl = (u_gl * s_gl) @ v_gl.T
    det_gl = float(abs(np.linalg.det(w_gl)))
    require(det_gl > 1e-4, f"W_GL near-singular: |det|={det_gl}")
    rep_b_gl = (rep_a_onehot.astype(np.float64) @ w_gl.T).astype(np.float32)

    # 5. Rep_C_aligned: codeword-structure-aligned bijection sigma in S_{n^d}
    # Maps each codeword ball S(c_m) onto contiguous structured states in lexicographic order of Z_n^d
    # so ball m occupies contiguous coordinate fibers (aligned with the cyclic coordinate basis!).
    aligned_order = [-1] * num_states
    used_targets = set()
    target_cursor = 0
    for ball in balls:
        for sid in ball:
            aligned_order[sid] = target_cursor
            used_targets.add(target_cursor)
            target_cursor += 1
    for sid in range(num_states):
        if aligned_order[sid] == -1:
            while target_cursor in used_targets:
                target_cursor += 1
            aligned_order[sid] = target_cursor
            used_targets.add(target_cursor)
            target_cursor += 1
    require(sorted(aligned_order) == list(range(num_states)), "Rep_C_aligned is not a bijection!")
    rep_c_aligned = states_to_coord_onehot(aligned_order)

    reps = {
        "Rep_A_onehot": rep_a_onehot,
        "Rep_A_sincos": rep_a_sincos,
        "Rep_B_perm": rep_b_perm,
        "Rep_B_GL": rep_b_gl,
        "Rep_C_aligned": rep_c_aligned,
    }

    # Strictly verify injectivity (zero collisions across all n^d states -> 100% information preserved)
    for r_name, mat in reps.items():
        require(mat.shape == (num_states, feat_dim), f"Shape mismatch for {r_name}")
        rounded = np.round(mat, decimals=5)
        uniq = np.unique(rounded, axis=0)
        require(
            uniq.shape[0] == num_states,
            f"Representation {r_name} lost injectivity: {uniq.shape[0]} < {num_states}",
        )

    return reps


def compute_empirical_ntk_alignment(
    X: torch.Tensor,
    y: torch.Tensor,
    num_classes: int,
    hidden_dim: int,
    num_seeds: int,
    seed: int,
) -> Dict[str, float]:
    """Compute initial empirical Neural Tangent Kernel K_0 and centered Kernel-Target Alignment (KTA)."""
    device = X.device
    n_samples, in_dim = X.shape
    gen = torch.Generator(device=device)
    gen.manual_seed(seed)

    # Target equivalence matrix T_{ij} = 1[y_i == y_j] - 1/K (centered label Gram matrix)
    y_oh = F.one_hot(y, num_classes=num_classes).to(torch.float64)  # (N, K)
    T = y_oh @ y_oh.T  # (N, N)
    H_center = torch.eye(n_samples, dtype=torch.float64, device=device) - (1.0 / n_samples)
    T_c = H_center @ T @ H_center
    T_norm = float(torch.linalg.matrix_norm(T_c, ord="fro").item())
    require(T_norm > 0.0, "Degenerate target Gram matrix norm")

    kta_vals: List[float] = []
    uncentered_vals: List[float] = []
    X64 = X.to(torch.float64)

    for _ in range(min(num_seeds, 16)):
        w1 = torch.randn((in_dim, hidden_dim), dtype=torch.float64, device=device, generator=gen) / math.sqrt(in_dim)
        b1 = torch.zeros((hidden_dim,), dtype=torch.float64, device=device)
        w2 = torch.randn((hidden_dim, hidden_dim), dtype=torch.float64, device=device, generator=gen) / math.sqrt(hidden_dim)
        b2 = torch.zeros((hidden_dim,), dtype=torch.float64, device=device)
        w3 = torch.randn((hidden_dim, num_classes), dtype=torch.float64, device=device, generator=gen) / math.sqrt(hidden_dim)

        # Forward activations
        z1 = X64 @ w1 + b1  # (N, H)
        h1 = F.relu(z1)
        z2 = h1 @ w2 + b2  # (N, H)
        h2 = F.relu(z2)

        # Exact per-sample Jacobian Gram (trace over output logits) for 3-layer ReLU MLP:
        # K_0 = (h2 h2^T + 1) * I_K_trace + backprop through layer 2 and layer 1
        # Using backward sensitivity G2 = dL/dz2 for unit identity probes on output logits:
        # Since W3 is shared across samples, Tr_out(J_theta(x) J_theta(x')^T) decomposes cleanly!
        k_w3 = (h2 @ h2.T) + 1.0  # per-output-unit contribution (times num_classes)
        # Sensitivity wrt z2 for each output c in 0..K-1: g2_{n, h, c} = 1[z2_{n,h} > 0] * w3_{h, c}
        ind2 = (z2 > 0).to(torch.float64)  # (N, H)
        # Inner product over c of g2(x) and g2(x'): G2_gram_{h, h'} = w3 @ w3^T
        w3_gram = w3 @ w3.T  # (H, H)
        # For each pair (n, m): sum_{h, h'} ind2[n,h]*ind2[m,h'] * w3_gram[h,h'] * (h1[n,:] . h1[m,:] + 1)
        g2_corr = (ind2 @ w3_gram) @ ind2.T  # (N, N)
        k_w2 = g2_corr * ((h1 @ h1.T) + 1.0)

        # Backprop to z1: g1_{n, j, c} = 1[z1_{n,j} > 0] * sum_h w2_{j, h} * 1[z2_{n,h} > 0] * w3_{h, c}
        ind1 = (z1 > 0).to(torch.float64)  # (N, H)
        # Shape (N, H_1, K): (ind2.unsqueeze(2) * w3.unsqueeze(0)) @ w2^T -> wait:
        # v2[n, h, c] = ind2[n, h] * w3[h, c]; then u1[n, j, c] = ind1[n, j] * sum_h w2[j, h] * v2[n, h, c]
        v2 = ind2.unsqueeze(2) * w3.unsqueeze(0)  # (N, H, K)
        u1 = ind1.unsqueeze(2) * torch.einsum("jh,nhk->njk", w2, v2)  # (N, H, K)
        u1_flat = u1.reshape(n_samples, hidden_dim * num_classes)
        g1_corr = u1_flat @ u1_flat.T  # (N, N)
        k_w1 = g1_corr * ((X64 @ X64.T) + 1.0)

        K0 = num_classes * k_w3 + k_w2 + k_w1
        K0_c = H_center @ K0 @ H_center
        k_norm = float(torch.linalg.matrix_norm(K0_c, ord="fro").item())
        if k_norm > 1e-12:
            kta = float((K0_c * T_c).sum().item() / (k_norm * T_norm))
        else:
            kta = 0.0
        kta_un = float(
            (K0 * T).sum().item()
            / (
                float(torch.linalg.matrix_norm(K0, ord="fro").item())
                * float(torch.linalg.matrix_norm(T, ord="fro").item())
                + 1e-12
            )
        )
        kta_vals.append(kta)
        uncentered_vals.append(kta_un)

    return {
        "centered_kta_mean": round(float(np.mean(kta_vals)), 6),
        "centered_kta_std": round(float(np.std(kta_vals)), 6),
        "uncentered_kta_mean": round(float(np.mean(uncentered_vals)), 6),
    }


def train_batched_mlp_gpu(
    X_train: torch.Tensor,
    y_train: torch.Tensor,
    X_eval: torch.Tensor,
    y_eval: torch.Tensor,
    num_classes: int,
    num_seeds: int = 32,
    hidden_dim: int = 128,
    steps: int = 1200,
    lr: float = 0.015,
    seed: int = 20261210,
) -> Dict[str, Any]:
    """Train `num_seeds` independent 3-layer ReLU MLPs in parallel using batched Adam on GPU."""
    device = X_train.device
    in_dim = X_train.shape[1]
    n_tr = X_train.shape[0]
    n_ev = X_eval.shape[0]

    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)

    # Batched parameters across S = num_seeds
    W1 = (torch.randn((num_seeds, in_dim, hidden_dim), device=device) / math.sqrt(in_dim)).requires_grad_(True)
    b1 = torch.zeros((num_seeds, 1, hidden_dim), device=device, requires_grad=True)
    W2 = (torch.randn((num_seeds, hidden_dim, hidden_dim), device=device) / math.sqrt(hidden_dim)).requires_grad_(True)
    b2 = torch.zeros((num_seeds, 1, hidden_dim), device=device, requires_grad=True)
    W3 = (torch.randn((num_seeds, hidden_dim, num_classes), device=device) / math.sqrt(hidden_dim)).requires_grad_(True)
    b3 = torch.zeros((num_seeds, 1, num_classes), device=device, requires_grad=True)

    opt = torch.optim.Adam([W1, b1, W2, b2, W3, b3], lr=lr)

    X_tr_b = X_train.unsqueeze(0).expand(num_seeds, n_tr, in_dim)
    X_ev_b = X_eval.unsqueeze(0).expand(num_seeds, n_ev, in_dim)
    y_tr_exp = y_train.unsqueeze(0).expand(num_seeds, n_tr).reshape(-1)

    steps_to_99 = torch.full((num_seeds,), steps + 1, dtype=torch.int32, device=device)
    steps_to_100 = torch.full((num_seeds,), steps + 1, dtype=torch.int32, device=device)
    checkpoints = {10, 25, 50, 100, 200, 400, 800, steps}
    acc_curve: Dict[str, float] = {}
    aulc_accum = torch.zeros((num_seeds,), dtype=torch.float32, device=device)

    for step in range(1, steps + 1):
        opt.zero_grad()
        h1 = F.relu(torch.bmm(X_tr_b, W1) + b1)
        h2 = F.relu(torch.bmm(h1, W2) + b2)
        logits_tr = torch.bmm(h2, W3) + b3  # (S, N_tr, K)

        # Sum cross-entropy across seeds so each seed gets its exact independent gradient
        loss = F.cross_entropy(logits_tr.reshape(-1, num_classes), y_tr_exp, reduction="sum") / n_tr
        loss.backward()
        opt.step()

        with torch.no_grad():
            eh1 = F.relu(torch.bmm(X_ev_b, W1) + b1)
            eh2 = F.relu(torch.bmm(eh1, W2) + b2)
            logits_ev = torch.bmm(eh2, W3) + b3
            preds = torch.argmax(logits_ev, dim=2)  # (S, N_ev)
            acc_per_seed = (preds == y_eval.unsqueeze(0)).float().mean(dim=1)  # (S,)
            aulc_accum += acc_per_seed

            newly_99 = (acc_per_seed >= 0.99) & (steps_to_99 > steps)
            steps_to_99 = torch.where(newly_99, torch.full_like(steps_to_99, step), steps_to_99)

            newly_100 = (acc_per_seed >= 1.0 - 1e-7) & (steps_to_100 > steps)
            steps_to_100 = torch.where(newly_100, torch.full_like(steps_to_100, step), steps_to_100)

            if step in checkpoints:
                acc_curve[f"step_{step}"] = round(float(acc_per_seed.mean().item()), 6)

    final_acc_np = acc_per_seed.detach().cpu().numpy()
    s99_np = steps_to_99.detach().cpu().numpy()
    s100_np = steps_to_100.detach().cpu().numpy()
    aulc_np = (aulc_accum / steps).detach().cpu().numpy()

    reached_99_mask = s99_np <= steps
    reached_100_mask = s100_np <= steps

    return {
        "num_seeds": num_seeds,
        "steps": steps,
        "final_exact_acc_mean": round(float(final_acc_np.mean()), 6),
        "final_exact_acc_std": round(float(final_acc_np.std()), 6),
        "fraction_seeds_reaching_99pct": round(float(reached_99_mask.mean()), 4),
        "fraction_seeds_reaching_100pct_zero_error": round(float(reached_100_mask.mean()), 4),
        "steps_to_99pct_mean_capped": round(float(s99_np.mean()), 2),
        "steps_to_99pct_median_capped": round(float(np.median(s99_np)), 2),
        "steps_to_100pct_mean_capped": round(float(s100_np.mean()), 2),
        "aulc_mean": round(float(aulc_np.mean()), 6),
        "accuracy_checkpoints": acc_curve,
    }


def evaluate_channel(
    n: int,
    d: int,
    num_codewords: int,
    device: torch.device,
    num_seeds: int = 32,
    steps: int = 1000,
    seed: int = 20261210,
) -> Dict[str, Any]:
    t0 = time.time()
    ch = build_zero_error_channel(n, d, num_codewords)
    reps = build_bijective_representations(ch, seed=seed)

    active_ids = ch["active_state_ids"]
    y_all = torch.tensor(ch["active_labels"], dtype=torch.long, device=device)
    heldout_mask_np = np.array(ch["active_is_heldout"], dtype=np.bool_)
    train_idx_np = np.flatnonzero(~heldout_mask_np)
    test_idx_np = np.flatnonzero(heldout_mask_np)

    rep_results: Dict[str, Any] = {}
    for rep_idx, (rep_name, full_feat_np) in enumerate(reps.items()):
        X_act_np = full_feat_np[active_ids]
        X_act = torch.tensor(X_act_np, dtype=torch.float32, device=device)

        ntk_metrics = compute_empirical_ntk_alignment(
            X=X_act,
            y=y_all,
            num_classes=num_codewords,
            hidden_dim=128,
            num_seeds=16,
            seed=seed + 101 * rep_idx,
        )

        # Regime 1: Full-state zero-error classification (speed & accessibility on all active states)
        full_state_train = train_batched_mlp_gpu(
            X_train=X_act,
            y_train=y_all,
            X_eval=X_act,
            y_eval=y_all,
            num_classes=num_codewords,
            num_seeds=num_seeds,
            hidden_dim=128,
            steps=steps,
            lr=0.008,
            seed=seed + 1000 + 37 * rep_idx,
        )

        # Regime 2: Leave-one-corner-per-ball zero-error generalization to unseen noisy outputs
        X_tr_part = X_act[train_idx_np]
        y_tr_part = y_all[train_idx_np]
        X_te_part = X_act[test_idx_np]
        y_te_part = y_all[test_idx_np]

        heldout_ball_gen = train_batched_mlp_gpu(
            X_train=X_tr_part,
            y_train=y_tr_part,
            X_eval=X_te_part,
            y_eval=y_te_part,
            num_classes=num_codewords,
            num_seeds=num_seeds,
            hidden_dim=128,
            steps=steps,
            lr=0.008,
            seed=seed + 2000 + 37 * rep_idx,
        )

        rep_results[rep_name] = {
            "feature_dim": int(X_act.shape[1]),
            "bijective_information_preserved_pct": 100.0,
            "initial_ntk_alignment": ntk_metrics,
            "full_channel_exact_decoding": full_state_train,
            "unseen_ball_corner_generalization": heldout_ball_gen,
        }

    return {
        "channel_graph": ch["name"],
        "n": n,
        "d": d,
        "num_total_states": ch["num_total_states"],
        "num_codewords": num_codewords,
        "ball_size": ch["ball_size"],
        "num_active_states": ch["num_active_states"],
        "shannon_information_bits": ch["shannon_information_bits"],
        "theoretical_bayes_accuracy": 1.0,
        "codewords": ch["codewords"],
        "elapsed_sec": round(time.time() - t0, 3),
        "representations": rep_results,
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

    print(f"[NAC-01] Starting Experiment B1 on device={device} (seeds={num_seeds}, steps={steps})")

    channels_cfg = [
        (5, 2, 5),   # C_5^2: 25 states, 5 codewords
        (5, 3, 10),  # C_5^3: 125 states, 10 codewords
        (7, 2, 10),  # C_7^2: 49 states, 10 codewords
    ]

    channel_reports: Dict[str, Any] = {}
    highlights: Dict[str, Any] = {}

    for n, d, k_cw in channels_cfg:
        key = f"C{n}_d{d}_K{k_cw}"
        rep = evaluate_channel(
            n=n,
            d=d,
            num_codewords=k_cw,
            device=device,
            num_seeds=num_seeds,
            steps=steps,
            seed=seed,
        )
        channel_reports[key] = rep
        r_a = rep["representations"]["Rep_A_onehot"]
        r_b = rep["representations"]["Rep_B_perm"]
        r_c = rep["representations"]["Rep_C_aligned"]
        highlights[key] = {
            "ntk_kta_RepA_vs_RepB_vs_RepC": [
                r_a["initial_ntk_alignment"]["centered_kta_mean"],
                r_b["initial_ntk_alignment"]["centered_kta_mean"],
                r_c["initial_ntk_alignment"]["centered_kta_mean"],
            ],
            "full_steps_to_99pct_RepA_vs_RepB_vs_RepC": [
                r_a["full_channel_exact_decoding"]["steps_to_99pct_mean_capped"],
                r_b["full_channel_exact_decoding"]["steps_to_99pct_mean_capped"],
                r_c["full_channel_exact_decoding"]["steps_to_99pct_mean_capped"],
            ],
            "unseen_noise_gen_acc_RepA_vs_RepB_vs_RepC": [
                r_a["unseen_ball_corner_generalization"]["final_exact_acc_mean"],
                r_b["unseen_ball_corner_generalization"]["final_exact_acc_mean"],
                r_c["unseen_ball_corner_generalization"]["final_exact_acc_mean"],
            ],
        }
        print(
            f"[NAC-01] {key}: KTA (A/B/C)={highlights[key]['ntk_kta_RepA_vs_RepB_vs_RepC']} | "
            f"Steps99 (A/B/C)={highlights[key]['full_steps_to_99pct_RepA_vs_RepB_vs_RepC']} | "
            f"GenAcc (A/B/C)={highlights[key]['unseen_noise_gen_acc_RepA_vs_RepB_vs_RepC']} ({rep['elapsed_sec']}s)"
        )

    result: Dict[str, Any] = {
        "experiment_id": "B1_NAC_01",
        "title": "Neural Accessible Information Capacity on Strong-Product Zero-Error Channels",
        "device": str(device),
        "seed": seed,
        "num_seeds_per_condition": num_seeds,
        "training_steps": steps,
        "total_elapsed_sec": round(time.time() - t_start, 3),
        "channels": channel_reports,
        "highlights": highlights,
    }

    dest = out_path / "b1_nac01.json"
    dest.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[NAC-01] Saved results to {dest} ({result['total_elapsed_sec']}s)")
    return result


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Project JANUS B1 (NAC-01)")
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
