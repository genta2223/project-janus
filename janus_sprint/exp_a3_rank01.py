#!/usr/bin/env python3
"""Project JANUS Sprint 01 - Experiment A3 (RANK-01): Haemers Rank Inversion Attack on C_7^{\\boxtimes 2}.

Target:
  C_7^{\\boxtimes 2} (49 x 49 fitting matrix M over F_p).
  Lovasz theta satisfies theta(C_7)^2 = (7 cos(pi/7) / (1 + cos(pi/7)))^2 approx 11.006916.
  By Haemers' minrank theorem (1979), if M in F_p^{49 x 49} satisfies:
    (1) M_{x, x} != 0 (mod p) for all 49 diagonal entries x in V(C_7^{\\boxtimes 2}), and
    (2) M_{x, y} == 0 (mod p) for all 1,960 ordered non-adjacent pairs (x != y, {x, y} not in E),
  then Theta(C_7) <= sqrt(rank_{F_p}(M)). In particular, achieving rank_{F_p}(M) <= 11 over ANY
  prime field F_p strictly beats Lovasz theta(C_7)!

Method:
  - Scans prime fields F_p for p in {2, 3, 5, 7, 11} and target ranks r in {11, 12, 13, 14}.
  - Factorizes M = A B^T (mod p) with A, B in F_p^{49 x r} across a GPU batch of B = 2048 parallel
    replicas (with diagonal normalization A_x . B_x != 0 encouraged directly in the loss).
  - Performs vectorized GPU parallel coordinate-row/column discrete evaluation + Simulated Annealing
    + plateau LNS kicks across thousands of steps per (p, r), evaluating all (p - 1) field deltas
    in parallel at each selected coordinate.
  - Whenever ANY replica achieves 0 fitting violations, immediately triggers an independent,
    pure-Python exact F_p Gaussian elimination verifier to certify:
      (a) exact M = A B^T mod p has 0 diagonal zeros and 0 non-edge nonzeros, and
      (b) exact rank_{F_p}(M) <= r,
    writing a standalone certificate JSON `cert_a3_haemers_p{p}_r{true_rank}.json`.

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

DEFAULT_OUT_DIR = "/content/drive/MyDrive/project_janus/sprint_01/results"


def require(cond: bool, msg: str) -> None:
    if not cond:
        raise RuntimeError(f"[RANK-01 CHECK FAILED] {msg}")


def build_c7_square_fitting_masks() -> Tuple[List[Tuple[int, int]], np.ndarray, np.ndarray]:
    """Return (coords_49, diag_mask_49x49, nonedge_mask_49x49) for C_7^{\\boxtimes 2}.

    In C_7^{\\boxtimes 2}:
      - Each vertex has 1 self-entry (diagonal), 8 strong-product neighbors (free entries),
        and 40 non-neighbors (constrained to 0 mod p).
      - Total constrained entries = 49 + 1,960 = 2,009 out of 2,401.
    """
    coords = list(itertools.product(range(7), repeat=2))
    num_v = len(coords)
    require(num_v == 49, f"Expected 49 vertices, got {num_v}")
    diag_mask = np.eye(num_v, dtype=np.bool_)
    nonedge_mask = np.zeros((num_v, num_v), dtype=np.bool_)
    edge_count = 0
    for u, (u0, u1) in enumerate(coords):
        for v, (v0, v1) in enumerate(coords):
            if u == v:
                continue
            d0 = (u0 - v0) % 7
            d1 = (u1 - v1) % 7
            is_adj = (d0 in (0, 1, 6)) and (d1 in (0, 1, 6))
            if is_adj:
                edge_count += 1
            else:
                nonedge_mask[u, v] = True
    require(edge_count == 49 * 8, f"Expected 392 directed edges, got {edge_count}")
    require(int(nonedge_mask.sum()) == 49 * 40, "Expected 1960 ordered non-edges")
    return coords, diag_mask, nonedge_mask


def exact_fp_rank_cpu(matrix_mod_p: Sequence[Sequence[int]], p: int) -> int:
    """Exact rank over F_p using pure-Python modular Gaussian elimination."""
    rows = [[int(x) % p for x in row] for row in matrix_mod_p]
    n_rows = len(rows)
    n_cols = len(rows[0]) if n_rows > 0 else 0
    rank = 0
    for col in range(n_cols):
        pivot = -1
        for r in range(rank, n_rows):
            if rows[r][col] % p != 0:
                pivot = r
                break
        if pivot == -1:
            continue
        rows[rank], rows[pivot] = rows[pivot], rows[rank]
        inv_piv = pow(rows[rank][col] % p, p - 2, p)
        rows[rank] = [(val * inv_piv) % p for val in rows[rank]]
        for r in range(n_rows):
            if r != rank and rows[r][col] % p != 0:
                factor = rows[r][col] % p
                rows[r] = [(rows[r][c] - factor * rows[rank][c]) % p for c in range(n_cols)]
        rank += 1
    return rank


def verify_haemers_certificate_cpu(
    A_int: Sequence[Sequence[int]],
    B_int: Sequence[Sequence[int]],
    p: int,
    nonedge_mask_np: np.ndarray,
) -> Dict[str, Any]:
    """Independent CPU verification of M = A B^T (mod p): fitting conditions + exact F_p rank."""
    n = len(A_int)
    require(n == 49 and len(B_int) == 49, "Expected 49xR factors A and B")
    r_cols = len(A_int[0])
    M = [[0] * n for _ in range(n)]
    for i in range(n):
        ai = [int(x) % p for x in A_int[i]]
        for j in range(n):
            bj = [int(x) % p for x in B_int[j]]
            M[i][j] = sum(ai[k] * bj[k] for k in range(r_cols)) % p

    diag_zeros = sum(1 for i in range(n) if M[i][i] % p == 0)
    nonedge_nonzeros = 0
    for i in range(n):
        for j in range(n):
            if nonedge_mask_np[i, j] and (M[i][j] % p != 0):
                nonedge_nonzeros += 1

    total_viol = diag_zeros + nonedge_nonzeros
    true_rank = exact_fp_rank_cpu(M, p)
    require(true_rank <= r_cols, f"True rank {true_rank} exceeded factor width {r_cols}")
    return {
        "prime_p": p,
        "factor_width_r": r_cols,
        "verified_exact_fp_rank": true_rank,
        "diag_zero_violations": diag_zeros,
        "nonedge_nonzero_violations": nonedge_nonzeros,
        "total_violations": total_viol,
        "is_valid_haemers_fitting_matrix": (total_viol == 0),
        "implied_c7_capacity_upper_bound": math.sqrt(true_rank) if total_viol == 0 else None,
        "beats_lovasz_theta_c7": (total_viol == 0 and true_rank <= 11),
        "M_mod_p": M,
    }


def compute_exact_M_mod_p_gpu(A: torch.Tensor, B: torch.Tensor, p: int) -> torch.Tensor:
    """Compute (A @ B^T) % p exactly on GPU using IEEE-754 float64 bmm (zero TF32 rounding)."""
    # Max unreduced entry <= (p-1)^2 * r <= 100 * 14 = 1400 << 2^53, so float64 is 100% bit-exact.
    prod = torch.bmm(A.to(torch.float64), B.transpose(1, 2).to(torch.float64)).round().to(torch.int64)
    return torch.remainder(prod, p).to(torch.int32)


def count_violations_gpu(
    M: torch.Tensor, diag_mask_t: torch.Tensor, nonedge_mask_t: torch.Tensor
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return (total_viol, diag_viol, nonedge_viol) per batch item for M in {0..p-1}^{B x 49 x 49}."""
    diag_viol = ((M == 0) & diag_mask_t.unsqueeze(0)).sum(dim=(1, 2))
    nonedge_viol = ((M != 0) & nonedge_mask_t.unsqueeze(0)).sum(dim=(1, 2))
    return diag_viol + nonedge_viol, diag_viol, nonedge_viol


def build_structured_seed_batch(
    batch_size: int,
    r: int,
    p: int,
    coords: Sequence[Tuple[int, int]],
    device: torch.device,
    gen: torch.Generator,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Initialize batch of (A, B) in {0..p-1}^{B x 49 x r} mixing uniform random & clique-cover seeds.

    Note: C_7^{\\boxtimes 2} can be covered by 16 strong cliques (e.g., 4x4 grid of 2x2/1x1 blocks in Z_7^2),
    meaning rank <= 16 is trivial via block-indicator matrices. Seeding 25% of replicas with perturbed
    1D/2D block-clique indicators accelerates descent into low-violation basins for r in {11..14}.
    """
    A = torch.randint(0, p, (batch_size, 49, r), device=device, generator=gen, dtype=torch.int32)
    B = torch.randint(0, p, (batch_size, 49, r), device=device, generator=gen, dtype=torch.int32)

    # 16 cliques covering Z_7^2: intervals {[0,1], [2,3], [4,5], [6]}^2 (each pair in a cell is adjacent!)
    bins_1d = [{0, 1}, {2, 3}, {4, 5}, {6}]
    cliques_16: List[List[int]] = []
    for b0 in bins_1d:
        for b1 in bins_1d:
            cliques_16.append([idx for idx, (c0, c1) in enumerate(coords) if c0 in b0 and c1 in b1])

    n_seeded = batch_size // 4
    if n_seeded > 0:
        for b_idx in range(n_seeded):
            perm_c = torch.randperm(len(cliques_16), device=device, generator=gen).tolist()
            A[b_idx].zero_()
            B[b_idx].zero_()
            for k in range(min(r, len(cliques_16))):
                c_verts = cliques_16[perm_c[k]]
                for v in c_verts:
                    A[b_idx, v, k] = 1
                    B[b_idx, v, k] = 1
            # Add sparse random perturbation on uncovered vertices
            noise_a = torch.randint(0, p, (49, r), device=device, generator=gen, dtype=torch.int32)
            noise_b = torch.randint(0, p, (49, r), device=device, generator=gen, dtype=torch.int32)
            mask_a = torch.rand((49, r), device=device, generator=gen) < 0.15
            mask_b = torch.rand((49, r), device=device, generator=gen) < 0.15
            A[b_idx] = torch.where(mask_a, noise_a, A[b_idx])
            B[b_idx] = torch.where(mask_b, noise_b, B[b_idx])

    return A, B


def optimize_fp_rank_pair(
    p: int,
    r: int,
    coords: Sequence[Tuple[int, int]],
    diag_mask_np: np.ndarray,
    nonedge_mask_np: np.ndarray,
    device: torch.device,
    out_path: pathlib.Path,
    batch_size: int = 2048,
    steps: int = 3500,
    seed: int = 20261210,
) -> Dict[str, Any]:
    """GPU batch parallel coordinate SA/LNS optimizer for M = A B^T (mod p) at target rank r."""
    t0 = time.time()
    gen = torch.Generator(device=device)
    gen.manual_seed(seed + 1009 * p + 97 * r)

    diag_mask_t = torch.tensor(diag_mask_np, dtype=torch.bool, device=device)
    nonedge_mask_t = torch.tensor(nonedge_mask_np, dtype=torch.bool, device=device)
    # Row/col non-edge boolean lookup (49, 49)
    nonedge_rows = nonedge_mask_t  # nonedge_rows[i, :] is non-edges in row i
    nonedge_cols = nonedge_mask_t.T.contiguous()  # nonedge_cols[j, :] is non-edges in col j

    A, B = build_structured_seed_batch(batch_size, r, p, coords, device, gen)
    M = compute_exact_M_mod_p_gpu(A, B, p)
    cur_viol, _, _ = count_violations_gpu(M, diag_mask_t, nonedge_mask_t)

    best_viol_per_rep = cur_viol.clone()
    best_idx = int(torch.argmin(cur_viol).item())
    global_best_viol = int(cur_viol[best_idx].item())
    global_best_A = A[best_idx].detach().cpu().clone()
    global_best_B = B[best_idx].detach().cpu().clone()
    global_best_step = 0

    deltas = torch.arange(1, p, device=device, dtype=torch.int32)  # (p - 1,)
    batch_arange = torch.arange(batch_size, device=device)
    stagnation = torch.zeros((batch_size,), dtype=torch.int32, device=device)

    t_init = 1.6
    t_final = 0.08
    certificate_saved: Optional[str] = None

    for step in range(1, steps + 1):
        if global_best_viol == 0:
            break

        frac = step / max(1, steps)
        temp = t_init * ((t_final / t_init) ** frac)

        # Alternate row updates on A (even steps) and column updates on B (odd steps)
        update_A = (step % 2 == 0)
        # Bias row/col choice toward rows/cols that currently carry at least one violation!
        if update_A:
            row_viol_counts = ((M == 0) & diag_mask_t.unsqueeze(0)).sum(dim=2) + (
                (M != 0) & nonedge_mask_t.unsqueeze(0)
            ).sum(dim=2)  # (B, 49)
            weights = row_viol_counts.float() + 0.15
            rows_picked = torch.multinomial(weights, num_samples=1, generator=gen).squeeze(1)  # (B,)
            cols_k = torch.randint(0, r, (batch_size,), device=device, generator=gen)  # (B,)

            # Current row M[b, i, :] -> (B, 49), and B[b, :, k] -> (B, 49)
            cur_row = M[batch_arange, rows_picked, :]  # (B, 49)
            b_vec = B[batch_arange, :, cols_k]  # (B, 49)

            ne_mask_row = nonedge_rows[rows_picked]  # (B, 49)
            old_row_viol = (cur_row[batch_arange, rows_picked] == 0).to(torch.int32) + (
                (cur_row != 0) & ne_mask_row
            ).sum(dim=1).to(torch.int32)

            # Evaluate all (p - 1) field deltas in parallel: shape (B, p - 1, 49)
            cand_rows = torch.remainder(
                cur_row.unsqueeze(1) + deltas.view(1, p - 1, 1) * b_vec.unsqueeze(1), p
            )
            diag_vals = cand_rows[
                batch_arange.unsqueeze(1),
                torch.arange(p - 1, device=device).unsqueeze(0),
                rows_picked.unsqueeze(1),
            ]  # (B, p - 1)
            new_row_viol = (diag_vals == 0).to(torch.int32) + (
                (cand_rows != 0) & ne_mask_row.unsqueeze(1)
            ).sum(dim=2).to(torch.int32)  # (B, p - 1)

            best_d_viol, best_d_pos = torch.min(new_row_viol, dim=1)
            diff_v = best_d_viol - old_row_viol  # (B,)
            accept = (diff_v <= 0) | (
                torch.rand((batch_size,), device=device, generator=gen)
                < torch.exp(-diff_v.float() / max(temp, 1e-4))
            )
            if accept.any():
                chosen_delta = deltas[best_d_pos]
                acc_b = batch_arange[accept]
                acc_i = rows_picked[accept]
                acc_k = cols_k[accept]
                A[acc_b, acc_i, acc_k] = torch.remainder(
                    A[acc_b, acc_i, acc_k] + chosen_delta[accept], p
                )
                M[acc_b, acc_i, :] = cand_rows[acc_b, best_d_pos[accept], :]
                cur_viol = torch.where(accept, cur_viol + diff_v, cur_viol)
        else:
            col_viol_counts = ((M == 0) & diag_mask_t.unsqueeze(0)).sum(dim=1) + (
                (M != 0) & nonedge_mask_t.unsqueeze(0)
            ).sum(dim=1)  # (B, 49)
            weights = col_viol_counts.float() + 0.15
            cols_picked = torch.multinomial(weights, num_samples=1, generator=gen).squeeze(1)
            cols_k = torch.randint(0, r, (batch_size,), device=device, generator=gen)

            cur_col = M[batch_arange, :, cols_picked]  # (B, 49)
            a_vec = A[batch_arange, :, cols_k]  # (B, 49)

            ne_mask_col = nonedge_cols[cols_picked]  # (B, 49)
            old_col_viol = (cur_col[batch_arange, cols_picked] == 0).to(torch.int32) + (
                (cur_col != 0) & ne_mask_col
            ).sum(dim=1).to(torch.int32)

            cand_cols = torch.remainder(
                cur_col.unsqueeze(1) + deltas.view(1, p - 1, 1) * a_vec.unsqueeze(1), p
            )
            diag_vals = cand_cols[
                batch_arange.unsqueeze(1),
                torch.arange(p - 1, device=device).unsqueeze(0),
                cols_picked.unsqueeze(1),
            ]
            new_col_viol = (diag_vals == 0).to(torch.int32) + (
                (cand_cols != 0) & ne_mask_col.unsqueeze(1)
            ).sum(dim=2).to(torch.int32)

            best_d_viol, best_d_pos = torch.min(new_col_viol, dim=1)
            diff_v = best_d_viol - old_col_viol
            accept = (diff_v <= 0) | (
                torch.rand((batch_size,), device=device, generator=gen)
                < torch.exp(-diff_v.float() / max(temp, 1e-4))
            )
            if accept.any():
                chosen_delta = deltas[best_d_pos]
                acc_b = batch_arange[accept]
                acc_j = cols_picked[accept]
                acc_k = cols_k[accept]
                B[acc_b, acc_j, acc_k] = torch.remainder(
                    B[acc_b, acc_j, acc_k] + chosen_delta[accept], p
                )
                M[acc_b, :, acc_j] = cand_cols[acc_b, best_d_pos[accept], :]
                cur_viol = torch.where(accept, cur_viol + diff_v, cur_viol)

        improved = cur_viol < best_viol_per_rep
        best_viol_per_rep = torch.minimum(best_viol_per_rep, cur_viol)
        stagnation = torch.where(improved, torch.zeros_like(stagnation), stagnation + 1)

        step_min_idx = int(torch.argmin(cur_viol).item())
        step_min_val = int(cur_viol[step_min_idx].item())
        if step_min_val < global_best_viol:
            global_best_viol = step_min_val
            global_best_A = A[step_min_idx].detach().cpu().clone()
            global_best_B = B[step_min_idx].detach().cpu().clone()
            global_best_step = step

        # Periodic exact recomputation + LNS multi-entry kick on stagnated replicas
        if step % 250 == 0:
            stuck = stagnation >= 220
            if stuck.any():
                n_stuck = int(stuck.sum().item())
                kick_mask_a = torch.rand((n_stuck, 49, r), device=device, generator=gen) < 0.06
                kick_mask_b = torch.rand((n_stuck, 49, r), device=device, generator=gen) < 0.06
                rand_a = torch.randint(0, p, (n_stuck, 49, r), device=device, generator=gen, dtype=torch.int32)
                rand_b = torch.randint(0, p, (n_stuck, 49, r), device=device, generator=gen, dtype=torch.int32)
                A[stuck] = torch.where(kick_mask_a, rand_a, A[stuck])
                B[stuck] = torch.where(kick_mask_b, rand_b, B[stuck])
                stagnation[stuck] = 0
            M = compute_exact_M_mod_p_gpu(A, B, p)
            cur_viol, _, _ = count_violations_gpu(M, diag_mask_t, nonedge_mask_t)
            re_min_idx = int(torch.argmin(cur_viol).item())
            re_min_val = int(cur_viol[re_min_idx].item())
            if re_min_val < global_best_viol:
                global_best_viol = re_min_val
                global_best_A = A[re_min_idx].detach().cpu().clone()
                global_best_B = B[re_min_idx].detach().cpu().clone()
                global_best_step = step

    # Independent exact CPU verification on the best (A, B) found for this (p, r)
    cpu_audit = verify_haemers_certificate_cpu(
        global_best_A.tolist(), global_best_B.tolist(), p, nonedge_mask_np
    )
    require(
        cpu_audit["total_violations"] == global_best_viol,
        f"GPU/CPU violation count mismatch at (p={p}, r={r}): GPU={global_best_viol} vs CPU={cpu_audit['total_violations']}",
    )

    if cpu_audit["is_valid_haemers_fitting_matrix"]:
        true_rk = cpu_audit["verified_exact_fp_rank"]
        cert_file = out_path / f"cert_a3_haemers_p{p}_rank{true_rk}.json"
        cert_payload = {
            "certificate_type": "HAEMERS_MINRANK_FITTING_MATRIX_C7_SQUARE",
            "prime_p": p,
            "target_r": r,
            "verified_exact_fp_rank": true_rk,
            "beats_lovasz_theta_c7": cpu_audit["beats_lovasz_theta_c7"],
            "implied_c7_capacity_upper_bound": cpu_audit["implied_c7_capacity_upper_bound"],
            "A_factor_49xr": global_best_A.tolist(),
            "B_factor_49xr": global_best_B.tolist(),
            "M_mod_p_49x49": cpu_audit["M_mod_p"],
        }
        cert_file.write_text(json.dumps(cert_payload, indent=2), encoding="utf-8")
        certificate_saved = str(cert_file)

    quantiles = torch.quantile(
        best_viol_per_rep.float(), torch.tensor([0.0, 0.1, 0.5, 0.9], device=device)
    ).cpu().tolist()

    return {
        "prime_p": p,
        "target_rank_r": r,
        "batch_size": batch_size,
        "steps_executed": step,
        "elapsed_sec": round(time.time() - t0, 3),
        "min_violations_reached": cpu_audit["total_violations"],
        "best_step": global_best_step,
        "best_candidate_diag_zeros": cpu_audit["diag_zero_violations"],
        "best_candidate_nonedge_nonzeros": cpu_audit["nonedge_nonzero_violations"],
        "best_candidate_exact_fp_rank": cpu_audit["verified_exact_fp_rank"],
        "zero_violation_achieved": cpu_audit["is_valid_haemers_fitting_matrix"],
        "beats_lovasz_theta_c7": cpu_audit["beats_lovasz_theta_c7"],
        "certificate_path": certificate_saved,
        "batch_best_violation_quantiles_p0_p10_p50_p90": [round(q, 2) for q in quantiles],
    }


def run_experiment(
    out_dir: str = DEFAULT_OUT_DIR,
    primes: Sequence[int] = (2, 3, 5, 7, 11),
    ranks: Sequence[int] = (11, 12, 13, 14),
    batch_size: int = 2048,
    steps: int = 3500,
    seed: int = 20261210,
) -> Dict[str, Any]:
    t_start = time.time()
    out_path = pathlib.Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    coords, diag_mask_np, nonedge_mask_np = build_c7_square_fitting_masks()
    lovasz_theta_c7 = (7.0 * math.cos(math.pi / 7.0)) / (1.0 + math.cos(math.pi / 7.0))
    lovasz_theta_sq = lovasz_theta_c7 ** 2

    print(
        f"[RANK-01] Starting Experiment A3 on C_7^2 (49x49, 2009 fitting constraints, "
        f"theta(C_7)^2={lovasz_theta_sq:.6f}) on device={device}"
    )

    grid_results: List[Dict[str, Any]] = []
    valid_ranks_by_prime: Dict[str, Optional[int]] = {str(p): None for p in primes}
    best_viol_at_r11: Dict[str, int] = {}

    for p in primes:
        for r in ranks:
            rec = optimize_fp_rank_pair(
                p=p,
                r=r,
                coords=coords,
                diag_mask_np=diag_mask_np,
                nonedge_mask_np=nonedge_mask_np,
                device=device,
                out_path=out_path,
                batch_size=batch_size,
                steps=steps,
                seed=seed,
            )
            grid_results.append(rec)
            if r == 11:
                best_viol_at_r11[str(p)] = rec["min_violations_reached"]
            if rec["zero_violation_achieved"]:
                rk = rec["best_candidate_exact_fp_rank"]
                cur_best = valid_ranks_by_prime[str(p)]
                if cur_best is None or rk < cur_best:
                    valid_ranks_by_prime[str(p)] = rk
            print(
                f"[RANK-01] (F_{p}, r={r}) -> min_viol={rec['min_violations_reached']} "
                f"(diag={rec['best_candidate_diag_zeros']}, nonedge={rec['best_candidate_nonedge_nonzeros']}), "
                f"exact_rank={rec['best_candidate_exact_fp_rank']}, zero_viol={rec['zero_violation_achieved']} "
                f"({rec['elapsed_sec']}s)"
            )

    valid_ranks = [rk for rk in valid_ranks_by_prime.values() if rk is not None]
    best_valid_rank_overall = min(valid_ranks) if valid_ranks else None
    any_lovasz_breakthrough = any(r["beats_lovasz_theta_c7"] for r in grid_results)

    result: Dict[str, Any] = {
        "experiment_id": "A3_RANK_01",
        "title": "Haemers Minrank Factorized Inversion Attack on C_7^{\\boxtimes 2}",
        "device": str(device),
        "seed": seed,
        "target_graph": "C_7^{\\boxtimes 2} (49 vertices, 49 diagonal != 0 + 1960 non-edge == 0 constraints)",
        "lovasz_theta_c7": round(lovasz_theta_c7, 9),
        "lovasz_theta_c7_squared": round(lovasz_theta_sq, 9),
        "breakthrough_target_rank": 11,
        "trivial_clique_cover_rank_baseline": 16,
        "primes_tested": list(primes),
        "ranks_tested": list(ranks),
        "batch_size": batch_size,
        "steps_per_pair": steps,
        "total_elapsed_sec": round(time.time() - t_start, 3),
        "grid_results": grid_results,
        "highlights": {
            "any_rank_le_11_breakthrough": any_lovasz_breakthrough,
            "best_valid_fitting_rank_overall": best_valid_rank_overall,
            "best_valid_fitting_rank_by_prime": valid_ranks_by_prime,
            "min_violations_at_target_r11_by_prime": best_viol_at_r11,
            "global_min_violations_at_r11": min(best_viol_at_r11.values()) if best_viol_at_r11 else None,
        },
    }

    dest = out_path / "a3_rank01.json"
    dest.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[RANK-01] Saved results to {dest} ({result['total_elapsed_sec']}s)")
    return result


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Project JANUS A3 (RANK-01)")
    parser.add_argument("--out-dir", type=str, default=DEFAULT_OUT_DIR)
    parser.add_argument("--batch-size", type=int, default=2048)
    parser.add_argument("--steps", type=int, default=3500)
    parser.add_argument("--seed", type=int, default=20261210)
    args, _ = parser.parse_known_args(argv)
    return args


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    run_experiment(
        out_dir=args.out_dir,
        batch_size=args.batch_size,
        steps=args.steps,
        seed=args.seed,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
