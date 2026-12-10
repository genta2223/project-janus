#!/usr/bin/env python3
"""Project JANUS Sprint 01 - Experiment B6 (RIGID-01): Topology of Computational Rigidity.

1. Exact Reconfiguration & Minimax Size-Drop Barrier Analysis:
   - C_5^{\boxtimes 2} (25 vertices, alpha = 5): exact enumeration of all independent sets,
     1-point exchange reconfiguration graphs R_{a, 1} for a in {5, 4, 3}, component structure,
     and exact minimax size-drop barrier B(I, J) across all maximum / maximal independent sets.
   - C_7^{\boxtimes 2} (49 vertices, alpha = 10): exact bitmask enumeration of all independent
     sets, R_{a, 1} for a in {10, 9, 8}, connected component counts, largest component sizes,
     and exact minimax size-drop barrier B(I, J) between distinct maximal / maximum sets.
2. GPU Parallel Sampling on C_7^{\boxtimes 3} (343 vertices, alpha = 33):
   - Batched CUDA sampling (batch = 2048) via randomized minimum-degree Luby greedy + parallel
     1-point / 2-point LNS refinement to harvest large ensembles of maximum (a = 33) and
     near-maximum (a = 32, 31) independent sets.
   - Quantifies 1-point exchange graph R_{a, 1} and 2-point exchange graph R_{a, <=2}
     connectivity, isolated basins (island structure), and symmetry-orbit decomposition under
     Aut(C_7^{\boxtimes 3}) (|D_7^3 x S_3| = 16,464).

Strict compliance: zero `assert` statements; `parse_known_args()` for Colab compatibility.
"""

from __future__ import annotations

import argparse
import collections
import itertools
import json
import math
import pathlib
import sys
import time
from typing import Any, Dict, List, Sequence, Set, Tuple

import numpy as np
import torch

DEFAULT_OUT_DIR = "/content/drive/MyDrive/project_janus/sprint_01/results"


def require(cond: bool, msg: str) -> None:
    if not cond:
        raise RuntimeError(f"[RIGID-01 CHECK FAILED] {msg}")


class UnionFind:
    def __init__(self, n: int) -> None:
        self.parent = list(range(n))
        self.size = [1] * n
        self.num_components = n

    def find(self, x: int) -> int:
        p = self.parent
        while p[x] != x:
            p[x] = p[p[x]]
            x = p[x]
        return x

    def union(self, a: int, b: int) -> bool:
        ra = self.find(a)
        rb = self.find(b)
        if ra == rb:
            return False
        if self.size[ra] < self.size[rb]:
            ra, rb = rb, ra
        self.parent[rb] = ra
        self.size[ra] += self.size[rb]
        self.num_components -= 1
        return True

    def component_sizes(self) -> List[int]:
        counts: Dict[int, int] = {}
        for i in range(len(self.parent)):
            r = self.find(i)
            counts[r] = counts.get(r, 0) + 1
        return sorted(counts.values(), reverse=True)


def build_strong_cycle_graph(n: int, d: int) -> Tuple[List[Tuple[int, ...]], List[int], np.ndarray]:
    """Return (coords, closed_adj_bitmasks, closed_adj_bool_matrix) for C_n^{\\boxtimes d}."""
    coords = list(itertools.product(range(n), repeat=d))
    num_v = len(coords)
    adj_mat = np.zeros((num_v, num_v), dtype=np.bool_)
    closed_masks = [0] * num_v
    for u, cu in enumerate(coords):
        mask = 0
        for v, cv in enumerate(coords):
            close = True
            for a, b in zip(cu, cv):
                diff = (a - b) % n
                if diff not in (0, 1, n - 1):
                    close = False
                    break
            if close:
                adj_mat[u, v] = True
                mask |= 1 << v
        closed_masks[u] = mask
    return coords, closed_masks, adj_mat


def verify_independent_bitmask(mask: int, closed_masks: Sequence[int]) -> int:
    """Verify bitmask is an independent set and return its cardinality."""
    rem = mask
    cnt = 0
    while rem:
        lsb = rem & -rem
        v = lsb.bit_length() - 1
        rem ^= lsb
        # Closed mask has v itself; exclude v when checking neighbors in mask
        if (closed_masks[v] ^ (1 << v)) & mask:
            raise RuntimeError(f"Bitmask {mask} violates independence at vertex {v}")
        cnt += 1
    return cnt


def enumerate_all_independent_sets_bitmask(
    num_v: int, closed_masks: Sequence[int]
) -> Tuple[Dict[int, List[int]], List[int]]:
    """Enumerate ALL independent sets of a small graph (num_v <= 60) grouped by size, plus maximal masks."""
    all_full = (1 << num_v) - 1
    by_size: Dict[int, List[int]] = collections.defaultdict(list)
    maximal_masks: List[int] = []

    def dfs(cur_mask: int, avail_mask: int, cur_size: int, covered_mask: int) -> None:
        by_size[cur_size].append(cur_mask)
        if covered_mask == all_full:
            maximal_masks.append(cur_mask)
            return
        rem = avail_mask
        while rem:
            lsb = rem & -rem
            v = lsb.bit_length() - 1
            rem ^= lsb
            dfs(
                cur_mask | lsb,
                rem & ~closed_masks[v],
                cur_size + 1,
                covered_mask | closed_masks[v],
            )

    dfs(0, all_full, 0, 0)
    return dict(by_size), maximal_masks


def analyze_1exchange_graph_bitmasks(masks: Sequence[int], a: int) -> Dict[str, Any]:
    """Construct R_{a, 1} (edge iff |I cap J| == a - 1) in O(a * |masks|) time."""
    m = len(masks)
    if m == 0:
        return {
            "size_a": a,
            "num_independent_sets": 0,
            "num_1exchange_edges": 0,
            "num_connected_components": 0,
            "largest_component_size": 0,
            "isolated_vertices_count": 0,
            "top_10_component_sizes": [],
        }
    uf = UnionFind(m)
    sub_buckets: Dict[int, List[int]] = collections.defaultdict(list)
    for idx, mask in enumerate(masks):
        require(mask.bit_count() == a, f"Expected size {a}, got {mask.bit_count()}")
        rem = mask
        while rem:
            lsb = rem & -rem
            rem ^= lsb
            sub_buckets[mask ^ lsb].append(idx)

    edge_count = 0
    deg = [0] * m
    for group in sub_buckets.values():
        g_len = len(group)
        if g_len > 1:
            first = group[0]
            edge_count += g_len * (g_len - 1) // 2
            for u in group:
                deg[u] += g_len - 1
                if u != first:
                    uf.union(first, u)

    comp_sizes = uf.component_sizes()
    isolated = sum(1 for d_u in deg if d_u == 0)
    return {
        "size_a": a,
        "num_independent_sets": m,
        "num_1exchange_edges": edge_count,
        "mean_degree": round((2.0 * edge_count) / max(1, m), 4),
        "max_degree": max(deg) if deg else 0,
        "num_connected_components": uf.num_components,
        "largest_component_size": comp_sizes[0] if comp_sizes else 0,
        "largest_component_fraction": round((comp_sizes[0] / m), 6) if m > 0 else 0.0,
        "isolated_vertices_count": isolated,
        "top_10_component_sizes": comp_sizes[:10],
    }


def compute_exact_minimax_barriers(
    by_size: Dict[int, List[int]],
    maximal_masks: Sequence[int],
    alpha: int,
) -> Dict[str, Any]:
    """Compute exact minimax size-drop barrier B(I, J) across ALL independent sets under
    1-vertex add/delete + 1-point token-jumping reconfiguration.

    Note: A 1-point exchange between size-k sets I, J (|I cap J| = k - 1) has bottleneck
    altitude k under 1-exchange moves, and altitude k - 1 under single-vertex add/delete moves.
    We report BOTH exact barrier metrics:
      - B_add_delete(I, J) = min(|I|, |J|) - H_add_del(I, J), where moves add/delete 1 vertex.
      - B_1exchange_assisted(I, J) = min(|I|, |J|) - H_1ex(I, J), where 1-point exchanges at
        level k keep altitude k (so sets in the same R_{alpha, 1} component have barrier 0).
    """
    max_k = max(by_size.keys())
    require(max_k == alpha, f"Expected max size {alpha}, got {max_k}")

    all_masks: List[int] = []
    for k in range(alpha, -1, -1):
        all_masks.extend(by_size.get(k, []))

    idx_of: Dict[int, int] = {m: i for i, m in enumerate(all_masks)}
    total_sets = len(all_masks)

    maximal_set = set(maximal_masks)
    maximal_indices = [idx_of[m] for m in maximal_masks]
    alpha_masks = by_size[alpha]
    alpha_indices = [idx_of[m] for m in alpha_masks]

    def maximin_altitudes(allow_same_level_1exchange: bool) -> Tuple[Dict[int, int], Dict[int, int]]:
        """Process levels k = alpha down to 0 and record exact merge altitudes for
        (a) maximum independent sets (size == alpha), and (b) all maximal independent sets."""
        uf = UnionFind(total_sets)
        # Track for each UF root: how many alpha-sets and how many maximal-sets live in it
        alpha_cnt = [0] * total_sets
        for idx in alpha_indices:
            alpha_cnt[idx] = 1
        maximal_cnt = [0] * total_sets
        # Group maximal sets by their own size so we can compute B(I, J) = min(|I|, |J|) - H(I, J)
        maximal_size_hist: List[Dict[int, int]] = [{} for _ in range(total_sets)]
        for m in maximal_masks:
            idx = idx_of[m]
            sz = m.bit_count()
            maximal_cnt[idx] = 1
            maximal_size_hist[idx][sz] = 1

        alpha_pair_merges_at_alt: Dict[int, int] = collections.defaultdict(int)
        maximal_barrier_hist: Dict[int, int] = collections.defaultdict(int)

        def merge_nodes(u: int, v: int, altitude_k: int) -> None:
            ru = uf.find(u)
            rv = uf.find(v)
            if ru == rv:
                return
            # Pairs of alpha-sets first connected at altitude_k
            if alpha_cnt[ru] > 0 and alpha_cnt[rv] > 0:
                alpha_pair_merges_at_alt[altitude_k] += alpha_cnt[ru] * alpha_cnt[rv]
            # Pairs of maximal sets first connected at altitude_k -> barrier = min(sz1, sz2) - altitude_k
            if maximal_cnt[ru] > 0 and maximal_cnt[rv] > 0:
                h_u = maximal_size_hist[ru]
                h_v = maximal_size_hist[rv]
                for sz1, c1 in h_u.items():
                    for sz2, c2 in h_v.items():
                        b_val = min(sz1, sz2) - altitude_k
                        maximal_barrier_hist[b_val] += c1 * c2

            if uf.size[ru] < uf.size[rv]:
                ru, rv = rv, ru
            uf.parent[rv] = ru
            uf.size[ru] += uf.size[rv]
            uf.num_components -= 1
            alpha_cnt[ru] += alpha_cnt[rv]
            maximal_cnt[ru] += maximal_cnt[rv]
            target_h = maximal_size_hist[ru]
            for sz, c in maximal_size_hist[rv].items():
                target_h[sz] = target_h.get(sz, 0) + c
            maximal_size_hist[rv].clear()

        for k in range(alpha, -1, -1):
            level_masks = by_size.get(k, [])
            # 1) Add/delete edges from level k + 1 down to level k (bottleneck altitude = k)
            if k < alpha:
                for m_hi in by_size.get(k + 1, []):
                    u_hi = idx_of[m_hi]
                    rem = m_hi
                    while rem:
                        lsb = rem & -rem
                        rem ^= lsb
                        u_lo = idx_of[m_hi ^ lsb]
                        merge_nodes(u_hi, u_lo, k)
            # 2) Optional same-level 1-point exchange edges within level k (altitude = k)
            if allow_same_level_1exchange and k >= 1 and len(level_masks) > 1:
                buckets: Dict[int, int] = {}
                for m_cur in level_masks:
                    u_cur = idx_of[m_cur]
                    rem = m_cur
                    while rem:
                        lsb = rem & -rem
                        rem ^= lsb
                        sub = m_cur ^ lsb
                        prev = buckets.get(sub)
                        if prev is None:
                            buckets[sub] = u_cur
                        else:
                            merge_nodes(prev, u_cur, k)

        return dict(alpha_pair_merges_at_alt), dict(maximal_barrier_hist)

    alpha_alt_add_del, max_bar_add_del = maximin_altitudes(allow_same_level_1exchange=False)
    alpha_alt_1ex, max_bar_1ex = maximin_altitudes(allow_same_level_1exchange=True)

    alpha_bar_add_del = {str(alpha - alt): cnt for alt, cnt in sorted(alpha_alt_add_del.items(), reverse=True)}
    alpha_bar_1ex = {str(alpha - alt): cnt for alt, cnt in sorted(alpha_alt_1ex.items(), reverse=True)}

    maximal_sizes = collections.Counter(m.bit_count() for m in maximal_masks)
    return {
        "total_independent_sets_all_sizes": total_sets,
        "counts_by_size": {str(k): len(by_size.get(k, [])) for k in range(alpha + 1)},
        "total_maximal_independent_sets": len(maximal_set),
        "maximal_counts_by_size": {str(k): c for k, c in sorted(maximal_sizes.items())},
        "maximum_sets_barrier_distribution_add_delete": alpha_bar_add_del,
        "maximum_sets_barrier_distribution_with_1exchange": alpha_bar_1ex,
        "all_maximal_pairs_barrier_distribution_add_delete": {
            str(b): c for b, c in sorted(max_bar_add_del.items())
        },
        "all_maximal_pairs_barrier_distribution_with_1exchange": {
            str(b): c for b, c in sorted(max_bar_1ex.items())
        },
        "max_barrier_between_maximum_sets_with_1exchange": (
            max((alpha - alt for alt in alpha_alt_1ex), default=0)
        ),
        "max_barrier_between_any_maximal_sets_with_1exchange": (
            max(max_bar_1ex.keys(), default=0)
        ),
    }


def build_c7_d3_automorphisms(coords: Sequence[Tuple[int, int, int]]) -> np.ndarray:
    """Construct all |D_7^3 x S_3| = 14^3 * 6 = 16,464 automorphisms of C_7^{\\boxtimes 3} as int16 array."""
    coord_to_idx = {c: i for i, c in enumerate(coords)}
    # 1D dihedral maps on Z_7: x -> (s * x + shift) mod 7 for s in (+1, -1), shift in 0..6
    d7_maps = [[(s * x + sh) % 7 for x in range(7)] for s in (1, -1) for sh in range(7)]
    perms_s3 = list(itertools.permutations((0, 1, 2)))
    num_v = len(coords)
    auts = np.empty((len(perms_s3) * (14 ** 3), num_v), dtype=np.int16)
    row = 0
    for p0, p1, p2 in perms_s3:
        for m0 in d7_maps:
            for m1 in d7_maps:
                for m2 in d7_maps:
                    for v_idx, c in enumerate(coords):
                        img = (m0[c[p0]], m1[c[p1]], m2[c[p2]])
                        auts[row, v_idx] = coord_to_idx[img]
                    row += 1
    require(row == 16464, f"Expected 16464 automorphisms, got {row}")
    return auts


def gpu_sample_c7_d3(
    device: torch.device,
    batch_size: int = 2048,
    num_restarts: int = 16,
    lns_steps_per_restart: int = 180,
    seed: int = 20261210,
) -> Dict[str, Any]:
    """GPU parallel randomized Luby greedy + LNS refinement on C_7^{\\boxtimes 3} (343 vertices, alpha = 33)."""
    t0 = time.time()
    coords, closed_masks_cpu, adj_bool_np = build_strong_cycle_graph(7, 3)
    num_v = len(coords)
    require(num_v == 343, f"Expected 343 vertices, got {num_v}")

    gen = torch.Generator(device=device)
    gen.manual_seed(seed)

    closed_adj = torch.tensor(adj_bool_np, dtype=torch.float32, device=device)  # (343, 343)
    open_adj = closed_adj - torch.eye(num_v, dtype=torch.float32, device=device)

    def batched_luby_fill(init_state: torch.Tensor, noise_scale: float = 0.35) -> torch.Tensor:
        """Complete batch of partial independent sets (B, 343) bool into maximal independent sets."""
        state = init_state.clone()
        for _ in range(40):
            blocked = (state.float() @ closed_adj) > 0.5
            avail = ~blocked
            if not avail.any():
                break
            # Minimum residual degree priority + uniform tie-breaking noise
            avail_f = avail.float()
            res_deg = (avail_f @ open_adj) * avail_f
            scores = -res_deg + noise_scale * torch.rand((state.shape[0], num_v), device=device, generator=gen)
            scores = torch.where(avail, scores, torch.full_like(scores, -1e9))
            # Parallel Luby wave: vertex wins if strictly greater than all available neighbors
            # Add tiny index tie-breaker so ties never pick two adjacent vertices
            tie = torch.arange(num_v, device=device, dtype=torch.float32).unsqueeze(0) * 1e-6
            s_tied = torch.where(avail, scores + tie, torch.full_like(scores, -1e9))
            # Max neighbor score for each vertex
            nbr_max = torch.max(
                open_adj.unsqueeze(0) * s_tied.unsqueeze(1), dim=2
            ).values
            winners = avail & (s_tied > nbr_max)
            # Fallback safety: if float precision tie let two neighbors win, prune conservatively
            win_conflicts = ((winners.float() @ open_adj) > 0.5) & winners
            if win_conflicts.any():
                winners = winners & ~win_conflicts
            state = state | winners
        return state

    # Precompute 3D torus L_inf ball masks of radius 1 (27 vertices) and radius 2 (125 vertices) for regional LNS
    coords_arr = np.array(coords, dtype=np.int32)  # (343, 3)
    diff = np.abs(coords_arr[:, None, :] - coords_arr[None, :, :])
    torus_dist_inf = np.minimum(diff, 7 - diff).max(axis=2)
    ball_r1_masks = torch.tensor(torus_dist_inf <= 1, dtype=torch.bool, device=device)  # (343, 343)

    collected_by_size: Dict[int, Set[bytes]] = {33: set(), 32: set(), 31: set()}
    maximal_size_hist: Dict[int, int] = collections.defaultdict(int)
    total_evaluated = 0
    max_cap_32 = 6000
    max_cap_31 = 2500

    def harvest_batch(states_bool: torch.Tensor) -> None:
        sizes = states_bool.sum(dim=1)
        # Record histogram of maximal sizes on a subsample
        sz_cpu = sizes.detach().cpu().numpy()
        for s_val in sz_cpu:
            maximal_size_hist[int(s_val)] += 1
        for target_a, cap in ((33, 50000), (32, max_cap_32), (31, max_cap_31)):
            if len(collected_by_size[target_a]) >= cap:
                continue
            hit_idx = torch.nonzero(sizes == target_a, as_tuple=False).squeeze(-1)
            if hit_idx.numel() > 0:
                rows_np = states_bool[hit_idx].detach().cpu().numpy().astype(np.uint8)
                packed = np.packbits(rows_np, axis=1)
                bucket = collected_by_size[target_a]
                for row_bytes in packed:
                    if len(bucket) >= cap:
                        break
                    bucket.add(row_bytes.tobytes())

    for restart in range(num_restarts):
        empty = torch.zeros((batch_size, num_v), dtype=torch.bool, device=device)
        cur = batched_luby_fill(empty, noise_scale=0.8)
        total_evaluated += batch_size
        harvest_batch(cur)

        cur_sizes = cur.sum(dim=1)
        for step in range(lns_steps_per_restart):
            # Mix small 2-4 vertex kicks (for 1/2-exchange basin mapping) with regional 3x3x3 torus destruction
            if step % 3 != 0:
                # Destroy k_drop in {2, 3, 4} random vertices from current independent set
                rand_u = torch.rand((batch_size, num_v), device=device, generator=gen)
                in_set_scores = torch.where(cur, rand_u, torch.full_like(rand_u, 2.0))
                k_drop = 2 + (step % 3)
                drop_idx = torch.topk(in_set_scores, k=k_drop, dim=1, largest=False).indices
                partial = cur.clone()
                partial.scatter_(1, drop_idx, False)
            else:
                centers = torch.randint(0, num_v, (batch_size,), device=device, generator=gen)
                reg_mask = ball_r1_masks[centers]
                partial = cur & ~reg_mask

            cand = batched_luby_fill(partial, noise_scale=0.45)
            total_evaluated += batch_size
            harvest_batch(cand)

            cand_sizes = cand.sum(dim=1)
            # Accept >= size (plateau walk explores reconfiguration components!) or rare 1-drop escape
            accept = (cand_sizes >= cur_sizes) | (
                (cand_sizes == cur_sizes - 1)
                & (torch.rand((batch_size,), device=device, generator=gen) < 0.04)
            )
            cur = torch.where(accept.unsqueeze(1), cand, cur)
            cur_sizes = torch.where(accept, cand_sizes, cur_sizes)

    # Unpack and strictly verify every collected independent set on CPU
    def unpack_and_verify(packed_set: Set[bytes], expected_a: int) -> List[int]:
        masks_int: List[int] = []
        for b in sorted(packed_set):
            arr = np.unpackbits(np.frombuffer(b, dtype=np.uint8))[:num_v]
            idxs = np.flatnonzero(arr)
            bitmask = 0
            for v in idxs:
                bitmask |= 1 << int(v)
            cnt = verify_independent_bitmask(bitmask, closed_masks_cpu)
            require(cnt == expected_a, f"Verified count {cnt} != {expected_a}")
            masks_int.append(bitmask)
        return masks_int

    verified_33 = unpack_and_verify(collected_by_size[33], 33)
    verified_32 = unpack_and_verify(collected_by_size[32], 32)
    verified_31 = unpack_and_verify(collected_by_size[31], 31)

    # Analyze R_{a, 1} (1-point exchange) and R_{a, <=2} (<=2-point exchange) on top non-empty levels
    def analyze_1_and_2_exchange(masks: Sequence[int], a: int, max_n_for_2ex: int = 4000) -> Dict[str, Any]:
        r1 = analyze_1exchange_graph_bitmasks(masks, a)
        sub_masks = list(masks[:max_n_for_2ex])
        m = len(sub_masks)
        if m == 0:
            r1["two_point_exchange_analysis"] = {"num_sets_analyzed": 0}
            return r1
        # Exact pairwise intersection matrix on GPU/CPU for <= 2-point exchange (|I cap J| >= a - 2)
        mat = np.zeros((m, num_v), dtype=np.float32)
        for i, bmask in enumerate(sub_masks):
            rem = bmask
            while rem:
                lsb = rem & -rem
                mat[i, lsb.bit_length() - 1] = 1.0
                rem ^= lsb
        mat_t = torch.tensor(mat, device=device)
        inter = (mat_t @ mat_t.T).round().to(torch.int32).cpu().numpy()
        uf2 = UnionFind(m)
        edges_le2 = 0
        isolated_le2 = 0
        for i in range(m):
            row = inter[i]
            nbrs = np.flatnonzero((row >= a - 2) & (row < a))
            if nbrs.size == 0:
                isolated_le2 += 1
            for j in nbrs:
                if j > i:
                    edges_le2 += 1
                    uf2.union(i, int(j))
        comps2 = uf2.component_sizes()
        r1["two_point_exchange_analysis"] = {
            "num_sets_analyzed": m,
            "num_le2_exchange_edges": edges_le2,
            "num_connected_components_le2": uf2.num_components,
            "largest_component_size_le2": comps2[0] if comps2 else 0,
            "largest_component_fraction_le2": round(comps2[0] / m, 6) if m > 0 else 0.0,
            "isolated_basins_under_le2_exchange": isolated_le2,
            "top_10_component_sizes_le2": comps2[:10],
        }
        return r1

    # Symmetry orbit count on a = 33 (canonical minimum bit-tuple under all 16,464 automorphisms)
    orbit_summary: Dict[str, Any] = {"automorphism_group_order": 16464}
    if verified_33:
        auts = build_c7_d3_automorphisms(coords)  # (16464, 343)
        sample_33 = verified_33[:500]
        canonical_reps: Set[bytes] = set()
        for bmask in sample_33:
            verts = [v for v in range(num_v) if (bmask >> v) & 1]
            # auts[:, verts] gives (16464, 33) mapped vertex indices; sort each row and pick lex-min
            imgs = np.sort(auts[:, verts], axis=1)
            lex_order = np.lexsort(imgs.T[::-1])
            canon = imgs[lex_order[0]].tobytes()
            canonical_reps.add(canon)
        orbit_summary["a33_sets_checked_for_orbits"] = len(sample_33)
        orbit_summary["distinct_symmetry_orbits_found_at_a33"] = len(canonical_reps)
    else:
        orbit_summary["a33_sets_checked_for_orbits"] = 0
        orbit_summary["distinct_symmetry_orbits_found_at_a33"] = 0

    return {
        "graph": "C_7^{\\boxtimes 3}",
        "num_vertices": 343,
        "known_alpha": 33,
        "device": str(device),
        "batch_size": batch_size,
        "num_restarts": num_restarts,
        "lns_steps_per_restart": lns_steps_per_restart,
        "total_trajectories_evaluated": total_evaluated,
        "elapsed_sec": round(time.time() - t0, 3),
        "sampled_size_histogram": {str(k): v for k, v in sorted(maximal_size_hist.items())},
        "distinct_verified_sets_harvested": {
            "a_eq_33": len(verified_33),
            "a_eq_32": len(verified_32),
            "a_eq_31": len(verified_31),
        },
        "symmetry_orbit_analysis": orbit_summary,
        "reconfiguration_a33": analyze_1_and_2_exchange(verified_33, 33),
        "reconfiguration_a32": analyze_1_and_2_exchange(verified_32, 32),
        "reconfiguration_a31": analyze_1_and_2_exchange(verified_31, 31, max_n_for_2ex=2000),
    }


def run_exact_2d_analysis(n: int, alpha_expected: int) -> Dict[str, Any]:
    t0 = time.time()
    coords, closed_masks, _ = build_strong_cycle_graph(n, 2)
    num_v = len(coords)
    by_size, maximal_masks = enumerate_all_independent_sets_bitmask(num_v, closed_masks)
    alpha_found = max(by_size.keys())
    require(
        alpha_found == alpha_expected,
        f"C_{n}^2 exact alpha mismatch: found {alpha_found}, expected {alpha_expected}",
    )
    # Verify all top-3 level independent sets explicitly
    for a in (alpha_found, alpha_found - 1, alpha_found - 2):
        for m in by_size.get(a, []):
            verify_independent_bitmask(m, closed_masks)

    r_graphs = {
        f"a_eq_{a}": analyze_1exchange_graph_bitmasks(by_size.get(a, []), a)
        for a in (alpha_found, alpha_found - 1, alpha_found - 2)
    }
    barriers = compute_exact_minimax_barriers(by_size, maximal_masks, alpha_found)
    return {
        "graph": f"C_{n}^{{\\boxtimes 2}}",
        "num_vertices": num_v,
        "exact_alpha": alpha_found,
        "elapsed_sec": round(time.time() - t0, 3),
        "reconfiguration_1exchange": r_graphs,
        "exact_minimax_barriers": barriers,
    }


def run_experiment(
    out_dir: str = DEFAULT_OUT_DIR,
    batch_size: int = 2048,
    num_restarts: int = 16,
    lns_steps: int = 180,
    seed: int = 20261210,
) -> Dict[str, Any]:
    t_start = time.time()
    out_path = pathlib.Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print(f"[RIGID-01] Starting Experiment B6 on device={device}")
    c5_sq = run_exact_2d_analysis(n=5, alpha_expected=5)
    print(
        f"[RIGID-01] C_5^2 exact: |I_5|={c5_sq['reconfiguration_1exchange']['a_eq_5']['num_independent_sets']}, "
        f"R_{{5,1}} comps={c5_sq['reconfiguration_1exchange']['a_eq_5']['num_connected_components']}, "
        f"max barrier (1-ex)={c5_sq['exact_minimax_barriers']['max_barrier_between_maximum_sets_with_1exchange']}"
    )

    c7_sq = run_exact_2d_analysis(n=7, alpha_expected=10)
    print(
        f"[RIGID-01] C_7^2 exact: |I_10|={c7_sq['reconfiguration_1exchange']['a_eq_10']['num_independent_sets']}, "
        f"R_{{10,1}} comps={c7_sq['reconfiguration_1exchange']['a_eq_10']['num_connected_components']}, "
        f"max barrier (1-ex)={c7_sq['exact_minimax_barriers']['max_barrier_between_maximum_sets_with_1exchange']}"
    )

    c7_cube = gpu_sample_c7_d3(
        device=device,
        batch_size=batch_size,
        num_restarts=num_restarts,
        lns_steps_per_restart=lns_steps,
        seed=seed,
    )
    print(
        f"[RIGID-01] C_7^3 GPU sampling: harvested a=33:{c7_cube['distinct_verified_sets_harvested']['a_eq_33']}, "
        f"a=32:{c7_cube['distinct_verified_sets_harvested']['a_eq_32']} | "
        f"R_{{33,1}} comps={c7_cube['reconfiguration_a33']['num_connected_components']}, "
        f"R_{{33,<=2}} comps={c7_cube['reconfiguration_a33']['two_point_exchange_analysis'].get('num_connected_components_le2', 0)}"
    )

    result: Dict[str, Any] = {
        "experiment_id": "B6_RIGID_01",
        "title": "Topology of Computational Rigidity in Strong Cycle Powers",
        "device": str(device),
        "seed": seed,
        "total_elapsed_sec": round(time.time() - t_start, 3),
        "exact_c5_square": c5_sq,
        "exact_c7_square": c7_sq,
        "gpu_sampled_c7_cube": c7_cube,
        "highlights": {
            "c5_sq_alpha5_count": c5_sq["reconfiguration_1exchange"]["a_eq_5"]["num_independent_sets"],
            "c5_sq_R5_1_components": c5_sq["reconfiguration_1exchange"]["a_eq_5"]["num_connected_components"],
            "c5_sq_max_barrier_1ex": c5_sq["exact_minimax_barriers"]["max_barrier_between_maximum_sets_with_1exchange"],
            "c7_sq_alpha10_count": c7_sq["reconfiguration_1exchange"]["a_eq_10"]["num_independent_sets"],
            "c7_sq_R10_1_components": c7_sq["reconfiguration_1exchange"]["a_eq_10"]["num_connected_components"],
            "c7_sq_max_barrier_1ex": c7_sq["exact_minimax_barriers"]["max_barrier_between_maximum_sets_with_1exchange"],
            "c7_cube_a33_harvested": c7_cube["distinct_verified_sets_harvested"]["a_eq_33"],
            "c7_cube_a33_R1_components": c7_cube["reconfiguration_a33"]["num_connected_components"],
            "c7_cube_a33_Rle2_components": c7_cube["reconfiguration_a33"]["two_point_exchange_analysis"].get(
                "num_connected_components_le2", 0
            ),
            "c7_cube_a33_isolated_le2": c7_cube["reconfiguration_a33"]["two_point_exchange_analysis"].get(
                "isolated_basins_under_le2_exchange", 0
            ),
        },
    }

    dest = out_path / "b6_rigid01.json"
    dest.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[RIGID-01] Saved results to {dest} ({result['total_elapsed_sec']}s)")
    return result


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Project JANUS B6 (RIGID-01)")
    parser.add_argument("--out-dir", type=str, default=DEFAULT_OUT_DIR)
    parser.add_argument("--batch-size", type=int, default=2048)
    parser.add_argument("--restarts", type=int, default=16)
    parser.add_argument("--lns-steps", type=int, default=180)
    parser.add_argument("--seed", type=int, default=20261210)
    args, _ = parser.parse_known_args(argv)
    return args


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    run_experiment(
        out_dir=args.out_dir,
        batch_size=args.batch_size,
        num_restarts=args.restarts,
        lns_steps=args.lns_steps,
        seed=args.seed,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
