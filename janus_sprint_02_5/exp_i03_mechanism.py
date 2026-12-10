#!/usr/bin/env python3
"""Project JANUS Sprint 02.5 - Part A2 (`exp_i03_mechanism.py`): Track I Mechanism & Carry Collision.

Lightweight exact CPU analysis (< 3s) saving `i03_mechanism.json` to
`G:\\マイドライブ\\project_janus\\sprint_02_5\\results\\` (or `--out-dir`):

1. I03-1 (Theorem I3 — Perfect Coverage, Total Mis-Transport 4-Point Counterexample):
   Evaluates 4x4 PSD kernels for eps in {0, 1e-3, 1e-2, 1e-1}:
     K_good(eps)  = [[I_2, I_2], [I_2, I_2]] + eps * I_4
     K_wrong(eps) = [[I_2, P^T], [P,   I_2]] + eps * I_4   (P = [[0, 1], [1, 0]])
   on 2 training points T = {0, 1} (classes 0, 1; Y_T = I_2) and 2 unseen points U = {2, 3}
   (classes 0, 1; Y_U = I_2). Strictly verifies:
     - Identical eigenvalues {2 + eps, 2 + eps, eps, eps}
     - Identical Kernel Coverage Gap KCG(K_good) == KCG(K_wrong) (0.0000 at eps = 0!)
     - Exact separation of one-hot Generalization Transport Error GTE: 0.0 vs 2.0 at eps = 0
       (and eps^2/(1+eps)^2 vs (1 + (1+eps)^2)/(1+eps)^2 for eps > 0)
     - Classification accuracy: 100.0% vs 0.0% across all eps!

2. I03-2 (C_7^{\\boxtimes 2} Inter-Class Transport Matrix M_{ab} & Carry-Boundary Separation):
   For `Rep_A_onehot`, `Rep_B_perm`, and `Rep_C_aligned` on C_7^{\\boxtimes 2} (n=7, d=2, K=10,
   30 train states + 10 unseen corner states):
     - Computes exact fixed 3-layer ReLU Analytic NTK 10x10 class-to-class transport matrix
       M_{a, b} = sum_{t in T_b} [K_UT (K_TT + ridge I)^{-1}]_{u_a, t}.
     - Computes per-unseen-point true-class margin m_a = M_{a, a} - max_{b != a} M_{a, b}.
     - Dissects `Rep_C_aligned` into base-7 carry-rollover boundary points vs carry-free points
       (both test-corner rollover a in {1, 8} and ball-level carry/row-collision strata),
       quantifying Acc_{carry} vs Acc_{no_carry}.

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

DEFAULT_WIN_OUT = r"G:\マイドライブ\project_janus\sprint_02_5\results"
DEFAULT_COLAB_OUT = "/content/drive/MyDrive/project_janus/sprint_02_5/results"


def default_out_dir() -> str:
    if pathlib.Path(r"G:\マイドライブ").exists():
        return DEFAULT_WIN_OUT
    return DEFAULT_COLAB_OUT


def require(cond: bool, msg: str) -> None:
    if not cond:
        raise RuntimeError(f"[I03 MECHANISM CHECK FAILED] {msg}")


# ============================================================================
# 1. I03-1: Theorem I3 — 4-Point Perfect Coverage vs Total Mis-Transport
# ============================================================================
def run_i03_1_theorem_i3() -> Dict[str, Any]:
    I2 = np.eye(2, dtype=np.float64)
    P = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.float64)
    I4 = np.eye(4, dtype=np.float64)

    Y_T_01 = I2.copy()  # Class 0 -> [1, 0], Class 1 -> [0, 1]
    Y_U_01 = I2.copy()
    Y_T_signed = np.array([[1.0], [-1.0]], dtype=np.float64)
    Y_U_signed = np.array([[1.0], [-1.0]], dtype=np.float64)
    true_u = np.array([0, 1], dtype=np.int64)

    eps_list = [0.0, 1e-3, 1e-2, 1e-1]
    records: List[Dict[str, Any]] = []

    for eps in eps_list:
        K_good = np.block([[I2, I2], [I2, I2]]) + eps * I4
        K_wrong = np.block([[I2, P.T], [P, I2]]) + eps * I4

        eig_g = np.sort(np.linalg.eigvalsh(K_good))
        eig_w = np.sort(np.linalg.eigvalsh(K_wrong))
        eig_diff = float(np.max(np.abs(eig_g - eig_w)))
        require(eig_diff < 1e-14, f"Eigenvalue mismatch at eps={eps}: {eig_diff}")

        def eval_4pt(K: np.ndarray) -> Dict[str, Any]:
            K_TT = K[:2, :2]
            K_UT = K[2:, :2]
            K_UU = K[2:, 2:]
            K_TT_inv = np.linalg.pinv(K_TT, rcond=1e-12) if eps == 0.0 else np.linalg.inv(K_TT)

            kcg = float(1.0 - np.trace(K_UT @ K_TT_inv @ K_UT.T) / np.trace(K_UU))
            Y_hat_01 = K_UT @ (K_TT_inv @ Y_T_01)
            gte_01 = float(np.sum((Y_U_01 - Y_hat_01) ** 2) / np.sum(Y_U_01 ** 2))

            Y_hat_signed = K_UT @ (K_TT_inv @ Y_T_signed)
            gte_signed = float(np.sum((Y_U_signed - Y_hat_signed) ** 2) / np.sum(Y_U_signed ** 2))

            preds = np.argmax(Y_hat_01, axis=1)
            acc = float(np.mean(preds == true_u))
            return {
                "kcg": round(kcg, 8),
                "gte_onehot": round(gte_01, 8),
                "gte_centered_signed": round(gte_signed, 8),
                "accuracy": round(acc, 6),
                "transport_matrix_M_2x2": [[round(float(v), 6) for v in row] for row in Y_hat_01.tolist()],
            }

        res_g = eval_4pt(K_good)
        res_w = eval_4pt(K_wrong)

        require(abs(res_g["kcg"] - res_w["kcg"]) < 1e-12, f"KCG differed at eps={eps}")
        require(res_g["accuracy"] == 1.0 and res_w["accuracy"] == 0.0, f"Accuracy != 1 vs 0 at eps={eps}")
        if eps == 0.0:
            require(
                abs(res_g["kcg"]) < 1e-12
                and abs(res_g["gte_onehot"] - 0.0) < 1e-12
                and abs(res_w["gte_onehot"] - 2.0) < 1e-12,
                f"Theorem I3 eps=0 exact identity failed: {res_g} vs {res_w}",
            )

        records.append(
            {
                "eps": eps,
                "eigenvalues_sorted": [round(float(x), 8) for x in eig_g.tolist()],
                "max_eigenvalue_diff": eig_diff,
                "identical_kcg": res_g["kcg"],
                "K_good": res_g,
                "K_wrong": res_w,
            }
        )

    return {
        "sub_experiment": "I03-1_Theorem_I3_4Point_Perfect_Coverage_Wrong_Transport",
        "all_4_eps_verified": True,
        "records": records,
    }


# ============================================================================
# 2. I03-2: C_7^2 Inter-Class Transport Matrix M_{ab} & Carry Dissection
# ============================================================================
def find_c7_sq_codebook() -> List[Tuple[int, int]]:
    coords = list(itertools.product(range(7), repeat=2))
    num_v = len(coords)
    closed_masks = [0] * num_v
    for u, cu in enumerate(coords):
        m = 0
        for v, cv in enumerate(coords):
            if all(((a - b) % 7) in (0, 1, 6) for a, b in zip(cu, cv)):
                m |= 1 << v
        closed_masks[u] = m

    order = sorted(range(num_v), key=lambda idx: (2 * coords[idx][0] + 3 * coords[idx][1]) % 9)
    all_full = (1 << num_v) - 1
    sol: List[int] = []

    def backtrack(chosen: int, avail: int, cnt: int) -> bool:
        if cnt == 10:
            sol.append(chosen)
            return True
        if avail.bit_count() < 10 - cnt:
            return False
        for v in order:
            bit = 1 << v
            if avail & bit:
                avail ^= bit
                if backtrack(chosen | bit, avail & ~closed_masks[v], cnt + 1):
                    return True
        return False

    ok = backtrack(0, all_full, 0)
    require(ok and len(sol) == 1, "Failed to build C_7^2 size-10 codebook")
    return [coords[v] for v in range(num_v) if (sol[0] >> v) & 1]


def analytic_relu3_ntk_np(X: np.ndarray) -> np.ndarray:
    """Exact float64 infinite-width 3-layer ReLU NTK on CPU."""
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
    theta3 = theta2 * dot2 + sig2
    return theta3


def run_i03_2_c7_transport_and_carry(seed: int = 20261210) -> Dict[str, Any]:
    n, d, k_cw = 7, 2, 10
    all_states = list(itertools.product(range(n), repeat=d))
    state_to_id = {s: i for i, s in enumerate(all_states)}
    num_states = len(all_states)
    codewords = find_c7_sq_codebook()
    offsets = list(itertools.product((0, 1), repeat=d))

    # Build balls in exact class order a = 0..9
    balls: List[List[int]] = []
    train_sids: List[int] = []
    train_labels: List[int] = []
    unseen_sids: List[int] = []
    unseen_labels: List[int] = []

    for a, cw in enumerate(codewords):
        b_ids: List[int] = []
        for off_i, eps in enumerate(offsets):
            sid = state_to_id[((cw[0] + eps[0]) % n, (cw[1] + eps[1]) % n)]
            b_ids.append(sid)
            if off_i < 3:
                train_sids.append(sid)
                train_labels.append(a)
            else:
                unseen_sids.append(sid)
                unseen_labels.append(a)
        balls.append(b_ids)

    # Active set ordered cleanly as [30 train states, 10 unseen states (classes 0..9)]
    ordered_act_sids = train_sids + unseen_sids
    n_tr = len(train_sids)  # 30
    n_un = len(unseen_sids)  # 10
    tr_idx = np.arange(0, n_tr, dtype=np.int64)
    un_idx = np.arange(n_tr, n_tr + n_un, dtype=np.int64)
    Y_T_01 = np.eye(k_cw, dtype=np.float64)[np.array(train_labels, dtype=np.int64)]  # (30, 10)
    Y_U_01 = np.eye(k_cw, dtype=np.float64)[np.array(unseen_labels, dtype=np.int64)]  # (10, 10) = I_10
    Y_T_c = Y_T_01 - (1.0 / k_cw)
    Y_U_c = Y_U_01 - (1.0 / k_cw)

    # Exact Sprint 01 representations on C_7^2 (matching RNG seed + 7919*7 + 131*2)
    rng = np.random.default_rng(seed + 7919 * n + 131 * d)
    base_onehot = np.zeros((num_states, d * n), dtype=np.float64)
    for sid, (c0, c1) in enumerate(all_states):
        base_onehot[sid, c0] = 1.0
        base_onehot[sid, n + c1] = 1.0

    # Match exact RNG call sequence in exp_b1_nac01.py / exp_nac02_suite.py:
    _ = np.linalg.qr(rng.standard_normal((d * n, 2 * d)))  # Rep_A_sincos QR draw
    perm_b = rng.permutation(num_states)

    # Rep_C_aligned bijection
    perm_c = np.full((num_states,), -1, dtype=np.int64)
    used = set()
    cur = 0
    for b_ids in balls:
        for sid in b_ids:
            perm_c[sid] = cur
            used.add(cur)
            cur += 1
    for sid in range(num_states):
        if perm_c[sid] == -1:
            while cur in used:
                cur += 1
            perm_c[sid] = cur
            used.add(cur)
            cur += 1

    rep_perms = {
        "Rep_A_onehot": np.arange(num_states, dtype=np.int64),
        "Rep_B_perm": perm_b,
        "Rep_C_aligned": perm_c,
    }

    rep_analyses: Dict[str, Any] = {}
    for r_name, pi in rep_perms.items():
        X_act = base_onehot[pi[ordered_act_sids]]  # (40, 14)
        K_ntk = analytic_relu3_ntk_np(X_act)
        K_TT = K_ntk[np.ix_(tr_idx, tr_idx)]
        K_UT = K_ntk[np.ix_(un_idx, tr_idx)]
        W_UT = K_UT @ np.linalg.solve(K_TT + 1e-7 * np.eye(n_tr), np.eye(n_tr))  # (10, 30)

        # 10x10 class-to-class transport matrix M_{a, b} (one-hot and centered)
        M_01 = W_UT @ Y_T_01  # (10, 10)
        M_c = W_UT @ Y_T_c    # (10, 10)
        # Note: argmax_b M_01[a, b] and argmax_b M_c[a, b] are identical when row sums of W_UT are ~1,
        # and M_c is the exact centered prediction used in I02-A! Let's record both M_01 and exact margins of M_c.
        per_point: List[Dict[str, Any]] = []

        for a in range(k_cw):
            mapped_tr = [all_states[int(pi[balls[a][j]])] for j in range(3)]
            mapped_un = all_states[int(pi[balls[a][3]])]

            row_scores = M_c[a]
            true_sc = float(row_scores[a])
            rivals = [(float(row_scores[b]), b) for b in range(k_cw) if b != a]
            max_riv_sc, top_riv_b = max(rivals, key=lambda x: x[0])
            margin = true_sc - max_riv_sc
            pred_cls = int(np.argmax(row_scores))
            correct = (pred_cls == a)

            # Carry flags for Rep_C_aligned (1D base-7 cursor 4a .. 4a+3):
            tr_rows = {c[0] for c in mapped_tr}
            un_row = mapped_un[0]
            test_corner_carry_jump = (un_row not in tr_rows)  # True for a in {1, 8} on Rep_C!
            ball_has_any_carry = (len(tr_rows | {un_row}) > 1)  # True for a in {1, 3, 5, 8} on Rep_C!

            per_point.append(
                {
                    "true_class_a": a,
                    "mapped_train_coords": [list(c) for c in mapped_tr],
                    "mapped_unseen_coord": list(mapped_un),
                    "test_corner_carry_rollover": test_corner_carry_jump,
                    "ball_spans_multiple_rows_carry": ball_has_any_carry,
                    "predicted_class": pred_cls,
                    "is_correct": correct,
                    "true_class_score_Mc": round(true_sc, 6),
                    "top_rival_class": top_riv_b,
                    "top_rival_score_Mc": round(max_riv_sc, 6),
                    "margin_m_a": round(margin, 6),
                    "transport_M01_diag": round(float(M_01[a, a]), 6),
                }
            )

        diag_mean = float(np.mean(np.diag(M_01)))
        offdiag_max = float(np.max(M_01 - np.diag(np.diag(M_01))))
        total_acc = float(np.mean([pt["is_correct"] for pt in per_point]))

        rep_entry: Dict[str, Any] = {
            "overall_ntk_unseen_acc": round(total_acc, 6),
            "mean_self_transport_M01_aa": round(diag_mean, 6),
            "max_cross_class_mis_transport_M01_ab": round(offdiag_max, 6),
            "mean_margin_m_a": round(float(np.mean([pt["margin_m_a"] for pt in per_point])), 6),
            "inter_class_transport_matrix_M01_10x10": [
                [round(float(v), 5) for v in row] for row in M_01.tolist()
            ],
            "centered_logit_matrix_Mc_10x10": [
                [round(float(v), 5) for v in row] for row in M_c.tolist()
            ],
            "per_unseen_point_anatomy": per_point,
        }

        if r_name == "Rep_C_aligned":
            # Split 1: Test-corner carry jump (a in {1, 8}: u_a rolled over to (1,0) and (5,0)) vs no test jump
            tc_pts = [pt for pt in per_point if pt["test_corner_carry_rollover"]]
            ntc_pts = [pt for pt in per_point if not pt["test_corner_carry_rollover"]]
            # Split 2: Ball spans carry boundary (a in {1, 3, 5, 8}) vs single-row ball (a in {0, 2, 4, 6, 7, 9})
            bc_pts = [pt for pt in per_point if pt["ball_spans_multiple_rows_carry"]]
            nbc_pts = [pt for pt in per_point if not pt["ball_spans_multiple_rows_carry"]]

            rep_entry["carry_collision_dissection"] = {
                "test_corner_carry_classes": [pt["true_class_a"] for pt in tc_pts],
                "Acc_test_corner_carry": round(float(np.mean([pt["is_correct"] for pt in tc_pts])), 6),
                "mean_margin_test_corner_carry": round(float(np.mean([pt["margin_m_a"] for pt in tc_pts])), 6),
                "no_test_corner_carry_classes": [pt["true_class_a"] for pt in ntc_pts],
                "Acc_no_test_corner_carry": round(float(np.mean([pt["is_correct"] for pt in ntc_pts])), 6),
                "mean_margin_no_test_corner_carry": round(float(np.mean([pt["margin_m_a"] for pt in ntc_pts])), 6),
                "any_ball_carry_classes": [pt["true_class_a"] for pt in bc_pts],
                "Acc_any_ball_carry": round(float(np.mean([pt["is_correct"] for pt in bc_pts])), 6),
                "mean_margin_any_ball_carry": round(float(np.mean([pt["margin_m_a"] for pt in bc_pts])), 6),
                "carry_free_ball_classes": [pt["true_class_a"] for pt in nbc_pts],
                "Acc_carry_free_balls": round(float(np.mean([pt["is_correct"] for pt in nbc_pts])), 6),
                "mean_margin_carry_free_balls": round(float(np.mean([pt["margin_m_a"] for pt in nbc_pts])), 6),
            }

        rep_analyses[r_name] = rep_entry

    return {
        "sub_experiment": "I03-2_C7_Square_Inter_Class_Transport_and_Carry_Separation",
        "codewords": [list(c) for c in codewords],
        "representations": rep_analyses,
    }


def run_experiment(out_dir: str | None = None, seed: int = 20261210) -> Dict[str, Any]:
    t0 = time.time()
    resolved_out = pathlib.Path(out_dir if out_dir else default_out_dir())
    resolved_out.mkdir(parents=True, exist_ok=True)

    i03_1 = run_i03_1_theorem_i3()
    i03_2 = run_i03_2_c7_transport_and_carry(seed=seed)

    result = {
        "experiment_id": "I03_MECHANISM_AND_CARRY_COLLISION",
        "elapsed_sec": round(time.time() - t0, 3),
        "I03_1_theorem_i3_counterexample": i03_1,
        "I03_2_c7_transport_and_carry_dissection": i03_2,
    }

    dest = resolved_out / "i03_mechanism.json"
    dest.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[I03 MECHANISM] Completed in {result['elapsed_sec']}s -> saved {dest}")
    return result


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Project JANUS Sprint 02.5 - I03 Mechanism")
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
