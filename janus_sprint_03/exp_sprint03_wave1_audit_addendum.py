#!/usr/bin/env python3
"""Project JANUS Sprint 03 Wave 1 - Addendum CPU Audit (`exp_sprint03_wave1_audit_addendum.py`).

Ultra-lightweight pure-NumPy CPU script (< 2s) reading existing Sprint 03 Wave 1 result JSONs
(`i03_r1_dynamic_ntk.json`, `x01_x04_repairability.json`, plus Sprint 02.5 `i03_3_repD_repair.json`
reference where applicable) and computing all technical-inspection addendum metrics into
`G:\\マイドライブ\\project_janus\\sprint_03\\results\\sprint03_wave1_audit_addendum.json`:

1. `I03-R1` Addendum:
   - Explicit data-persistence disclosure: raw N x N kernels K^{(s)}(t) and full 10x10 dynamic
     transport matrices M^{(s)}(t) / per-class margins m_a(t) at t > 0 were not persisted in
     `i03_r1_dynamic_ntk.json`.
   - Exact single-matrix reconstruction on the persisted ensemble-mean empirical kernel
     bar{K}(t) = (1/8) sum_s K^{(s)}(t) via the Frobenius Law of Cosines from (D_K(t), d_cos(t)):
       * Kernel scale s_K(t) = ||K_t||_F / ||K_0||_F (unique positive root for D_K >= 1; both
         positive algebraic branches [s_{K,-}, s_{K,+}] reported transparently when 0 < D_K < 1),
       * Normalized shape change D_shape(t) = ||K_t/||K_t||_F - K_0/||K_0||_F||_F = sqrt(2 d_cos(t)),
       * Scale-corrected minimum residuals:
           D_rescale_rel_Kt(t) = min_alpha ||K_t - alpha K_0||_F / ||K_t||_F = sin(theta(t)),
           D_rescale_rel_K0(t) = min_alpha ||K_t - alpha K_0||_F / ||K_0||_F = s_K(t) sin(theta(t)),
     alongside 8-seed plug-in / Jensen bounds and the persisted scale-invariant repair ratio
     `repair_to_train_norm_ratio` = C_repair(t) / ||f_T||_{K(t)}.
   - Transport matrix M(t) diagnostics: persisted M_diag(t), max_{a != b} M_{ab}(t), exact
     two-sided Frobenius bounds [M_off_F_lower, M_off_F_upper] on M_{off,F}(t) derived from
     persisted `gte_onehot(t)` and `M_diag(t)`, PLUS exact t = 0 Analytic NTK full 10x10 M(0),
     exact M_diag(0), exact M_{off,F}(0), and exact per-class margins m_0(0), ..., m_9(0).
   - Verbatim AST/source specification of `autograd_empirical_ntk_self_check_rel_err`
     (`1.0453776786681825e-16`), clarifying the exact output-axis trace contraction
     K_{ij} = sum_{c=0}^{K-1} <grad_theta f_c(x_i), grad_theta f_c(x_j)>.

2. `X04 / X01` Addendum:
   - `X04`: lambda_min(S_U), lambda_max(S_U), kappa_2(S_U), and exact normalized Schur projection
     residual ||S_U S_U^+ E_U - E_U||_F / ||E_U||_F (and training interpolation residual) across
     all 6 representations on C_7^2 and C_5^3 and all tolerances 1e-6 .. 1e-12.
   - `X01`: Explicit audit of eps = 0 (`exact_repair_feasible = False`, `irreparable_fraction = 1.0`,
     `exact_feasible_repair_cost = "INF_INFEASIBLE"` vs `min_projected_subspace_repair_norm = 0.0`),
     plus code-inspection confirmation that `exp_x01_x04_repairability.py` constructed K_full
     directly in 4x4 Gram-block form, supplemented here by an explicit 4x4 (rank-2 at eps=0,
     rank-4 at eps>0) feature-matrix factorization Phi = [Phi_T; Phi_U] reproducing K_full and
     2/eps minimum-norm parameter repair to < 1e-14.

Strict compliance: zero `assert` statements; `parse_known_args()` support.
"""

from __future__ import annotations

import argparse
import json
import math
import pathlib
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

THIS_DIR = pathlib.Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

import exp_x01_x04_repairability as x01_x04_mod  # noqa: E402

DEFAULT_WIN_RES_DIR = r"G:\マイドライブ\project_janus\sprint_03\results"
DEFAULT_COLAB_RES_DIR = "/content/drive/MyDrive/project_janus/sprint_03/results"


def default_res_dir() -> str:
    if pathlib.Path(r"G:\マイドライブ").exists():
        return DEFAULT_WIN_RES_DIR
    return DEFAULT_COLAB_RES_DIR


def require(cond: bool, msg: str) -> None:
    if not cond:
        raise RuntimeError(f"[SPRINT03 WAVE1 ADDENDUM FAILED] {msg}")


# ============================================================================
# Part 1: I03-R1 Addendum
# ============================================================================
def reconstruct_scale_shape_rescale_from_dk_dcos(dk: float, d_cos: float) -> Dict[str, Any]:
    """Exact Frobenius Law-of-Cosines reconstruction for a single matrix pair (K_t, K_0).

    Given D_K = ||K_t - K_0||_F / ||K_0||_F and d_cos = 1 - <K_t, K_0>_F / (||K_t||_F ||K_0||_F):
      cos(theta) = 1 - d_cos
      sin(theta) = sqrt(max(0, 1 - cos^2(theta))) = sqrt(max(0, d_cos * (2 - d_cos)))
      D_shape    = ||K_t/||K_t||_F - K_0/||K_0||_F||_F = sqrt(2 * d_cos)
      D_rescale_rel_Kt = min_alpha ||K_t - alpha K_0||_F / ||K_t||_F = sin(theta)
      (s_K - cos(theta))^2 = D_K^2 - sin^2(theta).
    """
    d_cos_clamped = max(0.0, min(2.0, float(d_cos)))
    cos_t = 1.0 - d_cos_clamped
    sin_sq = max(0.0, d_cos_clamped * (2.0 - d_cos_clamped))
    sin_t = math.sqrt(sin_sq)
    d_shape = math.sqrt(2.0 * d_cos_clamped)

    if dk == 0.0 and d_cos_clamped == 0.0:
        return {
            "s_K_unique": True,
            "s_K_primary": 1.0,
            "s_K_branches_if_ambiguous": [1.0],
            "D_shape": 0.0,
            "D_rescale_rel_Kt_sin_theta": 0.0,
            "D_rescale_rel_K0_primary": 0.0,
            "pure_scale_fraction_of_D_K": 0.0,
        }

    disc = max(0.0, dk * dk - sin_sq)
    root_disc = math.sqrt(disc)
    s_plus = cos_t + root_disc
    s_minus = cos_t - root_disc

    # Since s_K = ||K_t||_F / ||K_0||_F > 0 strictly, s_minus <= 0 (i.e. D_K >= 1) makes s_plus unique!
    unique = s_minus <= 1e-12
    branches = [round(s_plus, 6)] if unique else [round(s_minus, 6), round(s_plus, 6)]
    d_resc_k0 = s_plus * sin_t
    scale_only_drift = abs(s_plus - 1.0)
    scale_frac = min(1.0, scale_only_drift / max(dk, 1e-30))

    return {
        "s_K_unique": unique,
        "s_K_primary": round(s_plus, 6),
        "s_K_branches_if_ambiguous": branches,
        "D_shape": round(d_shape, 6),
        "D_rescale_rel_Kt_sin_theta": round(sin_t, 6),
        "D_rescale_rel_K0_primary": round(d_resc_k0, 6),
        "pure_scale_fraction_of_D_K": round(scale_frac, 6),
    }


def compute_exact_t0_analytic_transport_and_margins(seed: int = 20261210) -> Dict[str, Any]:
    """Compute exact t=0 Analytic NTK full 10x10 M(0), M_diag, M_{off,F}, and per-class margins m_a."""
    out: Dict[str, Any] = {}
    for n, d, k_cw in ((7, 2, 10), (5, 3, 10)):
        ch_key = f"C{n}_d{d}_K{k_cw}"
        ch_info, reps_act = x01_x04_mod.build_channel_and_six_reps(n, d, k_cw, seed=seed)
        n_tr = ch_info["n_train"]
        tr_lbl = ch_info["train_labels"]
        u_lbl = ch_info["unseen_labels"]
        Y_T_01 = np.eye(k_cw, dtype=np.float64)[tr_lbl]
        Y_T_c = Y_T_01 - (1.0 / float(k_cw))

        ch_res: Dict[str, Any] = {}
        for r_name in ("Rep_A_onehot", "Rep_C_aligned", "Rep_D_carry_free"):
            K_ntk = x01_x04_mod.analytic_relu3_ntk_np(reps_act[r_name])
            K_TT = K_ntk[:n_tr, :n_tr]
            K_UT = K_ntk[n_tr:, :n_tr]
            K_TT_pinv, _, _, _ = x01_x04_mod.sym_pinv_eigh(K_TT, relative_tol=1e-10)
            W_UT = K_UT @ K_TT_pinv

            M_01 = W_UT @ Y_T_01  # (10, 10)
            Y_hat_c = W_UT @ Y_T_c
            diag_vec = np.diag(M_01)
            M_off = M_01 - np.diag(diag_vec)
            m_diag = float(np.mean(diag_vec))
            m_off_fro = float(np.linalg.norm(M_off, "fro"))
            per_class_margins = [
                round(
                    float(Y_hat_c[a, u_lbl[a]] - max(Y_hat_c[a, b] for b in range(k_cw) if b != u_lbl[a])),
                    6,
                )
                for a in range(k_cw)
            ]
            ch_res[r_name] = {
                "M_diag": round(m_diag, 6),
                "M_diag_per_class": [round(float(x), 6) for x in diag_vec.tolist()],
                "M_off_fro": round(m_off_fro, 6),
                "M_off_max_entry": round(float(np.max(M_off)), 6),
                "per_class_margins_m_a": per_class_margins,
                "mean_margin": round(float(np.mean(per_class_margins)), 6),
                "min_margin": round(float(np.min(per_class_margins)), 6),
                "negative_margin_classes": [a for a, mv in enumerate(per_class_margins) if mv <= 0.0],
            }
        out[ch_key] = ch_res
    return out


def build_i03_r1_addendum(res_dir: pathlib.Path, seed: int = 20261210) -> Dict[str, Any]:
    i03_path = res_dir / "i03_r1_dynamic_ntk.json"
    require(i03_path.is_file(), f"Missing {i03_path}")
    d_i03 = json.loads(i03_path.read_text(encoding="utf-8"))

    t0_analytic = compute_exact_t0_analytic_transport_and_margins(seed=seed)

    channels_addendum: Dict[str, Any] = {}
    for ch_key, ch_obj in d_i03["channels"].items():
        k_cw = int(ch_obj["channel_spec"]["num_classes"])
        rep_add: Dict[str, Any] = {}
        for r_name, r_obj in ch_obj["representations"].items():
            ckpt_rows: List[Dict[str, Any]] = []
            for ck in r_obj["checkpoints"]:
                em = ck["ensemble_mean_kernel_metrics"]
                # Exact single-matrix Law of Cosines on ensemble-mean kernel bar{K}(t)
                em_rec = reconstruct_scale_shape_rescale_from_dk_dcos(
                    dk=float(em["kernel_drift_rel_fro"]),
                    d_cos=float(em["kernel_cosine_dist"]),
                )
                # Plug-in & Jensen upper bound on 8-seed mean
                mean_dcos = float(ck["kernel_cosine_dist_mean"])
                mean_dk = float(ck["kernel_drift_rel_fro_mean"])
                seed_plugin = reconstruct_scale_shape_rescale_from_dk_dcos(dk=mean_dk, d_cos=mean_dcos)

                # Exact two-sided bounds on M_{off, F}(t) for ensemble-mean kernel bar{K}(t)
                em_m_diag = float(em["mean_self_transport_M_aa"])
                em_m_ab_max = float(em["max_mis_transport_M_ab"])
                em_gte_01 = float(em["gte_onehot"])
                # K * GTE_01 = sum_a (1 - M_aa)^2 + M_{off,F}^2 >= K*(1 - M_diag)^2 + M_{off,F}^2
                m_off_upper_sq = max(0.0, float(k_cw) * em_gte_01 - float(k_cw) * ((1.0 - em_m_diag) ** 2))
                em_m_off_upper = math.sqrt(m_off_upper_sq)
                em_m_off_lower = max(0.0, em_m_ab_max)

                seed_m_diag = float(ck["mean_self_transport_M_aa_mean"])
                seed_m_ab_max = float(ck["max_mis_transport_M_ab_mean"])
                seed_gte_01 = float(ck["gte_onehot_mean"])
                seed_m_off_upper = math.sqrt(
                    max(0.0, float(k_cw) * seed_gte_01 - float(k_cw) * ((1.0 - seed_m_diag) ** 2))
                )

                ckpt_rows.append(
                    {
                        "step": ck["step"],
                        "checkpoint_label": ck["checkpoint_label"],
                        "held_out_acc_mean": ck["held_out_acc_mean"],
                        "ntk_t_held_out_acc_mean": ck["ntk_t_held_out_acc_mean"],
                        "ensemble_bar_K_exact_decomposition": {
                            "D_K_rel_fro": em["kernel_drift_rel_fro"],
                            "d_cos": em["kernel_cosine_dist"],
                            **em_rec,
                        },
                        "per_seed_mean_plugin_and_jensen_bounds": {
                            "D_K_mean": mean_dk,
                            "d_cos_mean": mean_dcos,
                            "D_shape_jensen_upper_bound": round(math.sqrt(2.0 * max(0.0, mean_dcos)), 6),
                            "D_rescale_rel_Kt_jensen_upper_bound": round(
                                math.sqrt(max(0.0, mean_dcos * (2.0 - mean_dcos))), 6
                            ),
                            "s_K_plugin_from_means": seed_plugin["s_K_primary"],
                        },
                        "scale_invariant_repair_metrics": {
                            "raw_repair_cost_centered_mean": ck["repair_cost_centered_mean"],
                            "scale_invariant_repair_to_train_norm_ratio_mean": ck[
                                "repair_to_train_norm_ratio_mean"
                            ],
                            "scale_adjusted_repair_cost_times_sqrt_sK_bar": round(
                                float(em["repair_cost_centered"]) * math.sqrt(max(em_rec["s_K_primary"], 1e-30)),
                                6,
                            ),
                        },
                        "transport_and_margin_metrics": {
                            "M_diag_8seed_mean": seed_m_diag,
                            "M_off_max_entry_8seed_mean": seed_m_ab_max,
                            "M_off_fro_8seed_jensen_upper_bound": round(seed_m_off_upper, 6),
                            "ensemble_bar_K_M_diag": em_m_diag,
                            "ensemble_bar_K_M_off_fro_bounds": [
                                round(em_m_off_lower, 6),
                                round(max(em_m_off_lower, em_m_off_upper), 6),
                            ],
                            "mlp_mean_margin_8seed_mean": ck["mean_margin_mean"],
                            "ntk_t_mean_margin_8seed_mean": ck["ntk_t_mean_margin_mean"],
                        },
                    }
                )

            rep_add[r_name] = {
                "t0_exact_analytic_ntk_full_transport_and_per_class_margins": t0_analytic[ch_key][r_name],
                "final_step_highlight": ckpt_rows[-1],
                "checkpoints": ckpt_rows,
            }
        channels_addendum[ch_key] = rep_add

    return {
        "persisted_data_disclosure": {
            "raw_per_seed_kernels_K_t_persisted": False,
            "raw_10x10_dynamic_M_t_and_per_class_margins_persisted_for_t_gt_0": False,
            "exact_single_matrix_ensemble_bar_K_metrics_persisted": True,
            "reconstruction_method": (
                "For ensemble-mean kernel bar{K}(t) = (1/8) sum_s K^{(s)}(t), both D_K(t) and d_cos(t) "
                "are persisted on the same matrix pair (bar{K}_t, bar{K}_0), uniquely determining "
                "D_shape(t) = sqrt(2 d_cos), D_rescale_rel_Kt(t) = sin(theta), and s_K(t) (uniquely for D_K >= 1, "
                "i.e. all steps t >= 4; both positive quadratic branches reported for t in {1, 2}). "
                "For M_{off,F}(t), exact two-sided bounds [max_{a!=b} M_{ab}, sqrt(K*GTE_01 - K*(1 - M_diag)^2)] "
                "are computed at all checkpoints, supplemented by exact full 10x10 M(0), M_{off,F}(0), and "
                "per-class margins m_0..m_9 on the t=0 Analytic NTK."
            ),
        },
        "autograd_empirical_ntk_self_check_specification": {
            "recorded_rel_err_in_json": d_i03["autograd_empirical_ntk_self_check_rel_err"],
            "function_verified": "exp_i03_r1_dynamic_ntk.compute_batched_empirical_ntk_f64",
            "reference_oracle": "torch.autograd.grad over all 6 parameter tensors [W1, b1, W2, b2, W3, b3]",
            "test_dimensions": {"N_samples": 3, "D_in": 6, "H_hidden": 10, "K_classes": 4, "num_scalar_params": 224},
            "dtype": "torch.float64",
            "output_axis_convention": (
                "Trace-contracted scalar empirical NTK across all K_classes output logits: "
                "K_emp[i, j] = sum_{c=0}^{K-1} <grad_theta f_c(x_i), grad_theta f_c(x_j)> in R^{N x N} "
                "(summed over all K output heads, NOT single-head and NOT uncontracted NK x NK tensor NTK). "
                "Error norm: ||K_fast - K_ref||_F / ||K_ref||_F."
            ),
        },
        "channels": channels_addendum,
    }


# ============================================================================
# Part 2: X04 & X01 Addendum
# ============================================================================
def build_x04_addendum(res_dir: pathlib.Path, seed: int = 20261210) -> Dict[str, Any]:
    x_path = res_dir / "x01_x04_repairability.json"
    require(x_path.is_file(), f"Missing {x_path}")
    d_x = json.loads(x_path.read_text(encoding="utf-8"))
    x04_orig = d_x["X04_existing_kernel_repairability_audit"]["channels"]

    tols = [1e-6, 1e-8, 1e-10, 1e-12]
    channels_out: Dict[str, Any] = {}
    max_json_consistency_diff = 0.0

    for n, d, k_cw in ((7, 2, 10), (5, 3, 10)):
        ch_key = f"C{n}_d{d}_K{k_cw}"
        ch_info, reps_act = x01_x04_mod.build_channel_and_six_reps(n, d, k_cw, seed=seed)
        n_tr = ch_info["n_train"]
        Y_T_01 = np.eye(k_cw, dtype=np.float64)[ch_info["train_labels"]]
        Y_U_01 = np.eye(k_cw, dtype=np.float64)[ch_info["unseen_labels"]]
        Y_T_c = Y_T_01 - (1.0 / float(k_cw))
        Y_U_c = Y_U_01 - (1.0 / float(k_cw))

        rep_out: Dict[str, Any] = {}
        for r_name, X_act in reps_act.items():
            K_ntk = x01_x04_mod.analytic_relu3_ntk_np(X_act)
            K_TT = K_ntk[:n_tr, :n_tr]
            K_UT = K_ntk[n_tr:, :n_tr]
            K_UU = K_ntk[n_tr:, n_tr:]

            tol_records: Dict[str, Any] = {}
            for tol in tols:
                t_key = f"tol_{tol:.0e}"
                K_TT_pinv, _, eigs_TT, rank_TT = x01_x04_mod.sym_pinv_eigh(K_TT, relative_tol=tol)
                W_UT = K_UT @ K_TT_pinv
                S_U_raw = K_UU - W_UT @ K_UT.T
                S_U = 0.5 * (S_U_raw + S_U_raw.T)

                eigs_S_asc, vecs_S_asc = np.linalg.eigh(S_U)
                idx_desc = np.argsort(eigs_S_asc)[::-1]
                eigs_S = eigs_S_asc[idx_desc]
                vecs_S = vecs_S_asc[:, idx_desc]

                ref_scale = max(float(np.mean(np.diag(K_UU))), float(eigs_S[0]), 1e-30)
                act_S = eigs_S > (tol * ref_scale)
                rep_rank = int(np.sum(act_S))
                V_rep = vecs_S[:, act_S]
                S_U_pinv = (V_rep * (1.0 / eigs_S[act_S])[None, :]) @ V_rep.T if rep_rank > 0 else np.zeros_like(S_U)

                lam_max = float(eigs_S[0])
                lam_min = float(eigs_S[-1])
                lam_min_act = float(eigs_S[act_S][-1]) if rep_rank > 0 else 0.0
                kappa_SU = (lam_max / lam_min_act) if lam_min_act > 0.0 else None

                # Cross-check against saved x01_x04_repairability.json
                saved_obj = x04_orig[ch_key][r_name]["tolerance_sensitivity"][t_key]
                max_json_consistency_diff = max(
                    max_json_consistency_diff,
                    abs(lam_max - float(saved_obj["schur_S_U_max_eig"])),
                    abs(lam_min - float(saved_obj["schur_S_U_min_eig"])),
                )

                E_U_c = Y_U_c - W_UT @ Y_T_c
                E_U_01 = Y_U_01 - W_UT @ Y_T_01
                proj_res_c = float(np.linalg.norm(S_U @ (S_U_pinv @ E_U_c) - E_U_c, "fro")) / max(
                    float(np.linalg.norm(E_U_c, "fro")), 1e-30
                )
                proj_res_01 = float(np.linalg.norm(S_U @ (S_U_pinv @ E_U_01) - E_U_01, "fro")) / max(
                    float(np.linalg.norm(E_U_01, "fro")), 1e-30
                )
                train_interp_res_c = float(np.linalg.norm(K_TT @ (K_TT_pinv @ Y_T_c) - Y_T_c, "fro")) / max(
                    float(np.linalg.norm(Y_T_c, "fro")), 1e-30
                )

                tol_records[t_key] = {
                    "rank_K_TT": rank_TT,
                    "lambda_min_K_TT": float(eigs_TT[-1]),
                    "lambda_max_K_TT": float(eigs_TT[0]),
                    "repair_rank_S_U": rep_rank,
                    "lambda_min_S_U": lam_min,
                    "lambda_max_S_U": lam_max,
                    "kappa_2_S_U": kappa_SU if kappa_SU is not None else "INF",
                    "schur_projection_residual_rel_centered": proj_res_c,
                    "schur_projection_residual_rel_onehot": proj_res_01,
                    "train_interpolation_residual_rel_centered": train_interp_res_c,
                    "exact_repair_feasible": bool(proj_res_c < 1e-8),
                }

            rep_out[r_name] = {
                "primary_tol_1e-10": tol_records["tol_1e-10"],
                "tolerance_sensitivity": tol_records,
            }
        channels_out[ch_key] = rep_out

    require(max_json_consistency_diff < 1e-7, f"X04 consistency mismatch: {max_json_consistency_diff}")
    return {
        "max_consistency_diff_vs_saved_x04_json": max_json_consistency_diff,
        "channels": channels_out,
    }


def build_x01_addendum(res_dir: pathlib.Path) -> Dict[str, Any]:
    x_path = res_dir / "x01_x04_repairability.json"
    d_x = json.loads(x_path.read_text(encoding="utf-8"))
    orig_records = d_x["X01_unified_linear_toy_model"]["records"]

    c = 0.5
    I2 = np.eye(2, dtype=np.float64)
    P = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.float64)
    Y_T_01 = I2.copy()
    Y_U_01 = I2.copy()

    max_feature_gram_reconstruction_err = 0.0
    max_feature_param_repair_norm_rel_err = 0.0
    enriched_records: List[Dict[str, Any]] = []

    for rec in orig_records:
        L = float(rec["L"])
        eps = float(rec["eps"])
        wrong = bool(rec["wrong_transport"])
        W = P if wrong else I2

        K_TT = np.array([[1.0 / L, c], [c, L]], dtype=np.float64)
        K_UT = W @ K_TT
        K_UU = W @ K_TT @ W.T + (eps * eps) * I2
        K_full = np.block([[K_TT, K_UT.T], [K_UT, K_UU]])

        # Explicit feature-matrix realization Phi = [Phi_T; Phi_U] in R^{4 x d_feat}
        # C_T = symmetric square root of K_TT > 0 (2x2)
        ev_tt, vc_tt = np.linalg.eigh(K_TT)
        C_T = (vc_tt * np.sqrt(ev_tt)[None, :]) @ vc_tt.T
        C_T_inv = (vc_tt * (1.0 / np.sqrt(ev_tt))[None, :]) @ vc_tt.T

        if eps == 0.0:
            # Effective nonzero feature dimension is d_feat = 2 (padded 4-column form has 2 zero columns)
            Phi_T = C_T.copy()           # shape (2, 2)
            Phi_U = W @ C_T              # shape (2, 2)
        else:
            Phi_T = np.hstack([C_T, np.zeros((2, 2), dtype=np.float64)])  # shape (2, 4)
            Phi_U = np.hstack([W @ C_T, eps * I2])                        # shape (2, 4)

        Phi_full = np.vstack([Phi_T, Phi_U])
        gram_err = float(np.linalg.norm(Phi_full @ Phi_full.T - K_full, "fro"))
        max_feature_gram_reconstruction_err = max(max_feature_gram_reconstruction_err, gram_err)

        # Schur projection residual & explicit feasibility semantics (cutoff scaled relative to K_UU, matching X01/X04)
        W_UT = K_UT @ np.linalg.inv(K_TT)
        S_U = 0.5 * ((K_UU - W_UT @ K_UT.T) + (K_UU - W_UT @ K_UT.T).T)
        eigs_s_asc, vecs_s_asc = np.linalg.eigh(S_U)
        idx_s_desc = np.argsort(eigs_s_asc)[::-1]
        eigs_s = eigs_s_asc[idx_s_desc]
        vecs_s = vecs_s_asc[:, idx_s_desc]
        ref_scale = max(float(np.mean(np.diag(K_UU))), float(eigs_s[0]), 1e-30)
        act_s = eigs_s > (1e-12 * ref_scale)
        rep_rank = int(np.sum(act_s))
        S_U_pinv = (
            (vecs_s[:, act_s] * (1.0 / eigs_s[act_s])[None, :]) @ vecs_s[:, act_s].T
            if rep_rank > 0
            else np.zeros_like(S_U)
        )
        E_U = Y_U_01 - W_UT @ Y_T_01
        eu_norm = float(np.linalg.norm(E_U, "fro"))

        if eu_norm < 1e-14:
            proj_res_rel = 0.0
            exact_feasible = True
            proj_subspace_norm = 0.0
            exact_feasible_cost: Any = 0.0
        else:
            proj_res_rel = float(np.linalg.norm(S_U @ (S_U_pinv @ E_U) - E_U, "fro")) / eu_norm
            exact_feasible = bool(proj_res_rel < 1e-8)
            proj_subspace_norm = math.sqrt(max(0.0, float(np.trace(E_U.T @ S_U_pinv @ E_U))))
            exact_feasible_cost = round(proj_subspace_norm, 6) if exact_feasible else "INF_INFEASIBLE"

        if exact_feasible and eps > 0.0:
            # Explicit feature-space minimum-norm excess weight Delta_W = [0; eps^{-1}(Y_U - W Y_T)]
            delta_w_bottom = (Y_U_01 - W @ Y_T_01) / eps
            w_train_top = C_T_inv @ Y_T_01
            w_full = np.vstack([w_train_top, delta_w_bottom])
            fit_err = float(np.linalg.norm(Phi_full @ w_full - np.vstack([Y_T_01, Y_U_01]), "fro"))
            require(fit_err < 1e-12, f"Explicit feature repair fit failed: {fit_err}")
            excess_param_norm = float(np.linalg.norm(delta_w_bottom, "fro"))
            rel_norm_diff = abs(excess_param_norm - proj_subspace_norm) / max(excess_param_norm, 1.0)
            max_feature_param_repair_norm_rel_err = max(max_feature_param_repair_norm_rel_err, rel_norm_diff)

        enriched_records.append(
            {
                **rec,
                "explicit_feature_matrix_shape": list(Phi_full.shape),
                "explicit_feature_matrix_rank": int(np.linalg.matrix_rank(Phi_full, tol=1e-12)),
                "schur_projection_residual_rel": round(proj_res_rel, 10),
                "exact_repair_feasible": exact_feasible,
                "min_projected_subspace_repair_norm": round(proj_subspace_norm, 6),
                "exact_feasible_repair_cost": exact_feasible_cost,
            }
        )

    require(max_feature_gram_reconstruction_err < 1e-13, "X01 feature factorization Gram mismatch")
    require(
        max_feature_param_repair_norm_rel_err < 1e-7,
        f"X01 feature excess norm relative mismatch: {max_feature_param_repair_norm_rel_err}",
    )

    eps0_wrong_records = [r for r in enriched_records if r["eps"] == 0.0 and r["wrong_transport"]]
    require(
        all(
            (r["exact_repair_feasible"] is False)
            and (abs(r["irreparable_fraction"] - 1.0) < 1e-12)
            and (r["exact_feasible_repair_cost"] == "INF_INFEASIBLE")
            for r in eps0_wrong_records
        ),
        "X01 eps=0 wrong=True infeasibility audit failed",
    )

    return {
        "implementation_audit_of_exp_x01_x04_repairability": {
            "original_construction_mode": (
                "Direct 4x4 block Gram matrix construction: K_TT = [[1/L, c], [c, L]], "
                "K_UT = W @ K_TT, K_UU = W @ K_TT @ W.T + eps^2 * I_2 (verified PSD via eigvalsh >= -1e-12); "
                "no explicit feature matrix Phi was instantiated in exp_x01_x04_repairability.py."
            ),
            "addendum_explicit_feature_realization": (
                "Constructed explicit feature matrix Phi = [Phi_T; Phi_U] with C_T = K_TT^{1/2}: "
                "at eps = 0, shape (4, 2) of rank 2 (or padded (4, 4) with 2 zero columns); "
                "at eps > 0, shape (4, 4) of rank 4 via Phi_T = [C_T, 0_{2x2}], Phi_U = [W C_T, eps I_2]."
            ),
            "max_Phi_PhiT_minus_Kfull_fro_err": max_feature_gram_reconstruction_err,
            "max_feature_excess_weight_norm_vs_Schur_Crepair_rel_err": max_feature_param_repair_norm_rel_err,
            "eps_zero_convention_clarification": (
                "In x01_x04_repairability.json, `measured_repair_cost` computed sqrt(Tr(E_U^T S_U^+ E_U)), "
                "which evaluates to 0.0 when S_U = 0 (`S_U^+ = 0`, `repair_rank = 0`), while "
                "`irreparable_fraction = 1.0` and `theoretical_repair_cost_2_over_eps = 'INF_IRREPARABLE'`. "
                "This addendum explicitly separates `exact_repair_feasible = False` and "
                "`exact_feasible_repair_cost = 'INF_INFEASIBLE'` from `min_projected_subspace_repair_norm = 0.0`."
            ),
        },
        "eps0_wrong_transport_summary": eps0_wrong_records,
        "enriched_records": enriched_records,
    }


def run_addendum(res_dir: str | None = None, seed: int = 20261210) -> Dict[str, Any]:
    t0 = time.time()
    resolved_dir = pathlib.Path(res_dir if res_dir else default_res_dir())
    resolved_dir.mkdir(parents=True, exist_ok=True)

    i03_add = build_i03_r1_addendum(resolved_dir, seed=seed)
    x04_add = build_x04_addendum(resolved_dir, seed=seed)
    x01_add = build_x01_addendum(resolved_dir)

    payload = {
        "audit_id": "SPRINT03_WAVE1_TECHNICAL_INSPECTION_ADDENDUM",
        "elapsed_sec": round(time.time() - t0, 3),
        "I03_R1_addendum": i03_add,
        "X04_addendum": x04_add,
        "X01_addendum": x01_add,
    }
    dest = resolved_dir / "sprint03_wave1_audit_addendum.json"
    dest.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[WAVE1 ADDENDUM] Completed in {payload['elapsed_sec']}s -> saved {dest}")
    return payload


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Project JANUS Sprint 03 Wave 1 Technical Audit Addendum")
    parser.add_argument("--res-dir", type=str, default="")
    parser.add_argument("--seed", type=int, default=20261210)
    args, _ = parser.parse_known_args(argv)
    return args


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    run_addendum(res_dir=args.res_dir or None, seed=args.seed)
    return 0


if __name__ == "__main__":
    sys.exit(main())
