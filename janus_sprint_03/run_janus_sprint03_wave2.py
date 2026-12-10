#!/usr/bin/env python3
"""Project JANUS Sprint 03 Wave 2 - Unified Colab GPU Runner (`run_janus_sprint03_wave2.py`).

Sequentially executes the Sprint 03 Wave 2 Colab GPU experiments with fault isolation:
  1. `game03s_b` : `exp_game03s_stageB_population.py` -> `<out_dir>/game03s_stageB_population.json`
  2. `nac03r`    : `exp_nac03r_matched_lazy_rich.py`  -> `<out_dir>/nac03r_matched_lazy_rich.json`
                                                       & `<out_dir>/nac03r_per_seed_trajectories.json`
  3. `game03v`   : `exp_game03v_solver_bias.py`       -> `<out_dir>/game03v_solver_bias.json`
and writes `<out_dir>/janus_sprint03_wave2_summary.json` (also linking Part A CPU
`game03s_stageA_exponent.json` if present in `out_dir`).

Supports `--only all | game03s_b | nac03r | game03v` (comma-separated allowed).
Includes Colab T4 cuSOLVER CPU fallback patch on `torch.linalg.solve` at module load.
Strict compliance: zero `assert` statements; `parse_known_args()` support.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys
import time
import traceback
from typing import Any, Callable, Dict, List, Sequence, Tuple

import torch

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

THIS_DIR = pathlib.Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

import exp_game03s_stageB_population  # noqa: E402
import exp_game03v_solver_bias  # noqa: E402
import exp_nac03r_matched_lazy_rich  # noqa: E402

DEFAULT_OUT_DIR = "/content/drive/MyDrive/project_janus/sprint_03/results"


def run_wave2_suite(
    out_dir: str = DEFAULT_OUT_DIR,
    only: str = "all",
    seed: int = 20261210,
) -> Dict[str, Any]:
    t_suite = time.time()
    out_path = pathlib.Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    device_str = "cuda" if torch.cuda.is_available() else "cpu"
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"

    print(
        f"=== Project JANUS Sprint 03 Wave 2 Suite | device={device_str} ({gpu_name}) "
        f"| only={only} | out_dir={out_path} ==="
    )

    tokens = {tok.strip().lower() for tok in only.split(",") if tok.strip()}
    run_all = ("all" in tokens) or (not tokens)

    tasks: List[Tuple[str, str, Callable[[], Dict[str, Any]]]] = []
    if run_all or ("game03s_b" in tokens) or ("stageb" in tokens):
        tasks.append(
            (
                "GAME03S_STAGE_B_POPULATION",
                "game03s_stageB_population.json",
                lambda: exp_game03s_stageB_population.run_experiment(out_dir=str(out_path), seed=seed),
            )
        )
    if run_all or ("nac03r" in tokens):
        tasks.append(
            (
                "NAC03R_MATCHED_LAZY_RICH",
                "nac03r_matched_lazy_rich.json",
                lambda: exp_nac03r_matched_lazy_rich.run_experiment(out_dir=str(out_path), seed=seed),
            )
        )
    if run_all or ("game03v" in tokens):
        tasks.append(
            (
                "GAME03V_SOLVER_BIAS_CLOSURE",
                "game03v_solver_bias.json",
                lambda: exp_game03v_solver_bias.run_experiment(out_dir=str(out_path), seed=seed),
            )
        )

    task_reports: Dict[str, Any] = {}
    failures: List[str] = []

    for task_id, fname, fn in tasks:
        t0 = time.time()
        print(f"\n>>> Starting {task_id} ...")
        try:
            res = fn()
            elapsed = round(time.time() - t0, 3)
            if task_id == "GAME03S_STAGE_B_POPULATION":
                hl: Any = res.get("pooled_family_dynamics_summary", {})
            elif task_id == "NAC03R_MATCHED_LAZY_RICH":
                hl = res.get("highlights", {})
            else:
                hl = {
                    "recovery_summary_on_failed_cohort": res.get("recovery_summary_on_failed_cohort"),
                    "control_100_branch_multiplicity_audit": res.get("control_100_branch_multiplicity_audit"),
                    "manski_partial_identification_closure_by_dynamics": res.get(
                        "manski_partial_identification_closure_by_dynamics"
                    ),
                }
            task_reports[task_id] = {
                "status": "SUCCESS",
                "output_file": str(out_path / fname),
                "elapsed_sec": elapsed,
                "highlights": hl,
            }
        except Exception as exc:
            elapsed = round(time.time() - t0, 3)
            failures.append(task_id)
            tb = traceback.format_exc()
            print(f"[ERROR] {task_id} failed after {elapsed}s:\n{tb}")
            task_reports[task_id] = {
                "status": "FAILED",
                "output_file": str(out_path / fname),
                "elapsed_sec": elapsed,
                "error": str(exc),
                "traceback": tb,
            }

    stage_a_path = out_path / "game03s_stageA_exponent.json"
    stage_a_ref: Dict[str, Any] = {"present_in_out_dir": stage_a_path.is_file()}
    if stage_a_path.is_file():
        try:
            sa = json.loads(stage_a_path.read_text(encoding="utf-8"))
            stage_a_ref["verification_summary"] = sa.get("verification_summary")
            stage_a_ref["exponent_summary_by_q"] = sa.get("exponent_summary_by_q")
        except Exception as exc:
            stage_a_ref["read_warning"] = str(exc)

    summary = {
        "suite_id": "PROJECT_JANUS_SPRINT_03_WAVE_2",
        "device": device_str,
        "gpu_name": gpu_name,
        "t4_cusolver_cpu_fallback_installed": True,
        "only_filter": only,
        "seed": seed,
        "all_selected_gpu_tasks_succeeded": len(failures) == 0,
        "failed_tasks": failures,
        "total_elapsed_sec": round(time.time() - t_suite, 3),
        "part_a_stageA_cpu_reference": stage_a_ref,
        "gpu_tasks": task_reports,
    }

    dest = out_path / "janus_sprint03_wave2_summary.json"
    dest.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        f"\n=== Sprint 03 Wave 2 Suite finished in {summary['total_elapsed_sec']}s "
        f"(all_succeeded={summary['all_selected_gpu_tasks_succeeded']}) -> {dest} ==="
    )
    return summary


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Project JANUS Sprint 03 Wave 2 Unified Colab Runner")
    parser.add_argument("--out-dir", type=str, default=DEFAULT_OUT_DIR)
    parser.add_argument(
        "--only",
        type=str,
        default="all",
        help="all | game03s_b | nac03r | game03v (comma-separated allowed)",
    )
    parser.add_argument("--seed", type=int, default=20261210)
    args, _ = parser.parse_known_args(argv)
    return args


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    summary = run_wave2_suite(out_dir=args.out_dir, only=args.only, seed=args.seed)
    return 0 if summary["all_selected_gpu_tasks_succeeded"] else 1


if __name__ == "__main__":
    sys.exit(main())
