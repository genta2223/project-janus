#!/usr/bin/env python3
"""Project JANUS Sprint 03 Wave 1 - Unified Colab GPU Runner (`run_janus_sprint03.py`).

Sequentially executes the Sprint 03 Colab GPU suite with fault isolation:
  1. `exp_i03_r1_dynamic_ntk.py`   -> `<out_dir>/i03_r1_dynamic_ntk.json`
  2. `exp_game03a_normal_form.py`  -> `<out_dir>/game03a_normal_form.json`
and writes a consolidated highlight summary to `<out_dir>/janus_sprint03_summary.json`
(also linking `<out_dir>/x01_x04_repairability.json` if already present on Drive).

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
from typing import Any, Callable, Dict, List, Sequence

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

import exp_game03a_normal_form  # noqa: E402
import exp_i03_r1_dynamic_ntk  # noqa: E402

DEFAULT_OUT_DIR = "/content/drive/MyDrive/project_janus/sprint_03/results"


def run_suite(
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
        f"=== Project JANUS Sprint 03 Suite | device={device_str} ({gpu_name}) | out_dir={out_path} ==="
    )

    selected = {s.strip().lower() for s in only.split(",") if s.strip()}
    run_all = ("all" in selected) or (not selected)

    tasks: List[tuple[str, str, Callable[[], Dict[str, Any]]]] = []
    if run_all or ("i03_r1" in selected) or ("i03" in selected):
        tasks.append(
            (
                "I03_R1_DYNAMIC_NTK",
                "i03_r1_dynamic_ntk.json",
                lambda: exp_i03_r1_dynamic_ntk.run_experiment(out_dir=str(out_path), seed=seed),
            )
        )
    if run_all or ("game03a" in selected) or ("game" in selected):
        tasks.append(
            (
                "GAME03A_NORMAL_FORM",
                "game03a_normal_form.json",
                lambda: exp_game03a_normal_form.run_experiment(out_dir=str(out_path), seed=seed),
            )
        )

    task_reports: Dict[str, Any] = {}
    failures: List[str] = []

    for task_id, json_filename, fn in tasks:
        t0 = time.time()
        print(f"\n>>> Starting {task_id} ...")
        try:
            res = fn()
            elapsed = round(time.time() - t0, 3)
            if task_id == "I03_R1_DYNAMIC_NTK":
                hl = res.get("highlights", {})
            else:
                hl = {
                    "pooled_family_dynamics_summary": res.get("pooled_family_dynamics_summary", {}),
                    "top20_destabilized_fraction_by_dynamics": {
                        k: v.get("fraction_destabilized_at_lambda_1")
                        for k, v in res.get("top20_sensitivity_uniformization_counterfactual", {}).items()
                    },
                }
            task_reports[task_id] = {
                "status": "SUCCESS",
                "output_file": str(out_path / json_filename),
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
                "output_file": str(out_path / json_filename),
                "elapsed_sec": elapsed,
                "error": str(exc),
                "traceback": tb,
            }

    # Link pre-computed Part A CPU audit (`x01_x04_repairability.json`) if present
    part_a_file = out_path / "x01_x04_repairability.json"
    part_a_info: Dict[str, Any] = {"present_in_out_dir": part_a_file.is_file()}
    if part_a_file.is_file():
        try:
            pa = json.loads(part_a_file.read_text(encoding="utf-8"))
            part_a_info["einstein_hypothesis_c7_comparison"] = pa.get(
                "X04_existing_kernel_repairability_audit", {}
            ).get("einstein_hypothesis_c7_comparison")
            part_a_info["x01_all_theorems_verified"] = pa.get("X01_unified_linear_toy_model", {}).get(
                "all_theorems_verified"
            )
        except Exception as exc:
            part_a_info["read_warning"] = str(exc)

    summary = {
        "suite_id": "PROJECT_JANUS_SPRINT_03_WAVE_1",
        "device": device_str,
        "gpu_name": gpu_name,
        "t4_cusolver_cpu_fallback_installed": True,
        "seed": seed,
        "all_gpu_tasks_succeeded": len(failures) == 0,
        "failed_tasks": failures,
        "total_elapsed_sec": round(time.time() - t_suite, 3),
        "part_a_x01_x04_cpu_reference": part_a_info,
        "gpu_tasks": task_reports,
    }

    summary_dest = out_path / "janus_sprint03_summary.json"
    summary_dest.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        f"\n=== Sprint 03 Suite finished in {summary['total_elapsed_sec']}s "
        f"(all_succeeded={summary['all_gpu_tasks_succeeded']}) -> {summary_dest} ==="
    )
    return summary


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Project JANUS Sprint 03 Unified Colab GPU Runner")
    parser.add_argument("--out-dir", type=str, default=DEFAULT_OUT_DIR)
    parser.add_argument("--only", type=str, default="all", help="Comma-separated: all, i03_r1, game03a")
    parser.add_argument("--seed", type=int, default=20261210)
    args, _ = parser.parse_known_args(argv)
    return args


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    summary = run_suite(out_dir=args.out_dir, only=args.only, seed=args.seed)
    return 0 if summary["all_gpu_tasks_succeeded"] else 1


if __name__ == "__main__":
    sys.exit(main())
