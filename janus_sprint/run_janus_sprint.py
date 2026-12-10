#!/usr/bin/env python3
"""Project JANUS Sprint 01 - Unified Colab GPU Runner (`run_janus_sprint.py`).

Sequentially executes all 4 frontier GPU experiments:
  1. B6 (`exp_b6_rigid01.py`) : Computational Rigidity Topology (`b6_rigid01.json`)
  2. A3 (`exp_a3_rank01.py`)  : Haemers Minrank Inversion Attack on C_7^2 (`a3_rank01.json`)
  3. B1 (`exp_b1_nac01.py`)   : Neural Accessible Information Capacity (`b1_nac01.json`)
  4. B3 (`exp_b3_game01.py`)  : Spectral Geometry of 3-Player Quitting Games (`b3_game01.json`)

Features:
  - Streams live progress, per-experiment elapsed time, and key highlight metrics.
  - Fault-isolated: if any single experiment raises an exception, records full traceback and
    continues running the remaining experiments.
  - Writes unified master summary to `<out_dir>/janus_sprint_summary.json` (default:
    `/content/drive/MyDrive/project_janus/sprint_01/results`).
  - Uses `parse_known_args()` so it runs seamlessly inside Colab / Jupyter cells or CLI.

Strict compliance: zero `assert` statements.
"""

from __future__ import annotations

import argparse
import datetime
import importlib
import json
import pathlib
import platform
import sys
import time
import traceback
from typing import Any, Callable, Dict, List, Sequence, Tuple

import torch

THIS_DIR = pathlib.Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

DEFAULT_OUT_DIR = "/content/drive/MyDrive/project_janus/sprint_01/results"


def get_gpu_environment_info() -> Dict[str, Any]:
    cuda_ok = torch.cuda.is_available()
    info: Dict[str, Any] = {
        "python_version": sys.version.split()[0],
        "platform": platform.platform(),
        "pytorch_version": torch.__version__,
        "cuda_available": cuda_ok,
        "device_name": torch.cuda.get_device_name(0) if cuda_ok else "CPU",
        "device_count": torch.cuda.device_count() if cuda_ok else 0,
    }
    if cuda_ok:
        props = torch.cuda.get_device_properties(0)
        info["vram_gb"] = round(props.total_memory / (1024 ** 3), 2)
    return info


def run_all(
    out_dir: str = DEFAULT_OUT_DIR,
    seed: int = 20261210,
    selected: Sequence[str] | None = None,
) -> Dict[str, Any]:
    t_sprint_start = time.time()
    out_path = pathlib.Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    env_info = get_gpu_environment_info()
    print("=" * 78)
    print("  PROJECT JANUS — SPRINT 01 (4-FRONTIER GPU SUITE)")
    print(f"  Device     : {env_info['device_name']} (CUDA={env_info['cuda_available']})")
    print(f"  Output Dir : {out_path}")
    print(f"  Master Seed: {seed}")
    print("=" * 78, flush=True)

    suite_specs: List[Tuple[str, str, str]] = [
        ("B6_RIGID_01", "exp_b6_rigid01", "b6_rigid01.json"),
        ("A3_RANK_01", "exp_a3_rank01", "a3_rank01.json"),
        ("B1_NAC_01", "exp_b1_nac01", "b1_nac01.json"),
        ("B3_GAME_01", "exp_b3_game01", "b3_game01.json"),
    ]

    selected_set = {s.strip().upper() for s in selected} if selected else None

    experiment_entries: List[Dict[str, Any]] = []
    num_succeeded = 0
    num_failed = 0

    for idx, (exp_id, mod_name, out_filename) in enumerate(suite_specs, start=1):
        if selected_set and exp_id.upper() not in selected_set and mod_name.upper() not in selected_set:
            continue

        print(f"\n[{idx}/4] >>> Launching {exp_id} ({mod_name}.py) ...", flush=True)
        t0 = time.time()
        try:
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            mod = importlib.import_module(mod_name)
            run_fn: Callable[..., Dict[str, Any]] = getattr(mod, "run_experiment")
            res = run_fn(out_dir=str(out_path), seed=seed)
            elapsed = round(time.time() - t0, 3)
            highlights = res.get("highlights", {})
            num_succeeded += 1
            entry = {
                "experiment_id": exp_id,
                "module": mod_name,
                "status": "SUCCESS",
                "elapsed_sec": elapsed,
                "output_file": str(out_path / out_filename),
                "highlights": highlights,
            }
            experiment_entries.append(entry)
            print(f"[{idx}/4] <<< {exp_id} SUCCEEDED in {elapsed}s")
            print(f"      Highlights: {json.dumps(highlights, ensure_ascii=False)}", flush=True)
        except Exception as exc:
            elapsed = round(time.time() - t0, 3)
            num_failed += 1
            tb_str = traceback.format_exc()
            entry = {
                "experiment_id": exp_id,
                "module": mod_name,
                "status": "FAILED",
                "elapsed_sec": elapsed,
                "output_file": str(out_path / out_filename),
                "error_type": type(exc).__name__,
                "error_message": str(exc),
                "traceback": tb_str,
            }
            experiment_entries.append(entry)
            print(f"[{idx}/4] !!! {exp_id} FAILED after {elapsed}s: {exc}", flush=True)
            print(tb_str, flush=True)

        # Write incremental sprint summary after each experiment so Drive always has live status
        partial_summary = {
            "sprint_id": "PROJECT_JANUS_SPRINT_01",
            "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "status": "IN_PROGRESS",
            "environment": env_info,
            "out_dir": str(out_path),
            "seed": seed,
            "succeeded_count": num_succeeded,
            "failed_count": num_failed,
            "total_elapsed_sec": round(time.time() - t_sprint_start, 3),
            "experiments": experiment_entries,
        }
        (out_path / "janus_sprint_summary.json").write_text(
            json.dumps(partial_summary, indent=2, ensure_ascii=False), encoding="utf-8"
        )

    final_status = (
        "ALL_SUCCEEDED"
        if (num_failed == 0 and num_succeeded > 0)
        else ("PARTIAL_SUCCESS" if num_succeeded > 0 else "ALL_FAILED")
    )
    total_elapsed = round(time.time() - t_sprint_start, 3)

    summary: Dict[str, Any] = {
        "sprint_id": "PROJECT_JANUS_SPRINT_01",
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "status": final_status,
        "environment": env_info,
        "out_dir": str(out_path),
        "seed": seed,
        "succeeded_count": num_succeeded,
        "failed_count": num_failed,
        "total_elapsed_sec": total_elapsed,
        "experiments": experiment_entries,
    }

    summary_file = out_path / "janus_sprint_summary.json"
    summary_file.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n" + "=" * 78)
    print(f"  PROJECT JANUS SPRINT 01 FINISHED: {final_status} ({num_succeeded} OK / {num_failed} FAILED)")
    print(f"  Total Elapsed : {total_elapsed}s")
    print(f"  Master Summary: {summary_file}")
    print("=" * 78, flush=True)
    return summary


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Project JANUS Sprint 01 Unified Runner")
    parser.add_argument(
        "--out-dir",
        type=str,
        default=DEFAULT_OUT_DIR,
        help="Output directory for result JSONs (default: Colab Drive sprint_01/results)",
    )
    parser.add_argument("--seed", type=int, default=20261210, help="Master random seed")
    parser.add_argument(
        "--only",
        type=str,
        default="",
        help="Optional comma-separated subset (e.g., B6_RIGID_01,A3_RANK_01)",
    )
    args, _ = parser.parse_known_args(argv)
    return args


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    selected = [s for s in args.only.split(",") if s.strip()] if args.only else None
    summary = run_all(out_dir=args.out_dir, seed=args.seed, selected=selected)
    return 0 if summary["failed_count"] == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
