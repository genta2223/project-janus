#!/usr/bin/env python3
"""Project JANUS Sprint 02 - Unified Colab GPU Runner (`run_janus_sprint02.py`).

Sequentially executes the 3 Sprint 02 suites across Track G (`GAME-02`) and Track I (`NAC-02`):
  1. `exp_game02_core.py`  -> `game02_core.json`  (Priority S & A: G02-T, G02-E, G02-C, G02-D)
  2. `exp_game02_scale.py` -> `game02_scale.json` (Priority B: G02-A/B n=2,3,4 x gamma=0.5..0.999)
  3. `exp_nac02_suite.py`  -> `nac02_suite.json`  (Priority S, A & B: I02-T, I02-A, I02-B, I02-C, I02-D)

Features:
  - Fault-isolated execution: an exception in one suite logs the full traceback and proceeds to
    the remaining suites.
  - Live incremental checkpointing of `<out_dir>/janus_sprint02_summary.json` after each suite.
  - Full `parse_known_args()` support for Google Colab / Jupyter / CLI invocation.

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

DEFAULT_OUT_DIR = "/content/drive/MyDrive/project_janus/sprint_02/results"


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
    print("=" * 80)
    print("  PROJECT JANUS — SPRINT 02 (TRACK G: GAME-02 & TRACK I: NAC-02)")
    print(f"  Device     : {env_info['device_name']} (CUDA={env_info['cuda_available']})")
    print(f"  Output Dir : {out_path}")
    print(f"  Master Seed: {seed}")
    print("=" * 80, flush=True)

    suite_specs: List[Tuple[str, str, str]] = [
        ("GAME_02_CORE", "exp_game02_core", "game02_core.json"),
        ("GAME_02_SCALE", "exp_game02_scale", "game02_scale.json"),
        ("NAC_02_SUITE", "exp_nac02_suite", "nac02_suite.json"),
    ]

    selected_set = {s.strip().upper() for s in selected} if selected else None
    suite_entries: List[Dict[str, Any]] = []
    num_succeeded = 0
    num_failed = 0

    for idx, (suite_id, mod_name, out_filename) in enumerate(suite_specs, start=1):
        if selected_set and suite_id.upper() not in selected_set and mod_name.upper() not in selected_set:
            continue

        print(f"\n[{idx}/3] >>> Launching {suite_id} ({mod_name}.py) ...", flush=True)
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
                "suite_id": suite_id,
                "module": mod_name,
                "status": "SUCCESS",
                "elapsed_sec": elapsed,
                "output_file": str(out_path / out_filename),
                "highlights": highlights,
            }
            suite_entries.append(entry)
            print(f"[{idx}/3] <<< {suite_id} SUCCEEDED in {elapsed}s")
            print(f"      Highlights: {json.dumps(highlights, ensure_ascii=False)}", flush=True)
        except Exception as exc:
            elapsed = round(time.time() - t0, 3)
            num_failed += 1
            tb_str = traceback.format_exc()
            entry = {
                "suite_id": suite_id,
                "module": mod_name,
                "status": "FAILED",
                "elapsed_sec": elapsed,
                "output_file": str(out_path / out_filename),
                "error_type": type(exc).__name__,
                "error_message": str(exc),
                "traceback": tb_str,
            }
            suite_entries.append(entry)
            print(f"[{idx}/3] !!! {suite_id} FAILED after {elapsed}s: {exc}", flush=True)
            print(tb_str, flush=True)

        partial_summary = {
            "sprint_id": "PROJECT_JANUS_SPRINT_02",
            "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "status": "IN_PROGRESS",
            "environment": env_info,
            "out_dir": str(out_path),
            "seed": seed,
            "succeeded_count": num_succeeded,
            "failed_count": num_failed,
            "total_elapsed_sec": round(time.time() - t_sprint_start, 3),
            "suites": suite_entries,
        }
        (out_path / "janus_sprint02_summary.json").write_text(
            json.dumps(partial_summary, indent=2, ensure_ascii=False), encoding="utf-8"
        )

    final_status = (
        "ALL_SUCCEEDED"
        if (num_failed == 0 and num_succeeded > 0)
        else ("PARTIAL_SUCCESS" if num_succeeded > 0 else "ALL_FAILED")
    )
    total_elapsed = round(time.time() - t_sprint_start, 3)

    summary: Dict[str, Any] = {
        "sprint_id": "PROJECT_JANUS_SPRINT_02",
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "status": final_status,
        "environment": env_info,
        "out_dir": str(out_path),
        "seed": seed,
        "succeeded_count": num_succeeded,
        "failed_count": num_failed,
        "total_elapsed_sec": total_elapsed,
        "suites": suite_entries,
    }

    summary_file = out_path / "janus_sprint02_summary.json"
    summary_file.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n" + "=" * 80)
    print(f"  PROJECT JANUS SPRINT 02 FINISHED: {final_status} ({num_succeeded} OK / {num_failed} FAILED)")
    print(f"  Total Elapsed : {total_elapsed}s")
    print(f"  Master Summary: {summary_file}")
    print("=" * 80, flush=True)
    return summary


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Project JANUS Sprint 02 Unified Runner")
    parser.add_argument(
        "--out-dir",
        type=str,
        default=DEFAULT_OUT_DIR,
        help="Output directory for Sprint 02 JSONs (default: Colab Drive sprint_02/results)",
    )
    parser.add_argument("--seed", type=int, default=20261210, help="Master random seed")
    parser.add_argument(
        "--only",
        type=str,
        default="",
        help="Optional comma-separated subset (e.g., GAME_02_CORE,NAC_02_SUITE)",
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
