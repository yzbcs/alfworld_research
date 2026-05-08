#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from moa_evo_t2s import Trajectory
from run_alfworld_moa import OfficialALFWorldMoARunner, _write_json_atomic


def _resolve_data_root(alfworld_data_root: str, alfworld_root: str) -> Path:
    if alfworld_data_root:
        return Path(alfworld_data_root).expanduser().resolve()
    legacy = Path(alfworld_root).expanduser()
    if legacy.name == "json_2.1.1":
        return legacy.parent.resolve()
    return legacy.resolve()


def _load_round(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    rounds = payload.get("rounds") or []
    if not rounds:
        raise ValueError(f"{path} has no rounds")
    return rounds[-1]


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Finalize a segmented ALFWorld Round0 by extracting skills once from selected segment trajectories."
    )
    parser.add_argument("--selected-jsons", required=True, help="Comma-separated selected segment result JSON files.")
    parser.add_argument("--output-json", required=True)
    parser.add_argument("--seed-output-json", default="")
    parser.add_argument("--alfworld-data-root", default="")
    parser.add_argument("--alfworld-root", default=os.path.expanduser("~/.cache/alfworld/json_2.1.1"))
    parser.add_argument("--max-steps", type=int, default=50)
    parser.add_argument("--stagnation-limit", type=int, default=6)
    parser.add_argument("--history-window", type=int, default=6)
    parser.add_argument("--task-model", default="glm-4-flash")
    parser.add_argument("--skill-model", default="")
    parser.add_argument("--api-key", default=os.environ.get("BIGMODEL_CODING_PAAS_API_KEY", ""))
    args = parser.parse_args()

    selected_paths = [Path(item).expanduser().resolve() for item in args.selected_jsons.split(",") if item.strip()]
    if not selected_paths:
        raise SystemExit("No selected segment files provided.")

    runner = OfficialALFWorldMoARunner(
        alfworld_data_root=_resolve_data_root(args.alfworld_data_root, args.alfworld_root),
        api_key=args.api_key or None,
        task_model=args.task_model,
        skill_model=args.skill_model or args.task_model,
        max_steps=args.max_steps,
        stagnation_limit=args.stagnation_limit,
        history_window=args.history_window,
        enable_writeback=True,
    )
    task_by_id = {task["id"]: task for task in runner.enumerate_official_tasks()}

    tasks: list[dict[str, Any]] = []
    trajectories: list[Trajectory] = []
    seen: set[str] = set()
    for path in selected_paths:
        round_data = _load_round(path)
        for item in round_data.get("task_results", []) or []:
            task_id = str(item.get("task_id", "")).strip()
            if not task_id or task_id in seen:
                continue
            task = task_by_id.get(task_id)
            if task is None:
                raise ValueError(f"Unknown ALFWorld task id in {path}: {task_id}")
            traj = Trajectory(
                task_id=task_id,
                domain="alfworld",
                task_input=task.get("task_desc", "") or task.get("instruction", ""),
                trajectory=item.get("trajectory", []) or [],
                success=bool(item.get("success", False)),
                error=item.get("error"),
                final_answer=item.get("final_answer"),
                step_types=list(task.get("operation_family", []) or ["GENERAL"]),
                task_family=str(task.get("task_family", "") or task.get("task_type", "")),
                operation_family=list(task.get("operation_family", []) or []),
                state_signature=dict(task.get("state_signature", {}) or {}),
                used_memory_ids=item.get("used_memory_ids", []) or [],
                used_memory_by_role=item.get("used_memory_by_role", {}) or {},
            )
            setattr(traj, "verifier_meta", item.get("verifier_meta"))
            tasks.append(task)
            trajectories.append(traj)
            seen.add(task_id)

    patches = runner.framework._generate_patches_moa(trajectories)
    if patches:
        runner.framework._consolidate_patches(patches)
    runner.framework.skill_library.decay_all()

    round_result = runner._build_round_result(0, tasks, trajectories, patch_count=len(patches))
    output = {
        "benchmark": "ALFWorld",
        "tasks": [task["id"] for task in tasks],
        "rounds": [round_result],
        "run_config": {
            "segmented_round0": True,
            "selected_jsons": [str(path) for path in selected_paths],
            "round0_extraction": "single full-end extraction after selected segment trajectories",
            "task_model": args.task_model,
            "skill_model": args.skill_model or args.task_model,
            "max_steps": args.max_steps,
            "stagnation_limit": args.stagnation_limit,
            "history_window": args.history_window,
        },
    }
    _write_json_atomic(Path(args.output_json), output)

    seed_output = Path(args.seed_output_json) if args.seed_output_json else Path(args.output_json).with_suffix(".seed.json")
    _write_json_atomic(seed_output, round_result.get("typed_memory_detail", {}))
    print(f"Saved segmented Round0 to {args.output_json}")
    print(f"Saved Round0 seed to {seed_output}")
    print(f"Round0: {round_result['success']} / {round_result['tasks']} = {round_result['success_rate']:.4f}")
    print(f"Patches: {len(patches)}")


if __name__ == "__main__":
    main()
