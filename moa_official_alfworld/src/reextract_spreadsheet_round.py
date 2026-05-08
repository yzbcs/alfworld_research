#!/usr/bin/env python3
"""
Finalize a SpreadsheetBench round from an existing checkpoint without rerunning tasks.

Typical use:
- Round 0 task execution already finished
- checkpoint.json contains current_round.trajectories
- round-end unified extraction/consolidation got stuck

This script rebuilds the runner, reloads any seed memory from the checkpoint,
reconstructs trajectories, runs the configured round-end extraction/consolidation,
and writes both the final result json and a cleaned checkpoint.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from run_spreadsheetbench_moa import (
    SpreadsheetMoARunner,
    _deserialize_trajectory,
    _write_json_atomic,
)


def _load_payload(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _normalize_memory_roles(run_config: dict) -> set[str]:
    roles = {
        str(role).strip().lower()
        for role in (run_config.get("memory_roles") or ["planner", "executor", "repair"])
        if str(role).strip()
    }
    return roles or {"planner", "executor", "repair"}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint-json", required=True)
    parser.add_argument("--output-json", default="")
    parser.add_argument("--api-key", default=os.environ.get("BIGMODEL_CODING_PAAS_API_KEY") or os.environ.get("ZHIPUAI_API_KEY"))
    parser.add_argument("--skip-decay", action="store_true")
    args = parser.parse_args()

    checkpoint_path = Path(args.checkpoint_json).resolve()
    if not checkpoint_path.exists():
        raise SystemExit(f"checkpoint not found: {checkpoint_path}")

    payload = _load_payload(checkpoint_path)
    results = payload.get("results") or {}
    run_config = results.get("run_config") or {}
    current_round = payload.get("current_round")
    if not current_round:
        raise SystemExit("checkpoint has no current_round; nothing to re-extract")

    round_num = int(current_round.get("round", 0))
    trajectories = [_deserialize_trajectory(item) for item in current_round.get("trajectories", [])]
    if not trajectories:
        raise SystemExit("checkpoint current_round has no trajectories")

    output_path = (
        Path(args.output_json).resolve()
        if args.output_json
        else checkpoint_path.with_suffix("").with_suffix("")
    )

    runner = SpreadsheetMoARunner(
        api_key=args.api_key,
        task_model=str(run_config.get("task_model", "glm-4-flash")),
        skill_model=str(run_config.get("skill_model", run_config.get("task_model", "glm-4-flash"))),
        memory_roles=_normalize_memory_roles(run_config),
        enable_planner_episode_memory=bool(run_config.get("planner_episode_memory", True)),
        enable_repair_episode_memory=bool(run_config.get("repair_episode_memory", True)),
        enable_writeback=bool(run_config.get("writeback", True)),
    )

    typed_memory_detail = current_round.get("typed_memory_detail")
    if typed_memory_detail:
        runner.load_seed_skills(typed_memory_detail)
    elif results.get("rounds"):
        latest_typed_memory = results["rounds"][-1].get("typed_memory_detail")
        if latest_typed_memory:
            runner.load_seed_skills(latest_typed_memory)

    patch_count = 0
    if runner.enable_writeback:
        if round_num == 0:
            print(f"[Reextract] round={round_num} generating unified patches from {len(trajectories)} trajectories")
            patches = runner.framework._generate_patches_moa(trajectories)
            patch_count = len(patches)
            print(f"[Reextract] generated patches={patch_count}")
            if patches:
                print("[Reextract] consolidating patches")
                runner.framework._consolidate_patches(patches)
        else:
            raise SystemExit("this recovery script currently supports round 0 unified extraction only")
        if not args.skip_decay:
            print("[Reextract] applying decay")
            runner.framework.skill_library.decay_all()

    tasks = [{"id": task_id} for task_id in results.get("tasks", [])]
    if not tasks:
        tasks = [{"id": traj.task_id} for traj in trajectories]

    round_result = runner._build_round_result(round_num, tasks, trajectories, patch_count)
    while len(results.setdefault("rounds", [])) <= round_num:
        results["rounds"].append({})
    results["rounds"][round_num] = round_result

    _write_json_atomic(output_path, results)
    _write_json_atomic(checkpoint_path, {"results": results, "current_round": None})

    seed_path = output_path.with_suffix(output_path.suffix + ".seed.json")
    _write_json_atomic(seed_path, {"skills": round_result.get("typed_memory_detail", [])})

    print(f"[Reextract] saved result to {output_path}")
    print(f"[Reextract] saved seed to {seed_path}")
    print(
        "[Reextract] round="
        f"{round_num} success={round_result.get('success')}/{round_result.get('tasks')} "
        f"rate={round_result.get('success_rate'):.4f} patches={patch_count}"
    )


if __name__ == "__main__":
    main()
