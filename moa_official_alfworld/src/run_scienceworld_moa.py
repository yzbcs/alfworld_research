#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import re
import sys
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

try:
    from scienceworld import ScienceWorldEnv
except Exception:  # noqa: BLE001
    ScienceWorldEnv = None

from eval_evolution import TimeoutRetryLLMClient
from memory.objects import (
    EpisodeCase,
    FailureGuard,
    FailureGuardCandidate,
    PlanTemplate,
    ProceduralSkill,
    ProceduralSkillCandidate,
    RepairOperator,
    RepairOperatorCandidate,
)
from moa_evo_t2s import MemoryCandidateRecord, MoAEvoT2S, Trajectory
from prompts.executor_context import render_executor_memory
from prompts.planner_context import render_planner_memory
from prompts.repair_context import render_repair_memory
from scienceworld_loader import build_tasks, parse_task_names


PLAN_SYSTEM = """You are planning a ScienceWorld task.
Given the task description, current observation, and valid actions, produce a short actionable plan.
Return ONLY JSON:
{
  "subgoals": ["..."],
  "focus_objects": ["..."],
  "avoid": ["..."]
}
"""

ACTION_SYSTEM = """You are selecting the next ScienceWorld command.
You must choose exactly one action from the valid action list.
Return ONLY JSON:
{"command": "<one valid action>", "reason": "<short reason>"}
"""

REPLAN_SYSTEM = """You are revising a ScienceWorld plan after no progress.
Use the failure notes and repair memory to propose a short better plan.
Return ONLY JSON:
{
  "subgoals": ["..."],
  "focus_objects": ["..."],
  "avoid": ["..."]
}
"""


def _write_json_atomic(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    tmp_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp_path.replace(path)


def _serialize_trajectory(traj: Trajectory) -> dict:
    data = asdict(traj)
    data["verifier_meta"] = getattr(traj, "verifier_meta", None)
    data["used_memory_ids"] = getattr(traj, "used_memory_ids", [])
    data["used_memory_by_role"] = getattr(traj, "used_memory_by_role", {})
    return data


def _deserialize_trajectory(data: dict) -> Trajectory:
    traj = Trajectory(
        task_id=data["task_id"],
        domain=data.get("domain", "scienceworld"),
        task_input=data.get("task_input", ""),
        trajectory=data.get("trajectory", []),
        success=bool(data.get("success", False)),
        error=data.get("error"),
        final_answer=data.get("final_answer"),
        step_types=data.get("step_types", []) or [],
        task_family=data.get("task_family", "") or "",
        operation_family=data.get("operation_family", []) or [],
        state_signature=data.get("state_signature", {}) or {},
        used_memory_ids=data.get("used_memory_ids", []) or [],
        used_memory_by_role=data.get("used_memory_by_role", {}) or {},
    )
    setattr(traj, "verifier_meta", data.get("verifier_meta"))
    return traj


def _serialize_patch(patch: MemoryCandidateRecord) -> dict:
    return asdict(patch)


def _deserialize_patch(data: dict) -> MemoryCandidateRecord:
    return MemoryCandidateRecord(**data)


def _collect_memory_ids_from_context(context: dict) -> List[str]:
    seen: List[str] = []

    def add(item: object) -> None:
        memory_id = str(getattr(item, "memory_id", "") or "").strip()
        if memory_id and memory_id not in seen:
            seen.append(memory_id)

    for key in [
        "active_plan_templates",
        "active_procedural_skills",
        "active_failure_guards",
        "episodic_exemplars",
        "supporting_procedures",
        "repair_guards",
        "supporting_operators",
    ]:
        value = context.get(key, [])
        if isinstance(value, list):
            for item in value:
                add(item)
        elif value is not None:
            add(value)
    for key in ["primary_procedure", "primary_operator", "repair_exemplar"]:
        add(context.get(key))
    return seen


def _load_typed_memory_payload(framework: MoAEvoT2S, payload: dict | list[dict]) -> None:
    if isinstance(payload, list):
        payload = {"legacy_skills": payload}

    type_map = {
        "plan_templates": PlanTemplate,
        "episode_cases": EpisodeCase,
        "failure_guards": FailureGuard,
        "procedural_skills": ProceduralSkill,
        "repair_operators": RepairOperator,
        "failure_guard_candidates": FailureGuardCandidate,
        "procedural_skill_candidates": ProceduralSkillCandidate,
        "repair_operator_candidates": RepairOperatorCandidate,
    }

    typed_loaded = False
    for key, cls in type_map.items():
        for item in payload.get(key, []) or []:
            framework.skill_library.store.save_object(cls(**item))
            typed_loaded = True

    if typed_loaded:
        return

    for item in payload.get("legacy_skills", payload.get("skills", [])) or []:
        framework.skill_library.ingest_legacy_skill(type("LegacySeed", (), item)())

    for item in payload.get("legacy_diagnoses", payload.get("diagnosis_detail", [])) or []:
        if isinstance(item, dict):
            framework.skill_library.ingest_legacy_diagnosis(type("LegacyDiagnosis", (), item)())


def _normalize_text(text: str) -> str:
    value = (text or "").strip().lower()
    value = re.sub(r"[^a-z0-9]+", " ", value)
    return re.sub(r"\s+", " ", value).strip()


def _parse_json_block(text: str) -> dict:
    raw = (text or "").strip()
    match = re.search(r"```(?:json)?\s*([\s\S]*?)```", raw, re.IGNORECASE)
    if match:
        raw = match.group(1).strip()
    start = raw.find("{")
    end = raw.rfind("}")
    if start != -1 and end != -1 and end > start:
        raw = raw[start : end + 1]
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        return {}


def _parse_plan(text: str) -> dict:
    data = _parse_json_block(text)
    return {
        "subgoals": [str(item).strip() for item in data.get("subgoals", []) or [] if str(item).strip()][:6],
        "focus_objects": [str(item).strip() for item in data.get("focus_objects", []) or [] if str(item).strip()][:8],
        "avoid": [str(item).strip() for item in data.get("avoid", []) or [] if str(item).strip()][:6],
    }


def _parse_command_response(text: str, valid_actions: List[str]) -> str:
    if not valid_actions:
        return ""
    normalized = {_normalize_text(cmd): cmd for cmd in valid_actions}
    data = _parse_json_block(text)
    candidate = str(data.get("command", "") or "").strip()
    if candidate:
        exact = normalized.get(_normalize_text(candidate))
        if exact:
            return exact
    raw = (text or "").strip()
    for cmd in valid_actions:
        if cmd in raw:
            return cmd
    raw_norm = set(_normalize_text(raw).split())
    scored = []
    for cmd in valid_actions:
        cmd_norm = set(_normalize_text(cmd).split())
        if not cmd_norm:
            continue
        overlap = len(raw_norm & cmd_norm)
        scored.append((overlap / len(cmd_norm), cmd))
    if scored:
        best_score, best_cmd = max(scored, key=lambda item: item[0])
        if best_score > 0:
            return best_cmd
    return valid_actions[0]


def _history_excerpt(history: List[dict], limit: int = 6) -> str:
    lines: List[str] = []
    for item in history[-limit:]:
        lines.append(f"Step {item['step']}: action={item['action']} reward={item.get('reward', 0)} score={item.get('score', 0)}")
        lines.append(f"Observation: {item.get('observation', '')[:220]}")
    return "\n".join(lines).strip()


class ScienceWorldMoARunner:
    def __init__(
        self,
        api_key: str | None = None,
        task_model: str = "glm-4-flash",
        skill_model: str | None = None,
        max_steps: int = 25,
        stagnation_limit: int = 6,
        history_window: int = 6,
        simplification: str = "easy",
    ) -> None:
        if ScienceWorldEnv is None:
            raise RuntimeError("scienceworld is not available in this environment")
        self.task_client = TimeoutRetryLLMClient(api_key=api_key, model=task_model, timeout_seconds=120, max_retries=3)
        self.skill_client = TimeoutRetryLLMClient(api_key=api_key, model=skill_model or task_model, timeout_seconds=120, max_retries=3)
        self.framework = MoAEvoT2S(self.task_client, skill_client=self.skill_client)
        self.max_steps = max(1, int(max_steps))
        self.stagnation_limit = max(2, int(stagnation_limit))
        self.history_window = max(1, int(history_window))
        self.simplification = simplification or "easy"

    def load_seed_skills(self, payload: list[dict] | dict) -> None:
        _load_typed_memory_payload(self.framework, payload)

    def _build_env(self):
        return ScienceWorldEnv(envStepLimit=self.max_steps)

    def enumerate_tasks(self, task_names: List[str], split: str, variations_per_task: int, limit: int | None) -> List[dict]:
        env = self._build_env()
        try:
            return build_tasks(env, task_names=task_names, split=split, variations_per_task=variations_per_task, limit=limit)
        finally:
            env.close()

    def _build_query_context(self, task: dict, task_desc: str) -> dict:
        return self.framework.skill_library.build_query_context(
            task_id=task["id"],
            task_domain="scienceworld",
            task_keywords=self.framework._extract_task_keywords(task_desc),
            task_step_types=list(task.get("operation_family", []) or ["GENERAL"]),
            task_family=str(task.get("task_family", "") or task.get("task_name", "")),
            operation_family=list(task.get("operation_family", []) or ["GENERAL"]),
            state_signature=dict(task.get("state_signature", {}) or {}),
            stage="planner",
        )

    def _planner_prompt(self, task_desc: str, observation: str, valid_actions: List[str], planner_memory: str) -> str:
        lines = [
            planner_memory.strip(),
            "# Task",
            f"Task description: {task_desc}",
            f"Current observation:\n{observation}",
            "Valid actions:",
            *[f"- {item}" for item in valid_actions[:80]],
        ]
        return "\n\n".join(item for item in lines if item)

    def _executor_prompt(self, task_desc: str, observation: str, valid_actions: List[str], plan: dict, executor_memory: str, history: List[dict]) -> str:
        lines = [
            executor_memory.strip(),
            "# Task",
            f"Task description: {task_desc}",
        ]
        if plan.get("subgoals"):
            lines.append("Plan subgoals:\n- " + "\n- ".join(plan["subgoals"]))
        if plan.get("focus_objects"):
            lines.append("Focus objects:\n- " + "\n- ".join(plan["focus_objects"]))
        if plan.get("avoid"):
            lines.append("Avoid:\n- " + "\n- ".join(plan["avoid"]))
        lines.append(f"Current observation:\n{observation}")
        if history:
            lines.append(f"Recent history:\n{_history_excerpt(history, limit=self.history_window)}")
        lines.append("Valid actions:")
        lines.extend(f"- {cmd}" for cmd in valid_actions[:80])
        lines.append("Choose exactly one valid action.")
        return "\n\n".join(item for item in lines if item)

    def _replan_prompt(self, task_desc: str, observation: str, history: List[dict], repair_memory: str, valid_actions: List[str]) -> str:
        lines = [
            repair_memory.strip(),
            "# Task",
            f"Task description: {task_desc}",
            f"Current observation:\n{observation}",
            f"Recent history:\n{_history_excerpt(history, limit=self.history_window)}",
            "Valid actions:",
            *[f"- {item}" for item in valid_actions[:80]],
            "The agent is stuck. Revise the short plan.",
        ]
        return "\n\n".join(item for item in lines if item)

    def _run_episode(self, env, task: dict) -> Trajectory:
        env.load(task["task_name"], task["variation_idx"], self.simplification)
        observation, info = env.reset()
        task_desc = str(info.get("taskDesc", "") or task["task_name"])
        valid_actions = list(info.get("valid", []) or [])
        query_ctx = self._build_query_context(task, task_desc)

        used_memory_by_role: Dict[str, List[str]] = {"planner": [], "executor": [], "repair": []}
        used_memory_ids: List[str] = []
        trajectory_log: List[Dict[str, Any]] = []
        history: List[dict] = []
        action_step_types: List[str] = []

        planner_ctx = self.framework.skill_library.build_planner_context(query_ctx)
        planner_memory = render_planner_memory(planner_ctx)
        planner_ids = _collect_memory_ids_from_context(planner_ctx)
        used_memory_by_role["planner"] = planner_ids
        used_memory_ids.extend(planner_ids)

        plan_prompt = self._planner_prompt(task_desc, observation, valid_actions, planner_memory)
        plan_raw, _ = self.task_client.call(PLAN_SYSTEM, plan_prompt, max_tokens=512, temperature=0.3)
        plan = _parse_plan(plan_raw)

        trajectory_log.append({"role": "user", "content": f"Task: {task_desc}\nObservation: {observation}"})
        trajectory_log.append({"role": "assistant", "content": f"Plan: {json.dumps(plan, ensure_ascii=False)}"})

        stagnation = 0
        prev_score = float(info.get("score", 0) or 0)
        prev_obs_norm = _normalize_text(observation)
        final_score = prev_score
        done = False

        for step_idx in range(1, self.max_steps + 1):
            if done:
                break
            if not valid_actions:
                break

            exec_ctx = self.framework.skill_library.build_executor_context(query_ctx, current_subgoal="; ".join(plan.get("subgoals", [])[:3]))
            exec_memory = render_executor_memory(exec_ctx)
            executor_ids = _collect_memory_ids_from_context(exec_ctx)
            for mid in executor_ids:
                if mid not in used_memory_by_role["executor"]:
                    used_memory_by_role["executor"].append(mid)
                used_memory_ids.append(mid)

            action_prompt = self._executor_prompt(task_desc, observation, valid_actions, plan, exec_memory, history)
            action_raw, _ = self.task_client.call(ACTION_SYSTEM, action_prompt, max_tokens=256, temperature=0.2)
            command = _parse_command_response(action_raw, valid_actions)

            next_obs, reward, done, next_info = env.step(command)
            score = float(next_info.get("score", reward) or reward or 0)
            valid_actions = list(next_info.get("valid", []) or [])
            history.append(
                {
                    "step": step_idx,
                    "action": command,
                    "observation": next_obs,
                    "reward": reward,
                    "score": score,
                    "done": done,
                }
            )
            action_step_types.append("GENERAL")
            trajectory_log.append(
                {
                    "role": "assistant",
                    "content": (
                        f"Step {step_idx}\nAction: {command}\nReward: {reward}\nScore: {score}\nDone: {done}\nObservation: {next_obs}"
                    ),
                }
            )

            obs_norm = _normalize_text(next_obs)
            progressed = score > prev_score or obs_norm != prev_obs_norm
            stagnation = 0 if progressed else stagnation + 1
            prev_score = max(prev_score, score)
            prev_obs_norm = obs_norm
            observation = next_obs
            final_score = score

            if done:
                break

            if stagnation >= self.stagnation_limit:
                repair_ctx = self.framework.skill_library.build_repair_context(
                    query_ctx=query_ctx,
                    failure_signature="UNKNOWN_FAILURE",
                    verifier_feedback=f"No progress for {stagnation} steps.",
                )
                repair_memory = render_repair_memory(repair_ctx)
                repair_ids = _collect_memory_ids_from_context(repair_ctx)
                for mid in repair_ids:
                    if mid not in used_memory_by_role["repair"]:
                        used_memory_by_role["repair"].append(mid)
                    used_memory_ids.append(mid)
                replan_prompt = self._replan_prompt(task_desc, observation, history, repair_memory, valid_actions)
                repair_raw, _ = self.skill_client.call(REPLAN_SYSTEM, replan_prompt, max_tokens=384, temperature=0.2)
                repaired_plan = _parse_plan(repair_raw)
                if repaired_plan.get("subgoals") or repaired_plan.get("focus_objects") or repaired_plan.get("avoid"):
                    plan = repaired_plan
                    trajectory_log.append({"role": "assistant", "content": f"Replan: {json.dumps(plan, ensure_ascii=False)}"})
                stagnation = 0

        success = bool(done and final_score >= 1.0)
        traj = Trajectory(
            task_id=task["id"],
            domain="scienceworld",
            task_input=task_desc,
            trajectory=trajectory_log,
            success=success,
            error=None if success else ("done_without_success" if done else "max_steps_reached"),
            final_answer=json.dumps({"score": final_score, "done": done, "task": task_desc}, ensure_ascii=False),
            step_types=list(dict.fromkeys(action_step_types)) or list(task.get("operation_family", []) or ["GENERAL"]),
            task_family=str(task.get("task_family", "") or task.get("task_name", "")),
            operation_family=list(task.get("operation_family", []) or []),
            state_signature=dict(task.get("state_signature", {}) or {}),
            used_memory_ids=list(dict.fromkeys(used_memory_ids)),
            used_memory_by_role=used_memory_by_role,
        )
        setattr(
            traj,
            "verifier_meta",
            {
                "mode": "scienceworld_env",
                "passed": success,
                "score": final_score * 100.0,
                "normalized_score": final_score,
                "steps": len(history),
                "done": done,
                "task_name": task["task_name"],
                "variation_idx": task["variation_idx"],
                "task_desc": task_desc,
            },
        )
        for memory_id in traj.used_memory_ids:
            self.framework.skill_library.promote(memory_id, success=success)
        return traj

    def _build_round_result(self, round_num: int, tasks: list[dict], trajectories: list[Trajectory], patch_count: int) -> dict:
        success_count = sum(1 for item in trajectories if item.success)
        return {
            "round": round_num,
            "tasks": len(tasks),
            "success": success_count,
            "success_rate": success_count / len(tasks) if tasks else 0.0,
            "patches": patch_count,
            "typed_memory_detail": self.framework.skill_library.memory_items(),
            "task_results": [
                {
                    "task_id": t.task_id,
                    "success": t.success,
                    "error": t.error,
                    "final_answer": t.final_answer,
                    "trajectory": t.trajectory,
                    "verifier_meta": getattr(t, "verifier_meta", None),
                    "used_memory_ids": getattr(t, "used_memory_ids", []),
                    "used_memory_by_role": getattr(t, "used_memory_by_role", {}),
                }
                for t in trajectories
            ],
            "skill_library_stats": self.framework.skill_library.get_stats(),
        }

    def run_round(self, tasks: list[dict], round_num: int, checkpoint_path: Path | None = None, persisted_results: dict | None = None, resume_state: dict | None = None) -> dict:
        print(f"\n{'=' * 60}")
        print(f"ScienceWorld Round {round_num}")
        print(f"{'=' * 60}")

        trajectories: List[Trajectory] = []
        patches: List[MemoryCandidateRecord] = []
        if resume_state:
            trajectories = [_deserialize_trajectory(item) for item in resume_state.get("trajectories", [])]
            patches = [_deserialize_patch(item) for item in resume_state.get("pending_patches", [])]
            print(f"[Resume] round={round_num} restored_tasks={len(trajectories)}")

        completed_ids = {traj.task_id for traj in trajectories}
        env = self._build_env()
        try:
            for task in tasks:
                if task["id"] in completed_ids:
                    continue
                order_idx = len(trajectories) + 1
                print(f"  [Task {order_idx}/{len(tasks)}] START {task['id']}")
                try:
                    traj = self._run_episode(env, task)
                except Exception as exc:  # noqa: BLE001
                    traj = Trajectory(
                        task_id=task["id"],
                        domain="scienceworld",
                        task_input=task["task_name"],
                        trajectory=[],
                        success=False,
                        error=str(exc),
                        final_answer="",
                        step_types=list(task.get("operation_family", []) or ["GENERAL"]),
                        task_family=str(task.get("task_family", "") or task.get("task_name", "")),
                        operation_family=list(task.get("operation_family", []) or []),
                        state_signature=dict(task.get("state_signature", {}) or {}),
                        used_memory_ids=[],
                        used_memory_by_role={},
                    )
                    setattr(
                        traj,
                        "verifier_meta",
                        {
                            "mode": "scienceworld_env",
                            "passed": False,
                            "score": 0.0,
                            "normalized_score": 0.0,
                            "steps": 0,
                            "done": False,
                            "task_name": task["task_name"],
                            "variation_idx": task["variation_idx"],
                            "exception": str(exc),
                        },
                    )
                trajectories.append(traj)
                completed_ids.add(task["id"])
                analyst_type = "success" if traj.success else "error"
                current_patches: List[MemoryCandidateRecord] = self.framework._extract_patches_from_trajectory_moa(traj, analyst_type)
                patches.extend(current_patches)
                if round_num >= 1 and current_patches:
                    self.framework._consolidate_patches(current_patches)
                print(f"  [Task {len(trajectories)}/{len(tasks)}] END {task['id']} success={traj.success} score={getattr(traj, 'verifier_meta', {}).get('normalized_score', 0.0):.3f}")

                if checkpoint_path is not None:
                    checkpoint_payload = {
                        "results": persisted_results or {"rounds": []},
                        "current_round": {
                            "round": round_num,
                            "next_task_index": len(trajectories),
                            "trajectories": [_serialize_trajectory(item) for item in trajectories],
                            "pending_patches": [_serialize_patch(item) for item in patches] if round_num == 0 else [],
                            "typed_memory_detail": self.framework.skill_library.memory_items(),
                            "skill_library_stats": self.framework.skill_library.get_stats(),
                        },
                    }
                    _write_json_atomic(checkpoint_path, checkpoint_payload)
        finally:
            env.close()

        if round_num == 0 and patches:
            self.framework._consolidate_patches(patches)
        self.framework.skill_library.decay_all()

        result = self._build_round_result(round_num, tasks, trajectories, patch_count=len(patches))
        if checkpoint_path is not None:
            _write_json_atomic(checkpoint_path, {"results": persisted_results or {"rounds": []}, "current_round": None})
        return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Run ScienceWorld with MoA-style skill induction.")
    parser.add_argument("--rounds", type=int, default=2)
    parser.add_argument("--max-steps", type=int, default=25)
    parser.add_argument("--stagnation-limit", type=int, default=6)
    parser.add_argument("--history-window", type=int, default=6)
    parser.add_argument("--task-model", default="glm-4-flash")
    parser.add_argument("--skill-model", default="")
    parser.add_argument("--api-key", default=os.environ.get("BIGMODEL_CODING_PAAS_API_KEY", ""))
    parser.add_argument("--output-json", default="")
    parser.add_argument("--checkpoint-json", default="")
    parser.add_argument("--seed-skills-json", default="")
    parser.add_argument("--task-names", default="")
    parser.add_argument("--split", default="dev")
    parser.add_argument("--variations-per-task", type=int, default=2)
    parser.add_argument("--limit", type=int, default=60)
    parser.add_argument("--simplification", default="easy")
    args = parser.parse_args()

    runner = ScienceWorldMoARunner(
        api_key=args.api_key or None,
        task_model=args.task_model,
        skill_model=args.skill_model or None,
        max_steps=args.max_steps,
        stagnation_limit=args.stagnation_limit,
        history_window=args.history_window,
        simplification=args.simplification,
    )

    if args.seed_skills_json:
        seed_path = Path(args.seed_skills_json)
        if seed_path.exists():
            runner.load_seed_skills(json.loads(seed_path.read_text(encoding="utf-8")))

    tasks = runner.enumerate_tasks(
        parse_task_names(args.task_names) if args.task_names else None,
        split=args.split,
        variations_per_task=args.variations_per_task,
        limit=args.limit,
    )

    output_path = Path(args.output_json) if args.output_json else (
        THIS_DIR.parent / "assets" / "output" / "scienceworld" / f"scienceworld_eval_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    checkpoint_path = Path(args.checkpoint_json) if args.checkpoint_json else output_path.with_suffix(output_path.suffix + ".checkpoint.json")

    run_config = {
        "benchmark": "ScienceWorld",
        "rounds": args.rounds,
        "max_steps": args.max_steps,
        "stagnation_limit": args.stagnation_limit,
        "history_window": args.history_window,
        "task_model": args.task_model,
        "skill_model": args.skill_model or args.task_model,
        "split": args.split,
        "task_count": len(tasks),
        "variations_per_task": args.variations_per_task,
        "simplification": args.simplification,
    }
    results = {
        "benchmark": "ScienceWorld",
        "tasks": [task["id"] for task in tasks],
        "rounds": [],
        "run_config": run_config,
    }
    current_round_state = None

    if checkpoint_path.exists():
        checkpoint_payload = json.loads(checkpoint_path.read_text(encoding="utf-8"))
        saved_rounds = checkpoint_payload.get("results", {}).get("rounds", [])
        if saved_rounds:
            results["rounds"] = saved_rounds
        current_round_state = checkpoint_payload.get("current_round")
        print(f"[Checkpoint] restored saved_rounds={len(results['rounds'])}")

    start_round = len(results["rounds"])
    if current_round_state is not None:
        start_round = int(current_round_state.get("round", start_round))

    for round_num in range(start_round, args.rounds):
        resume_state = current_round_state if current_round_state and int(current_round_state.get("round", -1)) == round_num else None
        round_result = runner.run_round(
            tasks,
            round_num,
            checkpoint_path=checkpoint_path,
            persisted_results=results,
            resume_state=resume_state,
        )
        results["rounds"].append(round_result)
        _write_json_atomic(output_path, results)
        _write_json_atomic(checkpoint_path, {"results": results, "current_round": None})
        current_round_state = None
        print(
            f"[Round {round_num}] success={round_result['success']}/{round_result['tasks']} "
            f"({round_result['success_rate']:.1%}) patches={round_result['patches']}"
        )

    print(f"[Done] Wrote results to {output_path}")


if __name__ == "__main__":
    main()
