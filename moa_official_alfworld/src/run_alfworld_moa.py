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
from typing import Any, Dict, List, Sequence

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

try:
    from alfworld.agents.environment import get_environment
except Exception:  # noqa: BLE001
    get_environment = None

from alfworld_loader import OFFICIAL_SPLIT_MAP, build_official_env_config, build_task_from_gamefile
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


PLAN_SYSTEM = """You are planning an ALFWorld task in the official text environment.
Use the task description and current observation to propose a short actionable plan.
Return ONLY JSON with this shape:
{
  "subgoals": ["..."],
  "focus_objects": ["..."],
  "avoid": ["..."]
}
"""

ACTION_SYSTEM = """You are selecting the next ALFWorld command.
You must choose exactly one command from the admissible commands list.
Return ONLY JSON:
{"command": "<one admissible command>", "reason": "<short reason>"}
"""

REPLAN_SYSTEM = """You are revising an ALFWorld plan after the agent made no progress.
Use the failure notes and repair memory to propose a better short plan.
Return ONLY JSON with this shape:
{
  "subgoals": ["..."],
  "focus_objects": ["..."],
  "avoid": ["..."]
}
"""


def _json_safe(value: Any) -> Any:
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if isinstance(value, dict):
        return {k: _json_safe(v) for k, v in value.items()}
    return str(value)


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
        domain=data.get("domain", "alfworld"),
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


def _parse_command_response(text: str, admissible_commands: Sequence[str]) -> str:
    if not admissible_commands:
        return ""
    normalized = {_normalize_text(cmd): cmd for cmd in admissible_commands}
    data = _parse_json_block(text)
    candidate = str(data.get("command", "") or "").strip()
    if candidate:
        exact = normalized.get(_normalize_text(candidate))
        if exact:
            return exact

    raw = (text or "").strip()
    for cmd in admissible_commands:
        if cmd in raw:
            return cmd

    return ""


def _history_excerpt(history: List[dict], limit: int = 6) -> str:
    lines: List[str] = []
    for item in history[-limit:]:
        lines.append(f"Step {item['step']}: action={item['action']}")
        lines.append(f"Observation: {item['observation'][:240]}")
        lines.append(f"Score={item.get('score', 0)} Won={item.get('won', False)} Done={item.get('done', False)}")
    return "\n".join(lines).strip()


def _command_step_type(command: str) -> str:
    text = _normalize_text(command)
    if text.startswith("go to "):
        return "NAVIGATE"
    if text.startswith("take "):
        return "TAKE"
    if text.startswith("put "):
        return "PUT"
    if text.startswith("open "):
        return "OPEN"
    if text.startswith("close "):
        return "CLOSE"
    if text.startswith("clean "):
        return "CLEAN"
    if text.startswith("cool "):
        return "COOL"
    if text.startswith("heat "):
        return "HEAT"
    if text.startswith("slice "):
        return "SLICE"
    if text.startswith("toggle "):
        return "TOGGLE"
    if text.startswith("examine "):
        return "EXAMINE"
    if text == "inventory":
        return "INVENTORY"
    if text == "look":
        return "LOOK"
    return "GENERAL"


def _first(value: Any, default: Any = None) -> Any:
    if isinstance(value, (list, tuple)):
        return value[0] if value else default
    return default if value is None else value


class OfficialALFWorldMoARunner:
    def __init__(
        self,
        alfworld_data_root: str | Path,
        api_key: str | None = None,
        task_model: str = "glm-4-flash",
        skill_model: str | None = None,
        max_steps: int = 50,
        stagnation_limit: int = 6,
        history_window: int = 6,
        memory_roles: set[str] | None = None,
        enable_planner_episode_memory: bool = True,
        enable_repair_episode_memory: bool = True,
        enable_writeback: bool = True,
    ) -> None:
        if get_environment is None:
            raise RuntimeError("alfworld is not available in this environment")

        self.alfworld_data_root = Path(alfworld_data_root).expanduser().resolve()
        self.dataset_root = self.alfworld_data_root / "json_2.1.1"
        self.task_client = TimeoutRetryLLMClient(api_key=api_key, model=task_model, timeout_seconds=120, max_retries=3)
        self.skill_client = TimeoutRetryLLMClient(api_key=api_key, model=skill_model or task_model, timeout_seconds=120, max_retries=3)
        self.framework = MoAEvoT2S(self.task_client, skill_client=self.skill_client)
        self.max_steps = max(1, int(max_steps))
        self.stagnation_limit = max(2, int(stagnation_limit))
        self.history_window = max(1, int(history_window))
        self.official_config = build_official_env_config(self.alfworld_data_root, max_steps=self.max_steps)
        normalized_roles = {
            str(role).strip().lower()
            for role in (memory_roles or {"planner", "executor", "repair"})
            if str(role).strip()
        }
        self.memory_roles = normalized_roles
        self.enable_planner_episode_memory = bool(enable_planner_episode_memory)
        self.enable_repair_episode_memory = bool(enable_repair_episode_memory)
        self.enable_writeback = bool(enable_writeback)

    def load_seed_skills(self, payload: list[dict] | dict) -> None:
        _load_typed_memory_payload(self.framework, payload)

    def _role_enabled(self, role: str) -> bool:
        return role.strip().lower() in self.memory_roles

    def _planner_context(self, query_ctx: dict) -> dict:
        if not self._role_enabled("planner"):
            return {
                "task_summary": query_ctx.get("user_goal_signature", {}),
                "active_plan_templates": [],
                "active_procedural_skills": [],
                "active_failure_guards": [],
                "episodic_exemplars": [],
            }
        planner_ctx = self.framework.skill_library.build_planner_context(query_ctx)
        if not self.enable_planner_episode_memory:
            planner_ctx["episodic_exemplars"] = []
        return planner_ctx

    def _executor_context(self, query_ctx: dict, current_subgoal: str) -> dict:
        if not self._role_enabled("executor"):
            return {
                "current_subgoal": current_subgoal,
                "primary_procedure": None,
                "supporting_procedures": [],
                "applicability_checks": [],
                "required_lookup_order": [],
                "required_variables": [],
                "step_invariants": [],
                "forbidden_patterns": [],
                "layered_guards": {"api_correctness": [], "data_boundary": [], "task_logic": []},
                "required_postchecks": [],
            }
        return self.framework.skill_library.build_executor_context(query_ctx, current_subgoal=current_subgoal)

    def _repair_context(self, query_ctx: dict, failure_signature: str, verifier_feedback: str) -> dict:
        if not self._role_enabled("repair"):
            return {
                "failure_signature": failure_signature,
                "primary_operator": None,
                "supporting_operators": [],
                "patch_rules": [],
                "must_preserve": [],
                "forbidden_patterns": [],
                "repair_guards": [],
                "verifier_feedback": verifier_feedback,
                "repair_exemplar": None,
            }
        repair_ctx = self.framework.skill_library.build_repair_context(
            query_ctx=query_ctx,
            failure_signature=failure_signature,
            verifier_feedback=verifier_feedback,
        )
        if not self.enable_repair_episode_memory:
            repair_ctx["repair_exemplar"] = None
        return repair_ctx

    def _build_query_context(self, task: dict) -> dict:
        return self.framework.skill_library.build_query_context(
            task_id=task["id"],
            task_domain="alfworld",
            task_keywords=self.framework._extract_task_keywords(task.get("instruction_only", "")),
            task_step_types=list(task.get("operation_family", []) or ["GENERAL"]),
            task_family=str(task.get("task_family", "") or task.get("task_type", "")),
            operation_family=list(task.get("operation_family", []) or ["GENERAL"]),
            state_signature=dict(task.get("state_signature", {}) or {}),
            stage="planner",
        )

    def _planner_prompt(self, task: dict, observation: str, planner_memory: str) -> str:
        pieces = [planner_memory.strip(), "# Task", f"Task description: {task.get('task_desc', '')}", f"Current observation:\n{observation}"]
        pieces.append("Return a short plan that focuses on concrete object routing and state changes.")
        return "\n\n".join(part for part in pieces if part)

    def _executor_prompt(
        self,
        task: dict,
        observation: str,
        admissible_commands: Sequence[str],
        plan: dict,
        executor_memory: str,
        history: List[dict],
    ) -> str:
        lines = [executor_memory.strip(), "# Task", f"Task description: {task.get('task_desc', '')}"]
        if plan.get("subgoals"):
            lines.append("Plan subgoals:\n- " + "\n- ".join(plan["subgoals"]))
        if plan.get("focus_objects"):
            lines.append("Focus objects:\n- " + "\n- ".join(plan["focus_objects"]))
        if plan.get("avoid"):
            lines.append("Avoid:\n- " + "\n- ".join(plan["avoid"]))
        lines.append(f"Current observation:\n{observation}")
        if history:
            lines.append(f"Recent history:\n{_history_excerpt(history, limit=self.history_window)}")
        lines.append("Admissible commands:")
        lines.extend(f"- {cmd}" for cmd in admissible_commands)
        lines.append("Choose the single best next command from the admissible commands.")
        return "\n\n".join(item for item in lines if item)

    def _replan_prompt(self, task: dict, observation: str, history: List[dict], repair_memory: str) -> str:
        lines = [
            repair_memory.strip(),
            "# Task",
            f"Task description: {task.get('task_desc', '')}",
            f"Current observation:\n{observation}",
            f"Recent history:\n{_history_excerpt(history, limit=self.history_window)}",
            "The agent is stuck. Revise the plan to break the loop.",
        ]
        return "\n\n".join(item for item in lines if item)

    def _build_official_env(self, train_eval: str):
        Env = get_environment(self.official_config["env"]["type"])
        env_factory = Env(self.official_config, train_eval=train_eval)
        batch_env = env_factory.init_env(batch_size=1)
        return env_factory, batch_env

    def _run_episode(self, env, task: dict, initial_obs_batch, initial_info: dict) -> Trajectory:
        used_memory_by_role: Dict[str, List[str]] = {"planner": [], "executor": [], "repair": []}
        used_memory_ids: List[str] = []
        trajectory_log: List[Dict[str, Any]] = []
        history: List[dict] = []
        action_step_types: List[str] = []

        observation = str(_first(initial_obs_batch, "") or "")
        admissible_commands = list(_first(initial_info.get("admissible_commands"), []) or [])
        won = bool(_first(initial_info.get("won"), False))
        done = won

        query_ctx = self._build_query_context(task)
        planner_ctx = self._planner_context(query_ctx)
        planner_memory = render_planner_memory(planner_ctx)
        planner_ids = _collect_memory_ids_from_context(planner_ctx)
        used_memory_by_role["planner"] = planner_ids
        used_memory_ids.extend(planner_ids)

        plan_prompt = self._planner_prompt(task, observation, planner_memory)
        plan_raw, _ = self.task_client.call(PLAN_SYSTEM, plan_prompt, max_tokens=512, temperature=0.3)
        plan = _parse_plan(plan_raw)

        trajectory_log.append(
            {
                "role": "user",
                "content": f"Task: {task.get('task_desc', '')}\nObservation: {observation}",
            }
        )
        trajectory_log.append({"role": "assistant", "content": f"Plan: {json.dumps(plan, ensure_ascii=False)}"})

        stagnation = 0
        prev_state_key = _normalize_text(observation)
        prev_score = 0.0
        invalid_action_response = ""

        for step_idx in range(1, self.max_steps + 1):
            if won or done:
                break
            if not admissible_commands:
                break

            exec_ctx = self._executor_context(query_ctx, current_subgoal="; ".join(plan.get("subgoals", [])[:3]))
            exec_memory = render_executor_memory(exec_ctx)
            executor_ids = _collect_memory_ids_from_context(exec_ctx)
            for mid in executor_ids:
                if mid not in used_memory_by_role["executor"]:
                    used_memory_by_role["executor"].append(mid)
                used_memory_ids.append(mid)

            action_prompt = self._executor_prompt(
                task=task,
                observation=observation,
                admissible_commands=admissible_commands,
                plan=plan,
                executor_memory=exec_memory,
                history=history,
            )
            action_raw, _ = self.task_client.call(ACTION_SYSTEM, action_prompt, max_tokens=256, temperature=0.2)
            command = _parse_command_response(action_raw, admissible_commands)
            if not command:
                invalid_action_response = action_raw
                trajectory_log.append(
                    {
                        "role": "assistant",
                        "content": (
                            f"Step {step_idx}\n"
                            "Action parse failed: model did not return an exact admissible command.\n"
                            f"Raw response: {str(action_raw)[:1000]}"
                        ),
                    }
                )
                break

            obs_batch, scores, dones, infos = env.step([command])
            observation = str(_first(obs_batch, "") or "")
            score = float(_first(scores, 0.0) or 0.0)
            done = bool(_first(dones, False))
            won = bool(_first(infos.get("won"), False))
            admissible_commands = list(_first(infos.get("admissible_commands"), []) or [])

            history.append(
                {
                    "step": step_idx,
                    "action": command,
                    "observation": observation,
                    "score": score,
                    "won": won,
                    "done": done,
                }
            )
            action_step_types.append(_command_step_type(command))
            trajectory_log.append(
                {
                    "role": "assistant",
                    "content": (
                        f"Step {step_idx}\n"
                        f"Action: {command}\n"
                        f"Observation: {observation}\n"
                        f"Score: {score}\nWon: {won}\nDone: {done}"
                    ),
                }
            )

            state_key = _normalize_text(observation)
            progressed = bool(score > prev_score) or state_key != prev_state_key
            stagnation = 0 if progressed else stagnation + 1
            prev_score = max(prev_score, score)
            prev_state_key = state_key

            if done or won:
                break

            if stagnation >= self.stagnation_limit:
                repair_ctx = self._repair_context(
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

                replan_prompt = self._replan_prompt(task, observation, history, repair_memory)
                repair_raw, _ = self.skill_client.call(REPLAN_SYSTEM, replan_prompt, max_tokens=384, temperature=0.2)
                repaired_plan = _parse_plan(repair_raw)
                if repaired_plan.get("subgoals") or repaired_plan.get("focus_objects") or repaired_plan.get("avoid"):
                    plan = repaired_plan
                    trajectory_log.append({"role": "assistant", "content": f"Replan: {json.dumps(plan, ensure_ascii=False)}"})
                stagnation = 0

        success = bool(won)
        final_answer = json.dumps(
            {
                "won": success,
                "done": done,
                "steps": len(history),
                "last_action": history[-1]["action"] if history else "",
                "task_desc": task.get("task_desc", ""),
            },
            ensure_ascii=False,
        )
        traj = Trajectory(
            task_id=task["id"],
            domain="alfworld",
            task_input=task.get("task_desc", "") or task.get("instruction", ""),
            trajectory=trajectory_log,
            success=success,
            error=None if success else ("invalid_action_parse" if invalid_action_response else ("done_without_win" if done else "max_steps_reached")),
            final_answer=final_answer,
            step_types=list(dict.fromkeys(action_step_types)) or list(task.get("operation_family", []) or ["GENERAL"]),
            task_family=str(task.get("task_family", "") or task.get("task_type", "")),
            operation_family=list(task.get("operation_family", []) or []),
            state_signature=dict(task.get("state_signature", {}) or {}),
            used_memory_ids=list(dict.fromkeys(used_memory_ids)),
            used_memory_by_role=used_memory_by_role,
        )
        setattr(
            traj,
            "verifier_meta",
            {
                "mode": "alfworld_official_env",
                "passed": success,
                "score": 100.0 if success else 0.0,
                "steps": len(history),
                "won": success,
                "done": done,
                "invalid_action_parse": bool(invalid_action_response),
                "invalid_action_response": invalid_action_response[:1000],
                "task_type": task.get("task_type", ""),
                "split": task.get("split", ""),
            },
        )
        if self.enable_writeback:
            for memory_id in traj.used_memory_ids:
                self.framework.skill_library.promote(memory_id, success=success)
        return traj

    def _build_round_result(self, round_num: int, tasks: list[dict], trajectories: list[Trajectory], patch_count: int) -> dict:
        success_count = sum(1 for item in trajectories if item.success)
        split_stats: Dict[str, Dict[str, int]] = {}
        task_map = {task["id"]: task for task in tasks}
        for traj in trajectories:
            split = str(task_map.get(traj.task_id, {}).get("split", "unknown"))
            split_stats.setdefault(split, {"tasks": 0, "success": 0})
            split_stats[split]["tasks"] += 1
            split_stats[split]["success"] += 1 if traj.success else 0
        for item in split_stats.values():
            item["success_rate"] = item["success"] / item["tasks"] if item["tasks"] else 0.0
        return {
            "round": round_num,
            "tasks": len(tasks),
            "success": success_count,
            "success_rate": success_count / len(tasks) if tasks else 0.0,
            "patches": patch_count,
            "split_stats": split_stats,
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

    def enumerate_official_tasks(self) -> List[dict]:
        tasks: List[dict] = []
        for split, official_split in OFFICIAL_SPLIT_MAP.items():
            env_factory, _ = self._build_official_env(official_split)
            for game_path in env_factory.game_files:
                tasks.append(build_task_from_gamefile(game_path, self.dataset_root))
        return tasks

    def run_round(
        self,
        tasks: list[dict],
        round_num: int,
        checkpoint_path: Path | None = None,
        persisted_results: dict | None = None,
        resume_state: dict | None = None,
    ) -> dict:
        print(f"\n{'=' * 60}")
        print(f"ALFWorld Official Round {round_num}")
        print(f"{'=' * 60}")

        trajectories: List[Trajectory] = []
        patches: List[MemoryCandidateRecord] = []
        if resume_state:
            trajectories = [_deserialize_trajectory(item) for item in resume_state.get("trajectories", [])]
            patches = [_deserialize_patch(item) for item in resume_state.get("pending_patches", [])]
            print(f"[Resume] round={round_num} restored_tasks={len(trajectories)}")

        completed_ids = {traj.task_id for traj in trajectories}
        task_map = {task["id"]: task for task in tasks}
        total_by_split = {
            split: sum(1 for task in tasks if task.get("split") == split)
            for split in OFFICIAL_SPLIT_MAP
        }

        for split, official_split in OFFICIAL_SPLIT_MAP.items():
            env_factory, env = self._build_official_env(official_split)
            target_total = total_by_split.get(split, env_factory.num_games)
            seen_in_split = sum(1 for task_id in completed_ids if task_id.startswith(f"{split}/"))
            duplicate_budget = max(1000, int(getattr(env_factory, "num_games", 0) or 0) * 5, target_total * 20)
            while seen_in_split < target_total and duplicate_budget > 0:
                obs_batch, info = env.reset()
                gamefile = str(_first(info.get("extra.gamefile"), "") or "")
                if not gamefile:
                    duplicate_budget -= 1
                    continue
                task = build_task_from_gamefile(gamefile, self.dataset_root)
                if task["id"] in completed_ids:
                    duplicate_budget -= 1
                    continue
                if task["id"] not in task_map:
                    duplicate_budget -= 1
                    continue
                order_idx = len(trajectories) + 1
                print(f"  [Task {order_idx}/{len(tasks)}] START {task['id']} ({split} | {task.get('task_type', '')})")
                try:
                    traj = self._run_episode(env, task, obs_batch, info)
                except Exception as exc:  # noqa: BLE001
                    traj = Trajectory(
                        task_id=task["id"],
                        domain="alfworld",
                        task_input=task.get("task_desc", "") or task.get("instruction", ""),
                        trajectory=[],
                        success=False,
                        error=str(exc),
                        final_answer="",
                        step_types=list(task.get("operation_family", []) or ["GENERAL"]),
                        task_family=str(task.get("task_family", "") or task.get("task_type", "")),
                        operation_family=list(task.get("operation_family", []) or []),
                        state_signature=dict(task.get("state_signature", {}) or {}),
                        used_memory_ids=[],
                        used_memory_by_role={},
                    )
                    setattr(
                        traj,
                        "verifier_meta",
                        {
                            "mode": "alfworld_official_env",
                            "passed": False,
                            "score": 0.0,
                            "steps": 0,
                            "won": False,
                            "done": False,
                            "exception": str(exc),
                            "task_type": task.get("task_type", ""),
                            "split": task.get("split", ""),
                        },
                    )
                trajectories.append(traj)
                completed_ids.add(task["id"])
                seen_in_split += 1
                current_patches: List[MemoryCandidateRecord] = []
                if self.enable_writeback and round_num >= 1:
                    analyst_type = "success" if traj.success else "error"
                    current_patches = self.framework._extract_patches_from_trajectory_moa(traj, analyst_type)
                    patches.extend(current_patches)
                    if current_patches:
                        self.framework._consolidate_patches(current_patches)
                print(f"  [Task {len(trajectories)}/{len(tasks)}] END {task['id']} success={traj.success} steps={getattr(traj, 'verifier_meta', {}).get('steps', 0)}")

                if checkpoint_path is not None:
                    checkpoint_payload = {
                        "results": persisted_results or {"rounds": []},
                        "current_round": {
                            "round": round_num,
                            "next_task_index": len(trajectories),
                            "trajectories": [_serialize_trajectory(item) for item in trajectories],
                            "pending_patches": [_serialize_patch(item) for item in patches] if self.enable_writeback and round_num == 0 else [],
                            "typed_memory_detail": self.framework.skill_library.memory_items(),
                            "skill_library_stats": self.framework.skill_library.get_stats(),
                        },
                    }
                    _write_json_atomic(checkpoint_path, checkpoint_payload)
                duplicate_budget = max(duplicate_budget - 1, 0)

            if seen_in_split < target_total:
                raise RuntimeError(f"Official ALFWorld split {split} did not yield enough unique tasks: {seen_in_split}/{target_total}")

        if self.enable_writeback and round_num == 0:
            patches = self.framework._generate_patches_moa(trajectories)
            if patches:
                self.framework._consolidate_patches(patches)
        if self.enable_writeback:
            self.framework.skill_library.decay_all()

        result = self._build_round_result(round_num, tasks, trajectories, patch_count=len(patches))
        if checkpoint_path is not None:
            _write_json_atomic(checkpoint_path, {"results": persisted_results or {"rounds": []}, "current_round": None})
        return result


def _resolve_alfworld_data_root(args: argparse.Namespace) -> Path:
    if args.alfworld_data_root:
        return Path(args.alfworld_data_root).expanduser()
    legacy = Path(args.alfworld_root).expanduser()
    if legacy.name == "json_2.1.1":
        return legacy.parent
    return legacy


def main() -> None:
    parser = argparse.ArgumentParser(description="Run ALFWorld with the official AlfredTWEnv wrapper.")
    parser.add_argument("--alfworld-data-root", default="")
    parser.add_argument("--alfworld-root", default=os.path.expanduser("~/.cache/alfworld/json_2.1.1"))
    parser.add_argument("--task-ids", default="")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument(
        "--start-round",
        type=int,
        default=None,
        help="Logical round index to start from. Use 1 with --rounds 2 for seeded Round1-only rollouts.",
    )
    parser.add_argument("--max-steps", type=int, default=50)
    parser.add_argument("--stagnation-limit", type=int, default=6)
    parser.add_argument("--history-window", type=int, default=6)
    parser.add_argument("--task-model", default="glm-4-flash")
    parser.add_argument("--skill-model", default="")
    parser.add_argument("--api-key", default=os.environ.get("BIGMODEL_CODING_PAAS_API_KEY", ""))
    parser.add_argument("--output-json", default="")
    parser.add_argument("--checkpoint-json", default="")
    parser.add_argument("--seed-skills-json", default="")
    parser.add_argument(
        "--memory-roles",
        default="planner,executor,repair",
        help="Comma-separated enabled memory injection roles. Use 'none' to disable all memory injection.",
    )
    parser.add_argument(
        "--disable-planner-episode-memory",
        action="store_true",
        help="Keep planner retrieval active but remove episodic exemplars from planner prompts.",
    )
    parser.add_argument(
        "--disable-repair-episode-memory",
        action="store_true",
        help="Keep repair retrieval active but remove repair exemplars from repair prompts.",
    )
    parser.add_argument(
        "--disable-writeback",
        action="store_true",
        help="Disable promotion, patch extraction, and skill-library updates.",
    )
    args = parser.parse_args()

    role_tokens = [item.strip().lower() for item in str(args.memory_roles).split(",") if item.strip()]
    if "none" in role_tokens:
        memory_roles: set[str] = set()
    else:
        memory_roles = {item for item in role_tokens if item in {"planner", "executor", "repair"}}
        if not role_tokens:
            memory_roles = {"planner", "executor", "repair"}
        elif not memory_roles:
            raise SystemExit("Invalid --memory-roles. Use a comma-separated subset of planner,executor,repair or 'none'.")

    alfworld_data_root = _resolve_alfworld_data_root(args).resolve()
    runner = OfficialALFWorldMoARunner(
        alfworld_data_root=alfworld_data_root,
        api_key=args.api_key or None,
        task_model=args.task_model,
        skill_model=args.skill_model or None,
        max_steps=args.max_steps,
        stagnation_limit=args.stagnation_limit,
        history_window=args.history_window,
        memory_roles=memory_roles,
        enable_planner_episode_memory=not args.disable_planner_episode_memory,
        enable_repair_episode_memory=not args.disable_repair_episode_memory,
        enable_writeback=not args.disable_writeback,
    )

    tasks = runner.enumerate_official_tasks()
    requested_task_ids = [item.strip() for item in args.task_ids.split(",") if item.strip()]
    if requested_task_ids:
        task_by_id = {task["id"]: task for task in tasks}
        missing = [task_id for task_id in requested_task_ids if task_id not in task_by_id]
        if missing:
            raise SystemExit(f"Unknown ALFWorld task ids: {', '.join(missing[:10])}")
        tasks = [task_by_id[task_id] for task_id in requested_task_ids]
    if args.limit and args.limit > 0:
        tasks = tasks[: int(args.limit)]
    output_path = Path(args.output_json) if args.output_json else (
        THIS_DIR.parent / "assets" / "output" / "alfworld" / f"alfworld_official_eval_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    checkpoint_path = Path(args.checkpoint_json) if args.checkpoint_json else output_path.with_suffix(output_path.suffix + ".checkpoint.json")

    run_config = {
        "official_eval": True,
        "alfworld_data_root": str(alfworld_data_root),
        "task_count": len(tasks),
        "splits": list(OFFICIAL_SPLIT_MAP.keys()),
        "rounds": args.rounds,
        "start_round": args.start_round,
        "task_ids": [task["id"] for task in tasks],
        "limit": args.limit,
        "max_steps": args.max_steps,
        "stagnation_limit": args.stagnation_limit,
        "history_window": args.history_window,
        "task_model": args.task_model,
        "skill_model": args.skill_model or args.task_model,
        "memory_roles": sorted(memory_roles),
        "planner_episode_memory": not args.disable_planner_episode_memory,
        "repair_episode_memory": not args.disable_repair_episode_memory,
        "writeback": not args.disable_writeback,
    }
    results = {
        "benchmark": "ALFWorld",
        "tasks": [task["id"] for task in tasks],
        "rounds": [],
        "run_config": run_config,
    }
    current_round_state = None

    if checkpoint_path.exists():
        checkpoint_payload = json.loads(checkpoint_path.read_text(encoding="utf-8"))
        results = checkpoint_payload.get("results", results)
        results["run_config"] = run_config
        current_round_state = checkpoint_payload.get("current_round")
        if current_round_state and current_round_state.get("typed_memory_detail"):
            runner.load_seed_skills(current_round_state["typed_memory_detail"])
        elif results.get("rounds"):
            latest_typed_memory = results["rounds"][-1].get("typed_memory_detail")
            if latest_typed_memory:
                runner.load_seed_skills(latest_typed_memory)
    elif args.seed_skills_json:
        payload = json.loads(Path(args.seed_skills_json).read_text(encoding="utf-8"))
        runner.load_seed_skills(payload)

    start_round = len(results.get("rounds", [])) if args.start_round is None else int(args.start_round)
    if current_round_state is not None:
        start_round = int(current_round_state.get("round", start_round))

    for round_num in range(start_round, args.rounds):
        resume_state = current_round_state if current_round_state and int(current_round_state.get("round", -1)) == round_num else None
        round_result = runner.run_round(
            tasks=tasks,
            round_num=round_num,
            checkpoint_path=checkpoint_path,
            persisted_results=results,
            resume_state=resume_state,
        )
        if len(results["rounds"]) > round_num:
            results["rounds"][round_num] = round_result
        else:
            results["rounds"].append(round_result)
        _write_json_atomic(output_path, results)
        _write_json_atomic(checkpoint_path, {"results": results, "current_round": None})
        current_round_state = None


if __name__ == "__main__":
    main()
