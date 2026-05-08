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
from typing import Any, Dict, Iterable, List, Sequence

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

try:
    import gymnasium
    import miniwob
    from miniwob.action import ActionSpaceConfig, ActionTypes
except Exception:  # noqa: BLE001
    gymnasium = None
    miniwob = None
    ActionSpaceConfig = None
    ActionTypes = None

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
from miniwob_loader import build_nosearch_tasks, group_tasks_by_env, parse_env_names
from moa_evo_t2s import MemoryCandidateRecord, MoAEvoT2S, Trajectory
from prompts.executor_context import render_executor_memory
from prompts.planner_context import render_planner_memory
from prompts.repair_context import render_repair_memory


PLAN_SYSTEM = """You are planning a MiniWoB++ web task.
Given the instruction, task fields, and DOM snapshot, produce a short plan.
Return ONLY JSON:
{
  "subgoals": ["..."],
  "focus_objects": ["..."],
  "avoid": ["..."]
}
"""

ACTION_SYSTEM = """You are selecting the next MiniWoB++ action.
You must output exactly one JSON object:
{
  "action_type": "CLICK_ELEMENT | FOCUS_ELEMENT_AND_TYPE_FIELD | FOCUS_ELEMENT_AND_TYPE_TEXT | PRESS_KEY | NONE",
  "ref": 0,
  "field": 0,
  "text": "",
  "key": "<Enter>",
  "target_text": "",
  "reason": ""
}

Rules:
- Use only listed refs and field indices.
- Prefer FOCUS_ELEMENT_AND_TYPE_FIELD when the instruction requires typing a provided field value.
- Use PRESS_KEY mainly for "<Enter>" and "<Tab>".
- If no progress is possible, return NONE.
"""

REPLAN_SYSTEM = """You are revising a MiniWoB++ plan after the agent made no progress.
Use the repair memory and recent failures to propose a better short plan.
Return ONLY JSON:
{
  "subgoals": ["..."],
  "focus_objects": ["..."],
  "avoid": ["..."]
}
"""


if ActionTypes is not None:
    MINIWOB_ACTION_TYPES = [
        ActionTypes.NONE,
        ActionTypes.CLICK_ELEMENT,
        ActionTypes.PRESS_KEY,
        ActionTypes.FOCUS_ELEMENT_AND_TYPE_TEXT,
        ActionTypes.FOCUS_ELEMENT_AND_TYPE_FIELD,
    ]
    ACTION_NAME_LOOKUP = {item.name: item for item in MINIWOB_ACTION_TYPES}
else:
    MINIWOB_ACTION_TYPES = []
    ACTION_NAME_LOOKUP = {}
MINIWOB_ALLOWED_KEYS = ["<Enter>", "<Tab>", " "]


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
        domain=data.get("domain", "miniwob"),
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


def _fields_list(observation: dict) -> List[tuple[str, str]]:
    items = []
    for pair in observation.get("fields", []) or []:
        if isinstance(pair, (list, tuple)) and len(pair) >= 2:
            items.append((str(pair[0]), str(pair[1])))
    return items


def _short(value: Any, limit: int = 80) -> str:
    text = str(value or "").strip().replace("\n", " ")
    return text[: limit - 1] + "…" if len(text) > limit else text


def _is_text_input(element: dict) -> bool:
    tag = str(element.get("tag", "") or "").lower()
    elem_type = str(element.get("type", "") or "").lower()
    classes = str(element.get("classes", "") or "").lower()
    if tag == "textarea":
        return True
    if tag == "input" and elem_type not in {"checkbox", "radio", "button", "submit", "reset", "range"}:
        return True
    return "textbox" in classes or "input" in classes


def _summarize_dom_elements(observation: dict, limit: int = 24) -> List[dict]:
    rows: List[dict] = []
    for element in observation.get("dom_elements", []) or []:
        text = _short(element.get("text", ""), 60)
        value = _short(element.get("value", ""), 40)
        placeholder = _short(element.get("placeholder", ""), 40)
        title = _short(element.get("title", ""), 40)
        if not any([text, value, placeholder, title, str(element.get("tag", "")).strip()]):
            continue
        rows.append(
            {
                "ref": int(element.get("ref", -1)),
                "tag": str(element.get("tag", "") or ""),
                "text": text,
                "value": value,
                "placeholder": placeholder,
                "title": title,
                "type": str(element.get("type", "") or ""),
                "focused": bool(element.get("focused", False)),
            }
        )
        if len(rows) >= limit:
            break
    return rows


def _elements_prompt_block(observation: dict) -> str:
    rows = _summarize_dom_elements(observation)
    if not rows:
        return "(no DOM elements summarized)"
    lines = []
    for item in rows:
        attrs = [
            f"ref={item['ref']}",
            f"tag={item['tag']}",
        ]
        if item["type"]:
            attrs.append(f"type={item['type']}")
        if item["focused"]:
            attrs.append("focused=true")
        if item["text"]:
            attrs.append(f"text={item['text']}")
        if item["value"]:
            attrs.append(f"value={item['value']}")
        if item["placeholder"]:
            attrs.append(f"placeholder={item['placeholder']}")
        if item["title"]:
            attrs.append(f"title={item['title']}")
        lines.append("- " + " | ".join(attrs))
    return "\n".join(lines)


def _fields_prompt_block(observation: dict) -> str:
    items = _fields_list(observation)
    if not items:
        return "(no task fields)"
    return "\n".join(f"- field[{idx}] {name} = {value}" for idx, (name, value) in enumerate(items))


def _observation_signature(observation: dict) -> str:
    parts = [str(observation.get("utterance", "") or "")]
    rows = _summarize_dom_elements(observation, limit=16)
    for item in rows:
        parts.append("|".join([str(item.get("ref", "")), item.get("tag", ""), item.get("text", ""), item.get("value", "")]))
    return _normalize_text("\n".join(parts))


def _history_excerpt(history: List[dict], limit: int = 6) -> str:
    lines: List[str] = []
    for item in history[-limit:]:
        lines.append(
            f"Step {item['step']}: action={item['action']} reward={item.get('reward', 0.0)} "
            f"terminated={item.get('terminated', False)}"
        )
        lines.append(f"Obs: {_short(item.get('observation', ''), 180)}")
    return "\n".join(lines).strip()


def _task_instruction(task: dict, observation: dict) -> str:
    utterance = str(observation.get("utterance", "") or "").strip()
    fields = _fields_list(observation)
    if not fields:
        return utterance
    fields_text = "; ".join(f"{name}={value}" for name, value in fields)
    return f"{utterance} | fields: {fields_text}"


def _command_step_type(action_name: str) -> str:
    if action_name == "CLICK_ELEMENT":
        return "CLICK"
    if action_name in {"FOCUS_ELEMENT_AND_TYPE_TEXT", "FOCUS_ELEMENT_AND_TYPE_FIELD"}:
        return "TYPE"
    if action_name == "PRESS_KEY":
        return "PRESS_KEY"
    return "GENERAL"


def _candidate_texts(element: dict) -> List[str]:
    values = [
        element.get("text", ""),
        element.get("value", ""),
        element.get("placeholder", ""),
        element.get("title", ""),
        element.get("label", ""),
        element.get("aria_label", ""),
        element.get("classes", ""),
    ]
    return [str(item).strip() for item in values if str(item).strip()]


def _find_ref_by_text(observation: dict, target_text: str) -> int | None:
    target = _normalize_text(target_text)
    if not target:
        return None
    best_contains: int | None = None
    for element in observation.get("dom_elements", []) or []:
        ref = element.get("ref")
        if ref is None:
            continue
        texts = _candidate_texts(element)
        if any(_normalize_text(text) == target for text in texts):
            return int(ref)
        if best_contains is None and any(target in _normalize_text(text) for text in texts):
            best_contains = int(ref)
    return best_contains


def _first_text_input_ref(observation: dict) -> int | None:
    for element in observation.get("dom_elements", []) or []:
        if element.get("ref") is None:
            continue
        if _is_text_input(element):
            return int(element["ref"])
    return None


def _resolve_field_index(value: Any, observation: dict) -> int | None:
    fields = _fields_list(observation)
    if not fields:
        return None
    if isinstance(value, int):
        return value if 0 <= value < len(fields) else None
    text = str(value or "").strip()
    if text.isdigit():
        idx = int(text)
        return idx if 0 <= idx < len(fields) else None
    norm = _normalize_text(text)
    for idx, (name, field_value) in enumerate(fields):
        if _normalize_text(name) == norm or _normalize_text(field_value) == norm:
            return idx
    return None


def _parse_action_response(text: str, observation: dict) -> dict:
    data = _parse_json_block(text)
    action_type = str(data.get("action_type", "") or "").strip().upper()
    alias_map = {
        "CLICK": "CLICK_ELEMENT",
        "CLICK_TEXT": "CLICK_ELEMENT",
        "TYPE": "FOCUS_ELEMENT_AND_TYPE_FIELD",
        "TYPE_FIELD": "FOCUS_ELEMENT_AND_TYPE_FIELD",
        "TYPE_TEXT": "FOCUS_ELEMENT_AND_TYPE_TEXT",
        "PRESS": "PRESS_KEY",
        "KEY": "PRESS_KEY",
        "NOOP": "NONE",
    }
    action_type = alias_map.get(action_type, action_type or "NONE")
    if action_type not in ACTION_NAME_LOOKUP:
        action_type = "NONE"

    ref = None
    raw_ref = data.get("ref")
    if isinstance(raw_ref, int):
        ref = raw_ref
    elif isinstance(raw_ref, str) and raw_ref.strip().isdigit():
        ref = int(raw_ref.strip())
    if ref is None:
        ref = _find_ref_by_text(observation, str(data.get("target_text", "") or ""))
    if ref is None and action_type in {"CLICK_ELEMENT", "FOCUS_ELEMENT_AND_TYPE_TEXT", "FOCUS_ELEMENT_AND_TYPE_FIELD"}:
        ref = _first_text_input_ref(observation) if "TYPE" in action_type else _find_ref_by_text(observation, str(observation.get("utterance", "") or ""))

    field_idx = _resolve_field_index(data.get("field"), observation)
    if field_idx is None and action_type == "FOCUS_ELEMENT_AND_TYPE_FIELD":
        field_idx = 0 if _fields_list(observation) else None

    key_value = str(data.get("key", "<Enter>") or "<Enter>").strip()
    if key_value not in MINIWOB_ALLOWED_KEYS:
        key_value = "<Enter>"

    return {
        "action_type": action_type,
        "ref": ref,
        "field": field_idx,
        "text": str(data.get("text", "") or ""),
        "key": key_value,
    }


class MiniWoBNoSearchMoARunner:
    def __init__(
        self,
        api_key: str | None = None,
        task_model: str = "glm-4-flash",
        skill_model: str | None = None,
        max_steps: int = 15,
        stagnation_limit: int = 4,
        history_window: int = 6,
        render_mode: str | None = None,
    ) -> None:
        if gymnasium is None or miniwob is None or ActionTypes is None or ActionSpaceConfig is None:
            raise RuntimeError("MiniWoB++ dependencies are not available in this environment")
        gymnasium.register_envs(miniwob)
        self.task_client = TimeoutRetryLLMClient(api_key=api_key, model=task_model, timeout_seconds=120, max_retries=3)
        self.skill_client = TimeoutRetryLLMClient(api_key=api_key, model=skill_model or task_model, timeout_seconds=120, max_retries=3)
        self.framework = MoAEvoT2S(self.task_client, skill_client=self.skill_client)
        self.max_steps = max(1, int(max_steps))
        self.stagnation_limit = max(2, int(stagnation_limit))
        self.history_window = max(1, int(history_window))
        self.render_mode = render_mode
        self.action_space_config = ActionSpaceConfig(
            action_types=MINIWOB_ACTION_TYPES,
            allowed_keys=MINIWOB_ALLOWED_KEYS,
            text_max_len=64,
        )

    def load_seed_skills(self, payload: list[dict] | dict) -> None:
        _load_typed_memory_payload(self.framework, payload)

    def _build_query_context(self, task: dict, observation: dict) -> dict:
        instruction = _task_instruction(task, observation)
        return self.framework.skill_library.build_query_context(
            task_id=task["id"],
            task_domain="miniwob",
            task_keywords=self.framework._extract_task_keywords(instruction),
            task_step_types=list(task.get("operation_family", []) or ["GENERAL"]),
            task_family=str(task.get("task_family", "") or task.get("env_name", "")),
            operation_family=list(task.get("operation_family", []) or ["GENERAL"]),
            state_signature=dict(task.get("state_signature", {}) or {}),
            stage="planner",
        )

    def _planner_prompt(self, task: dict, observation: dict, planner_memory: str) -> str:
        pieces = [
            planner_memory.strip(),
            "# Task",
            f"Environment: {task['env_name']}",
            f"Instruction: {observation.get('utterance', '')}",
            f"Task fields:\n{_fields_prompt_block(observation)}",
            f"DOM summary:\n{_elements_prompt_block(observation)}",
            "Return a short local plan focusing on which element to interact with next.",
        ]
        return "\n\n".join(part for part in pieces if part)

    def _executor_prompt(
        self,
        task: dict,
        observation: dict,
        plan: dict,
        executor_memory: str,
        history: List[dict],
    ) -> str:
        lines = [
            executor_memory.strip(),
            "# Task",
            f"Environment: {task['env_name']}",
            f"Instruction: {observation.get('utterance', '')}",
            f"Task fields:\n{_fields_prompt_block(observation)}",
        ]
        if plan.get("subgoals"):
            lines.append("Plan subgoals:\n- " + "\n- ".join(plan["subgoals"]))
        if plan.get("focus_objects"):
            lines.append("Focus objects:\n- " + "\n- ".join(plan["focus_objects"]))
        if plan.get("avoid"):
            lines.append("Avoid:\n- " + "\n- ".join(plan["avoid"]))
        lines.append(f"DOM summary:\n{_elements_prompt_block(observation)}")
        if history:
            lines.append(f"Recent history:\n{_history_excerpt(history, limit=self.history_window)}")
        lines.append("Choose a single next action.")
        return "\n\n".join(item for item in lines if item)

    def _replan_prompt(self, task: dict, observation: dict, history: List[dict], repair_memory: str) -> str:
        lines = [
            repair_memory.strip(),
            "# Task",
            f"Environment: {task['env_name']}",
            f"Instruction: {observation.get('utterance', '')}",
            f"Task fields:\n{_fields_prompt_block(observation)}",
            f"DOM summary:\n{_elements_prompt_block(observation)}",
            f"Recent history:\n{_history_excerpt(history, limit=self.history_window)}",
            "The agent is stuck. Revise the plan to break the loop.",
        ]
        return "\n\n".join(item for item in lines if item)

    def _build_env(self, env_id: str):
        return gymnasium.make(
            env_id,
            render_mode=self.render_mode,
            action_space_config=self.action_space_config,
        )

    def _create_env_action(self, env, action_spec: dict, observation: dict) -> tuple[dict, str]:
        action_name = action_spec["action_type"]
        enum_value = ACTION_NAME_LOOKUP.get(action_name, ActionTypes.NONE)
        if action_name == "CLICK_ELEMENT" and action_spec["ref"] is not None:
            return env.unwrapped.create_action(enum_value, ref=int(action_spec["ref"])), action_name
        if action_name == "FOCUS_ELEMENT_AND_TYPE_FIELD" and action_spec["ref"] is not None and action_spec["field"] is not None:
            return env.unwrapped.create_action(enum_value, ref=int(action_spec["ref"]), field=int(action_spec["field"])), action_name
        if action_name == "FOCUS_ELEMENT_AND_TYPE_TEXT" and action_spec["ref"] is not None and action_spec["text"]:
            return env.unwrapped.create_action(enum_value, ref=int(action_spec["ref"]), text=str(action_spec["text"])), action_name
        if action_name == "PRESS_KEY":
            key_idx = MINIWOB_ALLOWED_KEYS.index(action_spec["key"])
            return env.unwrapped.create_action(enum_value, key=key_idx), action_name
        if action_name == "FOCUS_ELEMENT_AND_TYPE_FIELD" and _fields_list(observation):
            ref = _first_text_input_ref(observation)
            if ref is not None:
                return env.unwrapped.create_action(enum_value, ref=ref, field=0), action_name
        return env.unwrapped.create_action(ActionTypes.NONE), "NONE"

    def _run_episode(self, env, task: dict) -> Trajectory:
        used_memory_by_role: Dict[str, List[str]] = {"planner": [], "executor": [], "repair": []}
        used_memory_ids: List[str] = []
        trajectory_log: List[Dict[str, Any]] = []
        history: List[dict] = []
        action_step_types: List[str] = []

        observation, info = env.reset(seed=int(task["seed"]))
        query_ctx = self._build_query_context(task, observation)
        planner_ctx = self.framework.skill_library.build_planner_context(query_ctx)
        planner_memory = render_planner_memory(planner_ctx)
        planner_ids = _collect_memory_ids_from_context(planner_ctx)
        used_memory_by_role["planner"] = planner_ids
        used_memory_ids.extend(planner_ids)

        plan_prompt = self._planner_prompt(task, observation, planner_memory)
        plan_raw, _ = self.task_client.call(PLAN_SYSTEM, plan_prompt, max_tokens=512, temperature=0.3)
        plan = _parse_plan(plan_raw)

        task_input = _task_instruction(task, observation)
        trajectory_log.append({"role": "user", "content": f"Task: {task_input}"})
        trajectory_log.append({"role": "assistant", "content": f"Plan: {json.dumps(plan, ensure_ascii=False)}"})

        stagnation = 0
        prev_signature = _observation_signature(observation)
        best_reward = 0.0
        terminated = False
        truncated = False
        final_reward = 0.0

        for step_idx in range(1, self.max_steps + 1):
            if terminated or truncated:
                break

            exec_ctx = self.framework.skill_library.build_executor_context(
                query_ctx,
                current_subgoal="; ".join(plan.get("subgoals", [])[:3]),
            )
            exec_memory = render_executor_memory(exec_ctx)
            executor_ids = _collect_memory_ids_from_context(exec_ctx)
            for mid in executor_ids:
                if mid not in used_memory_by_role["executor"]:
                    used_memory_by_role["executor"].append(mid)
                used_memory_ids.append(mid)

            action_prompt = self._executor_prompt(
                task=task,
                observation=observation,
                plan=plan,
                executor_memory=exec_memory,
                history=history,
            )
            action_raw, _ = self.task_client.call(ACTION_SYSTEM, action_prompt, max_tokens=256, temperature=0.2)
            action_spec = _parse_action_response(action_raw, observation)
            env_action, action_name = self._create_env_action(env, action_spec, observation)

            next_observation, reward, terminated, truncated, info = env.step(env_action)
            reward = float(reward or 0.0)
            history.append(
                {
                    "step": step_idx,
                    "action": action_name,
                    "action_spec": action_spec,
                    "observation": str(next_observation.get("utterance", "") or ""),
                    "reward": reward,
                    "terminated": bool(terminated),
                    "truncated": bool(truncated),
                }
            )
            action_step_types.append(_command_step_type(action_name))
            trajectory_log.append(
                {
                    "role": "assistant",
                    "content": (
                        f"Step {step_idx}\n"
                        f"Action: {json.dumps(action_spec, ensure_ascii=False)}\n"
                        f"Reward: {reward}\n"
                        f"Terminated: {terminated}\n"
                        f"Truncated: {truncated}\n"
                        f"Observation: {_task_instruction(task, next_observation)}"
                    ),
                }
            )

            state_key = _observation_signature(next_observation)
            progressed = reward > best_reward or state_key != prev_signature
            stagnation = 0 if progressed else stagnation + 1
            best_reward = max(best_reward, reward)
            prev_signature = state_key
            observation = next_observation
            final_reward = reward

            if terminated or truncated:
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
                replan_prompt = self._replan_prompt(task, observation, history, repair_memory)
                repair_raw, _ = self.skill_client.call(REPLAN_SYSTEM, replan_prompt, max_tokens=384, temperature=0.2)
                repaired_plan = _parse_plan(repair_raw)
                if repaired_plan.get("subgoals") or repaired_plan.get("focus_objects") or repaired_plan.get("avoid"):
                    plan = repaired_plan
                    trajectory_log.append({"role": "assistant", "content": f"Replan: {json.dumps(plan, ensure_ascii=False)}"})
                stagnation = 0

        success = bool(terminated and final_reward > 0.0)
        final_answer = json.dumps(
            {
                "success": success,
                "reward": final_reward,
                "steps": len(history),
                "instruction": task_input,
                "env_name": task["env_name"],
            },
            ensure_ascii=False,
        )
        traj = Trajectory(
            task_id=task["id"],
            domain="miniwob",
            task_input=task_input,
            trajectory=trajectory_log,
            success=success,
            error=None if success else ("terminated_without_reward" if terminated else "max_steps_reached"),
            final_answer=final_answer,
            step_types=list(dict.fromkeys(action_step_types)) or list(task.get("operation_family", []) or ["GENERAL"]),
            task_family=str(task.get("task_family", "") or task.get("env_name", "")),
            operation_family=list(task.get("operation_family", []) or []),
            state_signature=dict(task.get("state_signature", {}) or {}),
            used_memory_ids=list(dict.fromkeys(used_memory_ids)),
            used_memory_by_role=used_memory_by_role,
        )
        setattr(
            traj,
            "verifier_meta",
            {
                "mode": "miniwob_env",
                "passed": success,
                "score": final_reward * 100.0,
                "reward": final_reward,
                "steps": len(history),
                "terminated": bool(terminated),
                "truncated": bool(truncated),
                "env_name": task.get("env_name", ""),
                "seed": task.get("seed", 0),
            },
        )
        for memory_id in traj.used_memory_ids:
            self.framework.skill_library.promote(memory_id, success=success)
        return traj

    def _build_round_result(self, round_num: int, tasks: list[dict], trajectories: list[Trajectory], patch_count: int) -> dict:
        success_count = sum(1 for item in trajectories if item.success)
        env_stats: Dict[str, Dict[str, float]] = {}
        task_map = {task["id"]: task for task in tasks}
        for traj in trajectories:
            env_name = str(task_map.get(traj.task_id, {}).get("env_name", "unknown"))
            stats = env_stats.setdefault(env_name, {"tasks": 0, "success": 0})
            stats["tasks"] += 1
            stats["success"] += 1 if traj.success else 0
        for item in env_stats.values():
            item["success_rate"] = item["success"] / item["tasks"] if item["tasks"] else 0.0
        return {
            "round": round_num,
            "tasks": len(tasks),
            "success": success_count,
            "success_rate": success_count / len(tasks) if tasks else 0.0,
            "patches": patch_count,
            "env_stats": env_stats,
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

    def run_round(
        self,
        tasks: list[dict],
        round_num: int,
        checkpoint_path: Path | None = None,
        persisted_results: dict | None = None,
        resume_state: dict | None = None,
    ) -> dict:
        print(f"\n{'=' * 60}")
        print(f"MiniWoB++ No-Search Round {round_num}")
        print(f"{'=' * 60}")

        trajectories: List[Trajectory] = []
        patches: List[MemoryCandidateRecord] = []
        if resume_state:
            trajectories = [_deserialize_trajectory(item) for item in resume_state.get("trajectories", [])]
            patches = [_deserialize_patch(item) for item in resume_state.get("pending_patches", [])]
            print(f"[Resume] round={round_num} restored_tasks={len(trajectories)}")

        completed_ids = {traj.task_id for traj in trajectories}
        grouped = group_tasks_by_env(tasks)

        for env_name, env_tasks in grouped.items():
            env = self._build_env(env_tasks[0]["env_id"])
            try:
                for task in env_tasks:
                    if task["id"] in completed_ids:
                        continue
                    order_idx = len(trajectories) + 1
                    print(f"  [Task {order_idx}/{len(tasks)}] START {task['id']}")
                    try:
                        traj = self._run_episode(env, task)
                    except Exception as exc:  # noqa: BLE001
                        traj = Trajectory(
                            task_id=task["id"],
                            domain="miniwob",
                            task_input=task["id"],
                            trajectory=[],
                            success=False,
                            error=str(exc),
                            final_answer="",
                            step_types=list(task.get("operation_family", []) or ["GENERAL"]),
                            task_family=str(task.get("task_family", "") or task.get("env_name", "")),
                            operation_family=list(task.get("operation_family", []) or []),
                            state_signature=dict(task.get("state_signature", {}) or {}),
                            used_memory_ids=[],
                            used_memory_by_role={},
                        )
                        setattr(
                            traj,
                            "verifier_meta",
                            {
                                "mode": "miniwob_env",
                                "passed": False,
                                "score": 0.0,
                                "reward": 0.0,
                                "steps": 0,
                                "terminated": False,
                                "truncated": False,
                                "env_name": task.get("env_name", ""),
                                "seed": task.get("seed", 0),
                                "exception": str(exc),
                            },
                        )
                    trajectories.append(traj)
                    completed_ids.add(task["id"])
                    print(
                        f"  [Task {len(trajectories)}/{len(tasks)}] END {task['id']} "
                        f"success={traj.success} reward={getattr(traj, 'verifier_meta', {}).get('reward', 0.0):.3f}"
                    )

                    if checkpoint_path is not None:
                        checkpoint_payload = {
                            "results": persisted_results or {"rounds": []},
                            "current_round": {
                                "round": round_num,
                                "next_task_index": len(trajectories),
                                "trajectories": [_serialize_trajectory(item) for item in trajectories],
                                "pending_patches": [_serialize_patch(item) for item in patches],
                                "typed_memory_detail": self.framework.skill_library.memory_items(),
                                "skill_library_stats": self.framework.skill_library.get_stats(),
                            },
                        }
                        _write_json_atomic(checkpoint_path, checkpoint_payload)
            finally:
                env.close()

        for traj in trajectories:
            analyst_type = "success" if traj.success else "error"
            patches.extend(self.framework._extract_patches_from_trajectory_moa(traj, analyst_type))

        if patches:
            self.framework._consolidate_patches(patches)
        self.framework.skill_library.decay_all()

        result = self._build_round_result(round_num, tasks, trajectories, patch_count=len(patches))
        if checkpoint_path is not None:
            _write_json_atomic(checkpoint_path, {"results": persisted_results or {"rounds": []}, "current_round": None})
        return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Run MiniWoB++ no-search tasks with MoA-style skill induction.")
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--max-steps", type=int, default=15)
    parser.add_argument("--stagnation-limit", type=int, default=4)
    parser.add_argument("--history-window", type=int, default=6)
    parser.add_argument("--task-model", default="glm-4-flash")
    parser.add_argument("--skill-model", default="")
    parser.add_argument("--api-key", default=os.environ.get("BIGMODEL_CODING_PAAS_API_KEY", ""))
    parser.add_argument("--output-json", default="")
    parser.add_argument("--checkpoint-json", default="")
    parser.add_argument("--seed-skills-json", default="")
    parser.add_argument("--env-names", default="")
    parser.add_argument("--seeds-per-env", type=int, default=16)
    parser.add_argument("--seed-start", type=int, default=0)
    parser.add_argument("--limit", type=int, default=200)
    parser.add_argument("--render-mode", default="")
    args = parser.parse_args()

    runner = MiniWoBNoSearchMoARunner(
        api_key=args.api_key or None,
        task_model=args.task_model,
        skill_model=args.skill_model or None,
        max_steps=args.max_steps,
        stagnation_limit=args.stagnation_limit,
        history_window=args.history_window,
        render_mode=args.render_mode or None,
    )

    if args.seed_skills_json:
        seed_path = Path(args.seed_skills_json)
        if seed_path.exists():
            runner.load_seed_skills(json.loads(seed_path.read_text(encoding="utf-8")))

    tasks = build_nosearch_tasks(
        env_names=parse_env_names(args.env_names) if args.env_names else None,
        seeds_per_env=args.seeds_per_env,
        seed_start=args.seed_start,
        limit=args.limit,
    )
    output_path = Path(args.output_json) if args.output_json else (
        THIS_DIR.parent / "assets" / "output" / "miniwob" / f"miniwob_nosearch_eval_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    checkpoint_path = Path(args.checkpoint_json) if args.checkpoint_json else output_path.with_suffix(output_path.suffix + ".checkpoint.json")

    run_config = {
        "benchmark": "MiniWoB++",
        "subset": "nosearch",
        "rounds": args.rounds,
        "max_steps": args.max_steps,
        "stagnation_limit": args.stagnation_limit,
        "history_window": args.history_window,
        "task_model": args.task_model,
        "skill_model": args.skill_model or args.task_model,
        "env_names": sorted({task["env_name"] for task in tasks}),
        "task_count": len(tasks),
        "seeds_per_env": args.seeds_per_env,
        "seed_start": args.seed_start,
    }
    results = {
        "benchmark": "MiniWoB++",
        "subset": "nosearch",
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
