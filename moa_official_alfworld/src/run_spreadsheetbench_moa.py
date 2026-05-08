#!/usr/bin/env python3
"""
Run MOA_Evo on SpreadsheetBench-Verified.

This is a minimal execution loop:
- load SpreadsheetBench tasks
- generate a Python openpyxl edit script with MoA
- apply it to a copy of init.xlsx
- verify against golden.xlsx
- distill plan/repair memories into the shared library
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from collections import defaultdict
from dataclasses import asdict
from datetime import date, datetime, time, timedelta
from pathlib import Path

from openpyxl import load_workbook

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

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
from spreadsheetbench_loader import SpreadsheetBenchLoader
from spreadsheetbench_verifier import verify_spreadsheet_task
from memory.schema import FAILURE_SIGNATURES, infer_failure_signature


def _json_safe(value):
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, (datetime, date, time)):
        return value.isoformat()
    if isinstance(value, timedelta):
        return value.total_seconds()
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
    data["repaired_from_failure"] = getattr(traj, "repaired_from_failure", False)
    data["used_memory_ids"] = getattr(traj, "used_memory_ids", [])
    data["used_memory_by_role"] = getattr(traj, "used_memory_by_role", {})
    data["regressed_from_prior_success"] = getattr(traj, "regressed_from_prior_success", False)
    data["prior_success_round"] = getattr(traj, "prior_success_round", None)
    data["prior_success_excerpt"] = getattr(traj, "prior_success_excerpt", "")
    return data


def _deserialize_trajectory(data: dict) -> Trajectory:
    traj = Trajectory(
        task_id=data["task_id"],
        domain=data.get("domain", "spreadsheet"),
        task_input=data.get("task_input", ""),
        trajectory=data.get("trajectory", []),
        success=bool(data.get("success", False)),
        error=data.get("error"),
        final_answer=data.get("final_answer"),
        step_types=data.get("step_types", []),
        used_memory_ids=data.get("used_memory_ids", []) or [],
        used_memory_by_role=data.get("used_memory_by_role", {}) or {},
    )
    setattr(traj, "verifier_meta", data.get("verifier_meta"))
    if data.get("repaired_from_failure"):
        setattr(traj, "repaired_from_failure", True)
    if data.get("regressed_from_prior_success"):
        setattr(traj, "regressed_from_prior_success", True)
    if data.get("prior_success_round") is not None:
        setattr(traj, "prior_success_round", data.get("prior_success_round"))
    if data.get("prior_success_excerpt"):
        setattr(traj, "prior_success_excerpt", data.get("prior_success_excerpt"))
    return traj


def _serialize_patch(patch: MemoryCandidateRecord) -> dict:
    return asdict(patch)


def _deserialize_patch(data: dict) -> MemoryCandidateRecord:
    return MemoryCandidateRecord(**data)


def _build_prior_success_cache(results: dict) -> dict[str, dict]:
    cache: dict[str, dict] = {}
    for round_result in results.get("rounds", []):
        round_num = int(round_result.get("round", 0))
        for item in round_result.get("task_results", []):
            if not item.get("success"):
                continue
            final_answer = item.get("final_answer") or ""
            cache[str(item["task_id"])] = {
                "round": round_num,
                "excerpt": "\n".join((final_answer or "").splitlines()[:20]).strip(),
            }
    return cache


def _memory_id(obj: object) -> str:
    return getattr(obj, "memory_id", "") or getattr(obj, "skill_id", "")


def _extend_memory_ids(dest: list[str], *obj_groups: object) -> None:
    for group in obj_groups:
        if group is None:
            continue
        if isinstance(group, list):
            for item in group:
                mid = _memory_id(item)
                if mid:
                    dest.append(mid)
            continue
        if isinstance(group, dict):
            for items in group.values():
                if isinstance(items, list):
                    for item in items:
                        mid = _memory_id(item)
                        if mid:
                            dest.append(mid)
            continue
        mid = _memory_id(group)
        if mid:
            dest.append(mid)


SPREADSHEET_SCRIPT_CONTRACT = """# Output Contract
Return ONLY one fenced python code block.
The script must use openpyxl and edit the workbook passed as sys.argv[1] in place.
Do not explain.
Do not return markdown outside the single python block.
The script must save the workbook back to the same path.
The script must import sys.
The script must be defensive around missing cells, missing colors, and empty matches.
"""

SPREADSHEET_PLAN_CONTRACT = """# Output Contract
Return ONLY one fenced json code block.
The JSON must have this shape:
{
  "task_type": "spreadsheet_edit",
  "row_index_sensitive": true,
  "relevant_sheets": ["SheetA"],
  "lookup_steps": [
    {
      "order": 1,
      "sheet": "SheetA",
      "operation": "scan|find|match|read|filter|walk_up|walk_down",
      "range_hint": "P:P",
      "condition": "what to find",
      "output_var": "marker_row"
    }
  ],
  "write_steps": [
    {
      "order": 1,
      "sheet": "SheetB",
      "target_cell": "F4",
      "value_expr": "value or variable name"
    }
  ],
  "invariants": ["..."],
  "self_check": ["..."]
}
Do not include prose outside the JSON block.
If row positions matter, row_index_sensitive must be true and lookup_steps must preserve row numbers explicitly.
Do NOT leak the final answer or expected verifier value into the plan.
Do NOT hardcode result literals in write_steps.value_expr when the value must be computed from workbook data.
write_steps.value_expr must refer to variables or workbook-derived expressions, not a guessed final constant.
"""

SPREADSHEET_EXECUTOR_SYSTEM = """You are writing a Python openpyxl workbook-edit script from a structured plan.
Follow the plan exactly.
Do not invent alternative logic if the plan already specifies lookup order.
If row_index_sensitive is true, preserve explicit row indices and do not use values_only iteration for the step that needs row positions.
Do not collapse multiple planned steps into one shortcut algorithm.
Implement each lookup_step and write_step explicitly in code using named intermediate variables that mirror the plan output_var fields.
Do not hardcode final answers or derive constants from verifier expectations.
Return ONLY one fenced python code block."""

PLAN_REPAIR_SYSTEM = """You are repairing a structured spreadsheet-edit plan after verifier failure.
Revise the plan, not the script.
Keep the same JSON schema.
If diagnosis says the previous attempt lost row positions, make row-index-preserving lookup explicit.
If a repair template exists, treat it as an ordered structural requirement.
Return ONLY one fenced json code block."""


def _extract_python_block(text: str) -> str:
    match = re.search(r"```python\s*([\s\S]*?)```", text or "", re.IGNORECASE)
    if match:
        return match.group(1).strip()
    match = re.search(r"```\s*([\s\S]*?)```", text or "", re.IGNORECASE)
    if match:
        return match.group(1).strip()
    return ""


def _extract_json_block(text: str) -> str:
    match = re.search(r"```json\s*([\s\S]*?)```", text or "", re.IGNORECASE)
    if match:
        return match.group(1).strip()
    match = re.search(r"```\s*([\s\S]*?)```", text or "", re.IGNORECASE)
    if match:
        candidate = match.group(1).strip()
        if candidate.startswith("{") and candidate.endswith("}"):
            return candidate
    stripped = (text or "").strip()
    if stripped.startswith("{") and stripped.endswith("}"):
        return stripped
    return ""


def _parse_plan(text: str) -> dict | None:
    raw = _extract_json_block(text)
    if not raw:
        return None
    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        return None
    if not isinstance(data, dict):
        return None
    if not isinstance(data.get("lookup_steps", []), list):
        return None
    if not isinstance(data.get("write_steps", []), list):
        return None
    data.setdefault("task_type", "spreadsheet_edit")
    data.setdefault("row_index_sensitive", False)
    data.setdefault("relevant_sheets", [])
    data.setdefault("invariants", [])
    data.setdefault("self_check", [])
    if _plan_leaks_answer(data):
        return None
    return data


def _plan_leaks_answer(plan: dict) -> bool:
    for step in plan.get("write_steps", []):
        if not isinstance(step, dict):
            continue
        value_expr = str(step.get("value_expr", "")).strip()
        if not value_expr:
            continue
        lowered = value_expr.lower()
        # Reject obvious answer leakage or verifier-target leakage.
        if re.fullmatch(r"[-+]?\d+(\.\d+)?", value_expr):
            return True
        if any(token in lowered for token in ["expected", "golden", "ground truth", "answer is"]):
            return True
    return False


def _preview_cells(path: str, sheet_name: str, max_rows: int = 8, max_cols: int = 6) -> list[list[object]]:
    wb = load_workbook(path, data_only=False)
    ws = wb[sheet_name]
    rows = []
    for row in ws.iter_rows(min_row=1, max_row=max_rows, min_col=1, max_col=max_cols):
        rows.append([cell.value for cell in row])
    return rows


def _build_workbook_schema(path: str, max_rows: int = 8, max_cols: int = 8) -> dict:
    wb = load_workbook(path, data_only=False)
    sheets = []
    for name in wb.sheetnames:
        ws = wb[name]
        preview = []
        for row in ws.iter_rows(min_row=1, max_row=min(max_rows, ws.max_row), min_col=1, max_col=min(max_cols, ws.max_column)):
            preview.append([_json_safe(cell.value) for cell in row])
        sheets.append(
            {
                "name": name,
                "max_row": ws.max_row,
                "max_col": ws.max_column,
                "preview": preview,
            }
        )
    return {"sheet_names": wb.sheetnames, "sheets": sheets}


def _plan_respects_schema(plan: dict, schema: dict) -> bool:
    valid = set(schema.get("sheet_names", []))
    if not valid:
        return True
    for sheet in plan.get("relevant_sheets", []):
        if sheet not in valid:
            return False
    for step in plan.get("lookup_steps", []):
        if isinstance(step, dict) and step.get("sheet") not in valid:
            return False
    for step in plan.get("write_steps", []):
        if isinstance(step, dict) and step.get("sheet") not in valid:
            return False
    return True


def _lint_script_against_plan(script_text: str, plan: dict | None, schema: dict) -> list[str]:
    violations: list[str] = []
    if not script_text:
        return ["missing python script"]

    valid_sheets = set(schema.get("sheet_names", []))
    for sheet in re.findall(r"\[['\"]([^'\"]+)['\"]\]", script_text):
        if sheet and sheet not in valid_sheets and len(valid_sheets) > 0:
            violations.append(f"references unknown sheet name: {sheet}")

    if plan and plan.get("row_index_sensitive"):
        if "values_only=True" in script_text and ".row" not in script_text and "enumerate(" not in script_text:
            violations.append("row-index-sensitive task uses values_only iteration without preserving row indices")
        if re.search(r"target_row\s*=\s*row\[0\]", script_text):
            violations.append("uses matched cell value as row index")
        if "reversed(ws_" in script_text and "iter_rows" in script_text and "values_only=True" in script_text:
            violations.append("uses reversed whole-column values_only scan for row-sensitive lookup")

    return violations


def _build_task_prompt(task: dict) -> str:
    schema = _build_workbook_schema(task["init_xlsx"], max_rows=8, max_cols=6)
    previews = [{"sheet": item["name"], "preview": item["preview"]} for item in schema["sheets"][:2]]
    sheet_dims = [f"{item['name']}: {item['max_row']}x{item['max_col']}" for item in schema["sheets"]]

    lines = [
        "# Spreadsheet Task",
        f"Task ID: {task['id']}",
        f"Instruction Type: {task.get('instruction_type', '')}",
        f"Instruction: {task['instruction']}",
        f"Answer Sheet: {task['answer_sheet']}",
        f"Answer Position: {task['answer_position']}",
        f"Data Position: {task.get('data_position', '')}",
        "",
        "# Workbook Schema",
        json.dumps(_json_safe({"sheet_names": schema["sheet_names"]}), ensure_ascii=False),
        "",
        "# Workbook Sheets",
        *sheet_dims[:8],
        "",
        "# Workbook Preview",
        json.dumps(_json_safe(previews), ensure_ascii=False),
        "",
        "# Execution Requirements",
        "- Use only openpyxl and Python stdlib.",
        "- Read workbook path from sys.argv[1].",
        "- Modify the workbook in place and save it back to the same path.",
        "- Do not create a new workbook.",
        "- Prefer the smallest edit that satisfies the instruction.",
        "- You may only reference real sheet names that appear in the workbook schema.",
    ]
    return "\n".join(lines)


def _build_planner_memory_fragment(planner_ctx: dict) -> str:
    return render_planner_memory(planner_ctx)


def _build_planner_constraints(planner_ctx: dict, schema: dict) -> dict:
    constraints: dict = {
        "allowed_sheet_names": list(schema.get("sheet_names", [])),
        "require_schema_grounding": True,
        "forbidden_sheet_names": ["Sheet1", "Sheet2", "SheetA", "SheetB"],
        "require_explicit_row_index_when_row_sensitive": False,
        "applicability_checks": [],
        "required_lookup_order": [],
        "required_intermediate_variables": [],
        "forbidden_patterns": [],
        "diagnostic_focus": [],
    }

    for template in planner_ctx.get("active_plan_templates", []):
        constraints["diagnostic_focus"].extend(template.required_checks[:3])
        constraints["forbidden_patterns"].extend(template.anti_goals[:3])

    for skill in planner_ctx.get("active_procedural_skills", []):
        skill_text = " ".join(
            skill.preconditions
            + skill.applicability_checks
            + skill.procedure_steps
            + skill.required_lookup_order
            + skill.required_variables
            + skill.invariants
            + skill.forbidden_patterns
        ).lower()
        constraints["applicability_checks"].extend(skill.applicability_checks[:4])
        constraints["required_lookup_order"].extend(skill.required_lookup_order[:4])
        constraints["required_intermediate_variables"].extend(skill.required_variables[:6])
        constraints["forbidden_patterns"].extend(skill.forbidden_patterns[:6])
        constraints["diagnostic_focus"].extend(skill.postchecks[:3])
        if any(token in skill_text for token in ["row", "upward", "nearest", "same row", "marker"]):
            constraints["require_explicit_row_index_when_row_sensitive"] = True
        if "scan" in skill_text and "up" in skill_text:
            constraints["required_lookup_order"].append("find marker row before upward nearest-match scan")

    for guard in planner_ctx.get("active_failure_guards", []):
        repair_text = " ".join([guard.anti_pattern, guard.constraint, guard.rationale]).lower()
        constraints["diagnostic_focus"].append(guard.constraint)
        constraints["forbidden_patterns"].append(guard.constraint)
        if any(token in repair_text for token in ["row index", "row indices", "same row", "marker row", "nearest", "upward"]):
            constraints["require_explicit_row_index_when_row_sensitive"] = True
        if "values_only" in repair_text:
            constraints["forbidden_patterns"].append("using values_only iteration in row-sensitive lookup steps")
        if any(token in repair_text for token in ["sheeta", "sheetb"]):
            constraints["forbidden_patterns"].append("using placeholder sheet names instead of real sheet names from schema")
        if any(token in repair_text for token in ["find marker row", "scan upward", "same row"]):
            constraints["required_lookup_order"].extend(
                [
                    "find marker row in the trigger column first",
                    "scan upward from the marker row for the nearest qualifying match",
                    "read the final value from the same row as the qualifying match",
                ]
            )

    constraints["required_lookup_order"] = list(dict.fromkeys(constraints["required_lookup_order"]))
    constraints["required_intermediate_variables"] = list(dict.fromkeys(constraints["required_intermediate_variables"]))
    constraints["applicability_checks"] = list(dict.fromkeys(constraints["applicability_checks"]))
    constraints["forbidden_patterns"] = list(dict.fromkeys(constraints["forbidden_patterns"]))
    constraints["diagnostic_focus"] = list(dict.fromkeys(constraints["diagnostic_focus"]))
    return constraints


def _build_plan_prompt(task_input: str) -> str:
    return "\n".join(
        [
            SPREADSHEET_PLAN_CONTRACT,
            "",
            "# Planning Instructions",
            "- First identify the lookup chain and all intermediate variables.",
            "- Use explicit row/column preserving operations when later steps depend on row alignment.",
            "- Prefer the minimal plan needed to compute the target cells.",
            "- Only use sheet names that appear in the workbook schema.",
            "",
            task_input,
        ]
    )


def _build_plan_prompt_with_constraints(task_input: str, constraints: dict) -> str:
    return "\n".join(
        [
            SPREADSHEET_PLAN_CONTRACT,
            "",
            "# Planning Instructions",
            "- First identify the lookup chain and all intermediate variables.",
            "- Use explicit row/column preserving operations when later steps depend on row alignment.",
            "- Prefer the minimal plan needed to compute the target cells.",
            "- Only use sheet names that appear in the workbook schema.",
            "- Treat the planning constraints below as hard requirements.",
            "- If a required lookup order is provided, encode that order directly in lookup_steps.",
            "- If required intermediate variables are provided, preserve them exactly in lookup_steps.output_var.",
            "- If a forbidden pattern appears in your draft plan, revise the plan before returning it.",
            "",
            "# Planning Constraints",
            f"```json\n{json.dumps(constraints, ensure_ascii=False, indent=2)}\n```",
            "",
            task_input,
        ]
    )


def _build_executor_prompt(task_input: str, plan: dict) -> str:
    return _build_executor_prompt_with_context(task_input, plan, {})


def _build_executor_prompt_with_context(task_input: str, plan: dict, executor_ctx: dict) -> str:
    return "\n".join(
        [
            SPREADSHEET_SCRIPT_CONTRACT,
            "",
            render_executor_memory(executor_ctx).strip(),
            "",
            "# Structured Plan",
            f"```json\n{json.dumps(plan, ensure_ascii=False, indent=2)}\n```",
            "",
            "# Execution Rules",
            "- Implement the plan exactly.",
            "- Implement lookup_steps in the listed order, one by one.",
            "- Preserve each step's output_var as an explicit Python variable before moving to the next step.",
            "- Do not replace the planned multi-step procedure with a shorter custom algorithm.",
            "- Do not replace explicit row-index traversal with values_only iteration when row positions matter.",
            "- Only use sheet names that appear in the workbook schema from the task prompt.",
            "- write_steps.value_expr must be computed from prior variables or workbook reads, not guessed constants.",
            "- Write only the final script.",
            "",
            task_input,
        ]
    )


def _build_executor_prompt_with_diagnoses(task_input: str, plan: dict, diagnoses: list[object]) -> str:
    guards = []
    for diag in diagnoses:
        failure_signal = getattr(diag, "failure_signal", "") or getattr(diag, "failure_signature", "")
        wrong_assumption = getattr(diag, "wrong_assumption", "") or getattr(diag, "postmortem", "")
        missing_fix = getattr(diag, "missing_fix", "") or getattr(diag, "postmortem", "")
        if failure_signal or wrong_assumption or missing_fix:
            guards.append(
                type(
                    "CompatGuard",
                    (),
                    {
                        "anti_pattern": wrong_assumption or failure_signal,
                        "constraint": missing_fix or failure_signal,
                    },
                )()
            )
    executor_ctx = {
        "current_subgoal": "",
        "primary_procedure": None,
        "supporting_procedures": [],
        "step_invariants": [],
        "layered_guards": {
            "api_correctness": guards,
            "data_boundary": [],
            "task_logic": [],
        },
        "required_postchecks": [],
    }
    return _build_executor_prompt_with_context(task_input, plan, executor_ctx)


def _execute_script_on_copy(task: dict, script_text: str) -> tuple[str, dict]:
    with tempfile.TemporaryDirectory(prefix=f"sheet_{task['id']}_") as tmpdir:
        tmpdir_path = Path(tmpdir)
        candidate_xlsx = tmpdir_path / "candidate.xlsx"
        shutil.copy(task["init_xlsx"], candidate_xlsx)
        script_path = tmpdir_path / "edit.py"
        script_path.write_text(script_text, encoding="utf-8")
        try:
            proc = subprocess.run(
                ["python3", str(script_path), str(candidate_xlsx)],
                capture_output=True,
                text=True,
                timeout=120,
            )
        except subprocess.TimeoutExpired as exc:
            return str(candidate_xlsx), {
                "error": "script_timeout",
                "returncode": None,
                "stdout": (exc.stdout or "")[-1000:],
                "stderr": (exc.stderr or "")[-1000:],
                "notes": "Script execution timed out after 120 seconds.",
            }
        meta = {
            "returncode": proc.returncode,
            "stdout": proc.stdout[-1000:],
            "stderr": proc.stderr[-1000:],
        }
        if proc.returncode != 0:
            return str(candidate_xlsx), {"error": "script_runtime_error", **meta}
        try:
            verify = verify_spreadsheet_task(task, str(candidate_xlsx))
        except Exception as exc:
            return str(candidate_xlsx), {
                "error": "verifier_exception",
                "notes": f"{type(exc).__name__}: {exc}",
                **meta,
            }
        return str(candidate_xlsx), {
            "success": verify.success,
            "score": verify.score,
            "matched_cells": verify.matched_cells,
            "total_cells": verify.total_cells,
            "notes": verify.notes,
            **meta,
        }


def _repair_plan_with_feedback(
    framework: MoAEvoT2S,
    task_input: str,
    current_plan: dict,
    draft_script: str,
    verifier_meta: dict,
    repair_ctx: dict,
) -> dict | None:
    repair_context = "\n".join(
        [
            render_repair_memory(repair_ctx).strip(),
            "",
            task_input,
            "",
            "# Current Plan",
            f"```json\n{json.dumps(current_plan, ensure_ascii=False, indent=2)}\n```",
            "",
            "# Current Script",
            f"```python\n{draft_script}\n```",
            "",
            "# Failure Feedback",
            json.dumps(verifier_meta, ensure_ascii=False),
        ]
    )
    response, _ = framework.skill_client.call(
        PLAN_REPAIR_SYSTEM + "\n\n" + SPREADSHEET_PLAN_CONTRACT,
        repair_context,
        max_tokens=framework.config["repair_max_tokens"],
        temperature=0.2,
    )
    return _parse_plan(response or "")


def _repair_script_with_feedback(
    framework: MoAEvoT2S,
    task_input: str,
    plan: dict,
    current_script: str,
    verifier_meta: dict,
    repair_ctx: dict,
) -> str:
    repair_context = "\n".join(
        [
            render_repair_memory(repair_ctx).strip(),
            "",
            _build_executor_prompt(task_input, plan),
            "",
            "# Failure Feedback",
            json.dumps(verifier_meta, ensure_ascii=False),
        ]
    )
    response, _ = framework.skill_client.call(
        SPREADSHEET_EXECUTOR_SYSTEM + "\n\n" + SPREADSHEET_SCRIPT_CONTRACT,
        repair_context,
        max_tokens=framework.config["repair_max_tokens"],
        temperature=0.2,
    )
    return response or ""


def _repair_script_with_lint_feedback(
    framework: MoAEvoT2S,
    task_input: str,
    plan: dict,
    current_script: str,
    lint_violations: list[str],
    repair_ctx: dict,
) -> str:
    verifier_meta = {
        "error": "static_plan_lint_failed",
        "notes": lint_violations,
    }
    return _repair_script_with_feedback(
        framework,
        task_input,
        plan,
        current_script,
        verifier_meta,
        repair_ctx,
    )


def _infer_task_family(task: dict) -> str:
    text = f"{task.get('instruction_type', '')} {task.get('instruction', '')}".lower()
    if "sort" in text:
        return "sort"
    if "filter" in text:
        return "filter"
    if any(token in text for token in ["formula", "fill", "reference"]):
        return "formula_fill"
    if any(token in text for token in ["format", "color", "font"]):
        return "format"
    if any(token in text for token in ["pivot", "group", "aggregate", "sum", "average"]):
        return "aggregation"
    return "spreadsheet_edit"


def _infer_operation_family(task: dict) -> list[str]:
    text = f"{task.get('instruction_type', '')} {task.get('instruction', '')}".lower()
    ops = []
    for token in ["sort", "filter", "lookup", "match", "read", "write", "formula", "format", "aggregate"]:
        if token in text:
            ops.append(token)
    return ops or ["edit"]


def _infer_row_index_sensitive(task: dict) -> bool:
    text = " ".join(
        [
            str(task.get("instruction_type", "")),
            str(task.get("instruction", "")),
            str(task.get("answer_position", "")),
            str(task.get("data_position", "")),
        ]
    ).lower()
    row_tokens = [
        "same row",
        "row above",
        "row below",
        "nearest",
        "upward",
        "downward",
        "previous row",
        "next row",
        "marker row",
        "first row",
        "last row",
    ]
    return any(token in text for token in row_tokens)


def _derive_sheet_signature(schema: dict, task: dict) -> dict:
    sheets = schema.get("sheets", [])
    first_preview = sheets[0].get("preview", []) if sheets else []
    first_row = first_preview[0] if first_preview else []
    headerish = any(isinstance(cell, str) and cell for cell in first_row)
    return {
        "sheet_count": len(schema.get("sheet_names", [])),
        "has_header": headerish,
        "answer_sheet": task.get("answer_sheet", ""),
        "row_band": "small" if max((item.get("max_row", 0) for item in sheets), default=0) < 200 else "large",
        "row_index_sensitive": _infer_row_index_sensitive(task),
    }


def _derive_state_signature(task: dict) -> dict:
    return {
        "answer_position": task.get("answer_position", ""),
        "data_position": task.get("data_position", ""),
        "instruction_type": task.get("instruction_type", ""),
        "row_index_sensitive": _infer_row_index_sensitive(task),
    }


def _lint_plan_against_constraints(plan: dict | None, constraints: dict) -> list[str]:
    if not plan:
        return []
    violations: list[str] = []
    if constraints.get("require_explicit_row_index_when_row_sensitive") and not bool(plan.get("row_index_sensitive", False)):
        violations.append("plan must mark row_index_sensitive=true for row-grounded tasks")
    required_vars = {
        str(item).strip()
        for item in constraints.get("required_intermediate_variables", [])
        if str(item).strip()
    }
    actual_vars = {
        str(step.get("output_var", "")).strip()
        for step in plan.get("lookup_steps", [])
        if isinstance(step, dict) and str(step.get("output_var", "")).strip()
    }
    missing_vars = sorted(required_vars - actual_vars)
    if missing_vars:
        violations.append(f"plan is missing required lookup output variables: {', '.join(missing_vars[:6])}")
    return violations


def _collect_context_memory_ids(context: dict) -> list[str]:
    seen: list[str] = []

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


class SpreadsheetMoARunner:
    def __init__(
        self,
        api_key: str | None,
        task_model: str,
        skill_model: str,
        memory_roles: set[str] | None = None,
        enable_planner_episode_memory: bool = True,
        enable_repair_episode_memory: bool = True,
        enable_writeback: bool = True,
    ):
        # Spreadsheet tasks use a longer multi-call chain than the other runners.
        # Keep the full pipeline intact and absorb transient network/API hiccups by retrying harder here,
        # instead of skipping failed proposals or planner steps.
        task_client = TimeoutRetryLLMClient(
            api_key=api_key,
            model=task_model,
            timeout_seconds=150,
            max_retries=4,
            backoff_base=3.0,
        )
        skill_client = TimeoutRetryLLMClient(
            api_key=api_key,
            model=skill_model,
            timeout_seconds=240,
            max_retries=4,
            backoff_base=3.0,
        )
        self.framework = MoAEvoT2S(client=task_client, skill_client=skill_client)
        normalized_roles = {str(role).strip().lower() for role in (memory_roles or {"planner", "executor", "repair"}) if str(role).strip()}
        self.memory_roles = normalized_roles
        self.enable_planner_episode_memory = bool(enable_planner_episode_memory)
        self.enable_repair_episode_memory = bool(enable_repair_episode_memory)
        self.enable_writeback = bool(enable_writeback)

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

    def load_seed_skills(self, payload: list[dict]) -> None:
        _load_typed_memory_payload(self.framework, payload)

    def _build_round_result(self, round_num: int, tasks: list[dict], trajectories: list[Trajectory], patch_count: int) -> dict:
        success_count = sum(1 for t in trajectories if t.success)
        return {
            "round": round_num,
            "tasks": len(tasks),
            "success": success_count,
            "success_rate": success_count / len(tasks) if tasks else 0.0,
            "patches": patch_count,
            "failure_signature_taxonomy": FAILURE_SIGNATURES,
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
                    "repaired_from_failure": bool(getattr(t, "repaired_from_failure", False)),
                    "regressed_from_prior_success": bool(getattr(t, "regressed_from_prior_success", False)),
                    "prior_success_round": getattr(t, "prior_success_round", None),
                    "prior_success_excerpt": getattr(t, "prior_success_excerpt", ""),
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
        print(f"Spreadsheet Round {round_num}")
        print(f"{'=' * 60}")

        persisted_results = persisted_results or {"benchmark": "SpreadsheetBench-Verified", "tasks": [t["id"] for t in tasks], "rounds": []}
        prior_success_cache = _build_prior_success_cache(persisted_results) if round_num >= 1 else {}
        trajectories: list[Trajectory] = []
        all_patches: list[MemoryCandidateRecord] = []
        start_index = 0
        if resume_state:
            trajectories = [_deserialize_trajectory(item) for item in resume_state.get("trajectories", [])]
            all_patches = [_deserialize_patch(item) for item in resume_state.get("pending_patches", [])]
            start_index = int(resume_state.get("next_task_index", 0))
            print(f"  [Resume] Continuing round {round_num} from task {start_index + 1}/{len(tasks)}")

        for idx, task in enumerate(tasks[start_index:], start=start_index + 1):
            task_id = task["id"]
            print(f"  [Task {idx}/{len(tasks)}] START {task_id}")
            task_input = _build_task_prompt(task)
            workbook_schema = _build_workbook_schema(task["init_xlsx"], max_rows=8, max_cols=8)
            task_keywords = self.framework._extract_task_keywords(task["instruction"])
            task_step_types = ["SEARCH", "WRITE", "CHECK"]
            query_ctx = self.framework.skill_library.build_query_context(
                task_id=task_id,
                task_domain="spreadsheet",
                task_keywords=task_keywords,
                task_step_types=task_step_types,
                task_family=_infer_task_family(task),
                operation_family=_infer_operation_family(task),
                sheet_signature=_derive_sheet_signature(workbook_schema, task),
                state_signature=_derive_state_signature(task),
                stage="planner",
            )
            planner_ctx = self._planner_context(query_ctx)
            used_memory_by_role: dict[str, list[str]] = {
                "planner": _collect_context_memory_ids(planner_ctx),
                "executor": [],
                "repair": [],
            }
            plan_fragment = _build_planner_memory_fragment(planner_ctx)
            plan_constraints = _build_planner_constraints(
                planner_ctx,
                workbook_schema,
            )
            plan_prompt = plan_fragment + _build_plan_prompt_with_constraints(task_input, plan_constraints)
            planner_error = None
            plan = None
            print(f"    [Planner] start {task_id}")
            try:
                plan_response, _ = self.framework.client.call(
                    "You are a spreadsheet planning assistant.\n\n" + SPREADSHEET_PLAN_CONTRACT,
                    plan_prompt,
                    max_tokens=self.framework.config["proposer_max_tokens"],
                    temperature=0.2,
                )
                plan = _parse_plan(plan_response or "")
            except Exception as exc:  # noqa: BLE001
                planner_error = str(exc)
            if plan is not None and not _plan_respects_schema(plan, workbook_schema):
                plan = None
            if plan is not None:
                plan_violations = _lint_plan_against_constraints(plan, plan_constraints)
                if plan_violations:
                    retry_prompt = plan_fragment + _build_plan_prompt_with_constraints(
                        task_input
                        + "\n\n# Planner Violations To Fix\n"
                        + "\n".join(f"- {item}" for item in plan_violations[:6]),
                        plan_constraints,
                    )
                    try:
                        retry_response, _ = self.framework.client.call(
                            "You are a spreadsheet planning assistant.\n\n" + SPREADSHEET_PLAN_CONTRACT,
                            retry_prompt,
                            max_tokens=self.framework.config["proposer_max_tokens"],
                            temperature=0.1,
                        )
                        retry_plan = _parse_plan(retry_response or "")
                    except Exception as exc:  # noqa: BLE001
                        retry_plan = None
                        planner_error = str(exc)
                    if retry_plan is None or not _plan_respects_schema(retry_plan, workbook_schema):
                        planner_error = "; ".join(plan_violations)
                        plan = None
                    else:
                        retry_violations = _lint_plan_against_constraints(retry_plan, plan_constraints)
                        if retry_violations:
                            planner_error = "; ".join(retry_violations)
                            plan = None
                        else:
                            plan = retry_plan
            if planner_error:
                print(f"    [Planner fallback] {planner_error[:160]}")
            else:
                print(f"    [Planner] done {task_id} plan={'yes' if plan is not None else 'no'}")

            output_contract = SPREADSHEET_SCRIPT_CONTRACT
            proposals: list[str] = []
            executor_ctx: dict = {}
            repair_ctx: dict = {}
            if plan is not None:
                primary_subgoal = ""
                lookup_steps = plan.get("lookup_steps", [])
                if lookup_steps:
                    primary_subgoal = str(lookup_steps[0].get("condition", "") or lookup_steps[0].get("operation", ""))
                query_ctx["stage"] = "executor"
                executor_ctx = self._executor_context(query_ctx, current_subgoal=primary_subgoal)
                used_memory_by_role["executor"] = _collect_context_memory_ids(executor_ctx)
                executor_task_input = _build_executor_prompt_with_context(task_input, plan, executor_ctx)
            else:
                executor_task_input = output_contract + "\n\n" + task_input
                executor_ctx = {
                    "current_subgoal": "",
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

            for proposer in self.framework.proposers:
                print(f"    [{proposer.name}] start {task_id}")
                prop, _ = proposer.propose(
                    executor_task_input,
                    max_tokens=self.framework.config["proposer_max_tokens"],
                    temperature=0.4,
                )
                proposals.append(prop)
                print(f"    [{proposer.name}] done {task_id}")

            if len(proposals) == 1:
                agg_response = proposals[0]
            else:
                print(f"    [Aggregator] start {task_id}")
                agg_response, _ = self.framework.aggregator.aggregate(
                    executor_task_input,
                    proposals,
                    max_tokens=self.framework.config["aggregator_max_tokens"],
                )
                print(f"    [Aggregator] done {task_id}")

            script_text = _extract_python_block(agg_response)
            verifier_meta: dict = {"error": "no_python_code_block"} if not script_text else {}
            success = False
            final_answer = agg_response
            repaired_success = False
            regressed_from_prior_success = False
            prior_success_round = None
            prior_success_excerpt = ""

            if script_text:
                lint_violations = _lint_script_against_plan(script_text, plan, workbook_schema)
                if lint_violations:
                    query_ctx["stage"] = "repair"
                    repair_ctx = self._repair_context(
                        query_ctx=query_ctx,
                        failure_signature="UNKNOWN_FAILURE",
                        verifier_feedback=json.dumps({"notes": lint_violations}, ensure_ascii=False),
                    )
                    used_memory_by_role["repair"] = _collect_context_memory_ids(repair_ctx)
                    print(f"    [Repair:linter] start {task_id}")
                    repaired = _repair_script_with_lint_feedback(
                        self.framework,
                        task_input,
                        plan or {
                            "task_type": "spreadsheet_edit",
                            "row_index_sensitive": False,
                            "lookup_steps": [],
                            "write_steps": [],
                            "invariants": [],
                            "self_check": [],
                        },
                        script_text,
                        lint_violations,
                        repair_ctx,
                    )
                    print(f"    [Repair:linter] done {task_id}")
                    repaired_script = _extract_python_block(repaired)
                    if repaired_script:
                        script_text = repaired_script
                        agg_response = repaired
                        final_answer = repaired
                _, verifier_meta = _execute_script_on_copy(task, script_text)
                success = bool(verifier_meta.get("success", False))

            if not success:
                failure_evidence_trace = []
                if plan is not None:
                    failure_evidence_trace.append(
                        {
                            "plan": {
                                "row_index_sensitive": plan.get("row_index_sensitive", False),
                                "lookup_steps": plan.get("lookup_steps", [])[:3],
                                "write_steps": plan.get("write_steps", [])[:2],
                            }
                        }
                    )
                if script_text:
                    failure_evidence_trace.append(
                        {
                            "script_excerpt": "\n".join((script_text or "").splitlines()[:20]),
                        }
                    )
                failure_signature = infer_failure_signature(
                    execution_trace=failure_evidence_trace,
                    verifier_feedback=verifier_meta,
                    sheet_state=query_ctx.get("sheet_signature", {}),
                    llm_client=self.framework.skill_client,
                )
                query_ctx["stage"] = "repair"
                repair_ctx = self._repair_context(
                    query_ctx=query_ctx,
                    failure_signature=failure_signature,
                    verifier_feedback=json.dumps(verifier_meta, ensure_ascii=False),
                )
                used_memory_by_role["repair"] = _collect_context_memory_ids(repair_ctx)
                revised_plan = None
                if plan is not None:
                    try:
                        print(f"    [Repair:plan] start {task_id}")
                        revised_plan = _repair_plan_with_feedback(
                            self.framework,
                            task_input,
                            plan,
                            script_text or agg_response,
                            verifier_meta,
                            repair_ctx,
                        )
                        print(f"    [Repair:plan] done {task_id}")
                    except Exception as exc:  # noqa: BLE001
                        print(f"    [Plan repair fallback] {str(exc)[:160]}")
                        revised_plan = None
                    if revised_plan is not None and not _plan_respects_schema(revised_plan, workbook_schema):
                        revised_plan = None
                print(f"    [Repair:script] start {task_id}")
                repaired = _repair_script_with_feedback(
                    self.framework,
                    task_input,
                    revised_plan or plan or {
                        "task_type": "spreadsheet_edit",
                        "row_index_sensitive": False,
                        "lookup_steps": [],
                        "write_steps": [],
                        "invariants": [],
                        "self_check": [],
                    },
                    script_text or agg_response,
                    verifier_meta,
                    repair_ctx,
                )
                print(f"    [Repair:script] done {task_id}")
                repaired_script = _extract_python_block(repaired)
                if repaired_script:
                    _, repair_meta = _execute_script_on_copy(task, repaired_script)
                    if repair_meta.get("success", False):
                        agg_response = repaired
                        final_answer = repaired
                        script_text = repaired_script
                        verifier_meta = repair_meta
                        success = True
                        repaired_success = True

            if not success and round_num >= 1:
                prior_success = prior_success_cache.get(str(task_id))
                if prior_success is not None:
                    regressed_from_prior_success = True
                    prior_success_round = prior_success.get("round")
                    prior_success_excerpt = prior_success.get("excerpt", "")
                    print(
                        f"    [Regression] {task_id} previously solved in round {prior_success_round}; "
                        "current attempt failed"
                    )

            used_memory_ids = list(
                dict.fromkeys(
                    used_memory_by_role.get("planner", [])
                    + used_memory_by_role.get("executor", [])
                    + used_memory_by_role.get("repair", [])
                )
            )
            if self.enable_writeback:
                for skill_id in used_memory_ids:
                    self.framework.skill_library.promote(skill_id, success=success)
                    if regressed_from_prior_success and not success:
                        self.framework.skill_library.promote(skill_id, success=False)

            traj = Trajectory(
                task_id=task_id,
                domain="spreadsheet",
                task_input=task["instruction"],
                trajectory=[{"role": "assistant", "content": agg_response}],
                success=success,
                error=None if success else verifier_meta.get("error") or verifier_meta.get("notes") or "verifier_failed",
                final_answer=final_answer,
                step_types=["SEARCH", "WRITE", "CHECK"],
                task_family=str(query_ctx.get("task_family", "")),
                operation_family=list(query_ctx.get("operation_family", [])),
                state_signature={**dict(query_ctx.get("sheet_signature", {})), **dict(query_ctx.get("state_signature", {}))},
                used_memory_ids=used_memory_ids,
                used_memory_by_role=used_memory_by_role,
            )
            if repaired_success:
                setattr(traj, "repaired_from_failure", True)
            if regressed_from_prior_success:
                setattr(traj, "regressed_from_prior_success", True)
                setattr(traj, "prior_success_round", prior_success_round)
                setattr(traj, "prior_success_excerpt", prior_success_excerpt)
            setattr(traj, "verifier_meta", verifier_meta)
            trajectories.append(traj)
            current_patches: list[MemoryCandidateRecord] = []
            if self.enable_writeback and round_num >= 1:
                analyst_type = "success" if success else "error"
                current_patches = self.framework._extract_patches_from_trajectory_moa(traj, analyst_type)
                all_patches.extend(current_patches)
                if current_patches:
                    self.framework._consolidate_patches(current_patches)
            print(f"  [Task {idx}/{len(tasks)}] END {task_id} success={success} score={verifier_meta.get('score')}")

            if checkpoint_path is not None:
                checkpoint_payload = {
                    "results": persisted_results,
                    "current_round": {
                        "round": round_num,
                        "next_task_index": idx,
                        "trajectories": [_serialize_trajectory(t) for t in trajectories],
                        "pending_patches": [],
                        "typed_memory_detail": self.framework.skill_library.memory_items(),
                        "skill_library_stats": self.framework.skill_library.get_stats(),
                    },
                }
                _write_json_atomic(checkpoint_path, checkpoint_payload)

        if self.enable_writeback and round_num == 0:
            all_patches = self.framework._generate_patches_moa(trajectories)
            if all_patches:
                self.framework._consolidate_patches(all_patches)
        if self.enable_writeback:
            self.framework.skill_library.decay_all()

        result = self._build_round_result(round_num, tasks, trajectories, len(all_patches))
        if checkpoint_path is not None:
            checkpoint_payload = {
                "results": persisted_results,
                "current_round": None,
            }
            _write_json_atomic(checkpoint_path, checkpoint_payload)
        return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--spreadsheet-root", required=True)
    parser.add_argument("--task-ids", default="")
    parser.add_argument("--limit", type=int, default=4)
    parser.add_argument("--rounds", type=int, default=2)
    parser.add_argument(
        "--start-round",
        type=int,
        default=None,
        help="Logical round index to start from. Use 1 with --rounds 2 for seeded Round1-only rollouts.",
    )
    parser.add_argument("--task-model", default="glm-4-flash")
    parser.add_argument("--skill-model", default="glm-4-flash")
    parser.add_argument("--api-key", default=os.environ.get("BIGMODEL_CODING_PAAS_API_KEY") or os.environ.get("ZHIPUAI_API_KEY"))
    parser.add_argument("--sort-by-smallest-answer", action="store_true")
    parser.add_argument("--seed-skills-json", default="")
    parser.add_argument("--output-json", default="")
    parser.add_argument("--checkpoint-json", default="")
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

    loader = SpreadsheetBenchLoader(args.spreadsheet_root)
    task_ids = [item.strip() for item in args.task_ids.split(",") if item.strip()]
    tasks = loader.load(
        task_ids=task_ids or None,
        limit=args.limit,
        sort_by_smallest_answer=args.sort_by_smallest_answer,
    )
    output_path = Path(args.output_json) if args.output_json else (
        THIS_DIR.parent / "assets" / "output" / "spreadsheetbench" / f"spreadsheet_eval_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    checkpoint_path = Path(args.checkpoint_json) if args.checkpoint_json else output_path.with_suffix(output_path.suffix + ".checkpoint.json")

    runner = SpreadsheetMoARunner(
        api_key=args.api_key,
        task_model=args.task_model,
        skill_model=args.skill_model,
        memory_roles=memory_roles,
        enable_planner_episode_memory=not args.disable_planner_episode_memory,
        enable_repair_episode_memory=not args.disable_repair_episode_memory,
        enable_writeback=not args.disable_writeback,
    )
    run_config = {
        "memory_roles": sorted(memory_roles),
        "planner_episode_memory": not args.disable_planner_episode_memory,
        "repair_episode_memory": not args.disable_repair_episode_memory,
        "writeback": not args.disable_writeback,
        "task_model": args.task_model,
        "skill_model": args.skill_model,
        "rounds": args.rounds,
        "start_round": args.start_round,
        "limit": args.limit,
    }
    results = {"benchmark": "SpreadsheetBench-Verified", "tasks": [t["id"] for t in tasks], "rounds": [], "run_config": run_config}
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
        if (
            isinstance(payload, dict)
            and "skills" in payload
            and not any(
                key in payload
                for key in [
                    "plan_templates",
                    "episode_cases",
                    "failure_guards",
                    "procedural_skills",
                    "repair_operators",
                    "failure_guard_candidates",
                    "procedural_skill_candidates",
                    "repair_operator_candidates",
                ]
            )
        ):
            payload = payload["skills"]
        runner.load_seed_skills(payload)

    start_round = len(results.get("rounds", [])) if args.start_round is None else int(args.start_round)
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
        if len(results["rounds"]) > round_num:
            results["rounds"][round_num] = round_result
        else:
            results["rounds"].append(round_result)
        _write_json_atomic(output_path, results)
        _write_json_atomic(checkpoint_path, {"results": results, "current_round": None})
        current_round_state = None

    print(f"Saved results to {output_path}")


if __name__ == "__main__":
    main()
