#!/usr/bin/env python3
"""
Inspect spreadsheet planner behavior with and without skill injection.

This script does not run the full benchmark loop. It only measures the planning stage:
- build task prompt and workbook schema
- optionally inject typed planning memories
- generate plans multiple times
- record raw text, parsed plan, and generic reasonableness checks
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from datetime import datetime
from pathlib import Path

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from eval_evolution import TimeoutRetryLLMClient
from moa_evo_t2s import MoAEvoT2S
from run_spreadsheetbench_moa import (
    SPREADSHEET_PLAN_CONTRACT,
    _load_typed_memory_payload,
    _derive_sheet_signature,
    _derive_state_signature,
    _infer_operation_family,
    _infer_task_family,
    _build_planner_constraints,
    _build_planner_memory_fragment,
    _build_plan_prompt_with_constraints,
    _build_task_prompt,
    _build_workbook_schema,
    _parse_plan,
    _plan_respects_schema,
)
from spreadsheetbench_loader import SpreadsheetBenchLoader


def _split_csvish(text: str) -> list[str]:
    return [part.strip().strip("'") for part in str(text).split(",") if part.strip()]


def _extract_instruction_columns(instruction: str) -> list[str]:
    cols = re.findall(r"\bcolumn\s+([A-Z]{1,3})\b", instruction or "", flags=re.IGNORECASE)
    return [c.upper() for c in cols]


def _extract_answer_targets(answer_position: str) -> list[str]:
    targets = []
    for part in _split_csvish(answer_position):
        if "!" in part:
            targets.append(part.split("!", 1)[1].upper())
        else:
            targets.append(part.upper())
    return targets


def _plan_summary(plan: dict) -> dict:
    lookup_cols = []
    write_targets = []
    sheets = set(plan.get("relevant_sheets", []))
    for step in plan.get("lookup_steps", []):
        if isinstance(step, dict):
            sheets.add(step.get("sheet", ""))
            range_hint = str(step.get("range_hint", "")).upper()
            if range_hint:
                lookup_cols.append(range_hint)
    for step in plan.get("write_steps", []):
        if isinstance(step, dict):
            sheets.add(step.get("sheet", ""))
            target = str(step.get("target_cell", "")).upper()
            if target:
                write_targets.append(target)
    return {
        "row_index_sensitive": bool(plan.get("row_index_sensitive", False)),
        "sheets": sorted([s for s in sheets if s]),
        "lookup_ranges": lookup_cols,
        "write_targets": write_targets,
    }


def _reasonableness_checks(task: dict, plan: dict | None, schema: dict) -> dict:
    instruction = task["instruction"]
    answer_sheets = _split_csvish(task["answer_sheet"])
    answer_targets = _extract_answer_targets(task["answer_position"])
    instruction_cols = _extract_instruction_columns(instruction)

    checks = {
        "parsed": plan is not None,
        "schema_ok": False,
        "references_answer_sheet": False,
        "references_answer_target": False,
        "uses_instruction_columns": False,
        "row_sensitive_flag_ok": False,
    }
    if plan is None:
        return checks

    checks["schema_ok"] = _plan_respects_schema(plan, schema)
    summary = _plan_summary(plan)
    sheets = set(summary["sheets"])
    writes = [w.upper() for w in summary["write_targets"]]
    ranges = " ".join(summary["lookup_ranges"]).upper()

    checks["references_answer_sheet"] = any(sheet in sheets for sheet in answer_sheets)
    checks["references_answer_target"] = any(target in writes for target in answer_targets)
    checks["uses_instruction_columns"] = all(col in ranges or any(target.startswith(col) for target in writes) for col in instruction_cols)

    row_sensitive_hint = bool(re.search(r"\b(first|last|above|below|nearest|upward|downward)\b", instruction, flags=re.IGNORECASE))
    checks["row_sensitive_flag_ok"] = (not row_sensitive_hint) or bool(plan.get("row_index_sensitive", False))
    return checks


def _load_seed_skills(framework: MoAEvoT2S, seed_path: str) -> None:
    payload = json.loads(Path(seed_path).read_text(encoding="utf-8"))
    _load_typed_memory_payload(framework, payload)


def _load_seed_diagnosis(framework: MoAEvoT2S, diagnosis_path: str, generalized_only: bool = False) -> None:
    payload = json.loads(Path(diagnosis_path).read_text(encoding="utf-8"))
    if isinstance(payload, dict) and "rounds" in payload:
        rounds = payload.get("rounds", [])
        if rounds:
            task_results = rounds[0].get("task_results", [])
            if task_results and task_results[0].get("diagnosis_detail"):
                payload = task_results[0]["diagnosis_detail"]
            else:
                diagnosis_items = rounds[0].get("diagnosis_detail", [])
                if diagnosis_items:
                    payload = diagnosis_items[0]
    if not payload.get("generalized_pattern") and not payload.get("generalized_constraints"):
        payload = {**payload, **_synthesize_generalized_diagnosis(payload)}
    if generalized_only:
        payload = {
            **payload,
            "failure_signal": "",
            "wrong_assumption": "",
            "missing_fix": "",
            "notes": "",
            "analyses": [],
        }
    _load_typed_memory_payload(framework, {"legacy_diagnoses": [payload]})


def _synthesize_generalized_diagnosis(payload: dict) -> dict:
    text = " ".join(
        [
            str(payload.get("failure_signal", "")),
            str(payload.get("wrong_assumption", "")),
            str(payload.get("missing_fix", "")),
            str(payload.get("notes", "")),
        ]
    ).lower()
    constraints: list[str] = []
    if any(token in text for token in ["sheeta", "sheetb", "sheet name", "schema", "worksheet"]):
        constraints.append("Only reference sheet names that exist in the workbook schema; never invent placeholder sheet names.")
    if any(token in text for token in ["row index", "same row", "nearest", "above", "below", "upward", "downward", "marker row"]):
        constraints.append("For row-sensitive lookups, preserve explicit row indices instead of collapsing to values-only iteration.")
    if any(token in text for token in ["restart", "stateful", "state machine", "linear scan", "greedy", "reference value", "threshold", "count"]):
        constraints.append("Do not collapse restart or state-transition semantics into a single greedy scan; represent the restart logic explicitly.")
    if any(token in text for token in ["formula", "concatenate", "prefix", "string", "literal"]):
        constraints.append("When rewriting formulas or string expressions, validate the full output structure rather than patching only a visible prefix or suffix.")
    if any(token in text for token in ["none", "null", "empty", "not found", "attributeerror", "keyerror"]):
        constraints.append("Guard against failed lookups before dereferencing matched cells, rows, or objects.")
    if not constraints:
        constraints.append("Convert the diagnosed wrong assumption into an explicit planning constraint and avoid repeating the same shortcut implementation.")

    if "formula" in text or "concatenate" in text or "prefix" in text:
        pattern = "formula-structure rewrite error"
    elif "restart" in text or "stateful" in text or "greedy" in text or "threshold" in text:
        pattern = "stateful sequential logic collapsed into greedy scan"
    elif "row" in text or "nearest" in text or "same row" in text or "upward" in text:
        pattern = "row-sensitive lookup lost row grounding"
    elif "sheet" in text or "worksheet" in text:
        pattern = "schema grounding failure"
    else:
        pattern = "diagnosed planning or execution shortcut caused verifier mismatch"

    return {
        "generalized_pattern": pattern,
        "generalized_constraints": constraints,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--spreadsheet-root", required=True)
    parser.add_argument("--task-id", required=True)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--task-model", default="glm-4-flash")
    parser.add_argument("--api-key", default=os.environ.get("BIGMODEL_CODING_PAAS_API_KEY") or os.environ.get("ZHIPUAI_API_KEY"))
    parser.add_argument("--seed-skills-json", default="")
    parser.add_argument("--seed-diagnosis-json", default="")
    parser.add_argument("--generalized-diagnosis-only", action="store_true")
    parser.add_argument("--output-json", default="")
    args = parser.parse_args()

    loader = SpreadsheetBenchLoader(args.spreadsheet_root)
    task = loader.load(task_ids=[args.task_id])[0]
    task_input = _build_task_prompt(task)
    schema = _build_workbook_schema(task["init_xlsx"], max_rows=8, max_cols=8)

    client = TimeoutRetryLLMClient(
        api_key=args.api_key,
        model=args.task_model,
        timeout_seconds=150,
        max_retries=4,
        backoff_base=3.0,
    )
    framework = MoAEvoT2S(client=client, skill_client=client)
    if args.seed_skills_json:
        _load_seed_skills(framework, args.seed_skills_json)
    if args.seed_diagnosis_json:
        _load_seed_diagnosis(framework, args.seed_diagnosis_json, generalized_only=args.generalized_diagnosis_only)

    task_keywords = framework._extract_task_keywords(task["instruction"])
    task_step_types = ["SEARCH", "WRITE", "CHECK"]

    report = {
        "benchmark": "SpreadsheetBench-Verified",
        "task_id": task["id"],
        "task_model": args.task_model,
        "seed_skills_json": args.seed_skills_json,
        "seed_diagnosis_json": args.seed_diagnosis_json,
        "generalized_diagnosis_only": args.generalized_diagnosis_only,
        "repeats": args.repeats,
        "task_input_chars": len(task_input),
        "schema": {"sheet_names": schema["sheet_names"]},
        "results": [],
    }

    for run_idx in range(1, args.repeats + 1):
        query_ctx = framework.skill_library.build_query_context(
            task_id=task["id"],
            task_domain="spreadsheet",
            task_keywords=task_keywords,
            task_step_types=task_step_types,
            task_family=_infer_task_family(task),
            operation_family=_infer_operation_family(task),
            sheet_signature=_derive_sheet_signature(schema, task),
            state_signature=_derive_state_signature(task),
            stage="planner",
        )
        planner_ctx = framework.skill_library.build_planner_context(query_ctx)
        plan_fragment = _build_planner_memory_fragment(planner_ctx)
        plan_constraints = _build_planner_constraints(planner_ctx, schema)
        plan_prompt = plan_fragment + _build_plan_prompt_with_constraints(task_input, plan_constraints)

        status = {
            "run": run_idx,
            "used_memory_ids": [
                item.memory_id for item in planner_ctx.get("active_plan_templates", [])
            ] + [
                item.memory_id for item in planner_ctx.get("active_procedural_skills", [])
            ] + [
                item.memory_id for item in planner_ctx.get("active_failure_guards", [])
            ],
            "planner_prompt_chars": len(plan_prompt),
            "planner_constraints": plan_constraints,
            "planner_context": {
                "templates": [item.memory_id for item in planner_ctx.get("active_plan_templates", [])],
                "skills": [item.memory_id for item in planner_ctx.get("active_procedural_skills", [])],
                "guards": [item.memory_id for item in planner_ctx.get("active_failure_guards", [])],
                "episodes": [item.memory_id for item in planner_ctx.get("episodic_exemplars", [])],
            },
        }
        try:
            raw_text, tokens = framework.client.call(
                "You are a spreadsheet planning assistant.\n\n" + SPREADSHEET_PLAN_CONTRACT,
                plan_prompt,
                max_tokens=framework.config["proposer_max_tokens"],
                temperature=0.2,
            )
            plan = _parse_plan(raw_text or "")
            status.update(
                {
                    "ok": True,
                    "tokens": tokens,
                    "raw_text": raw_text,
                    "plan": plan,
                    "plan_summary": _plan_summary(plan) if plan else None,
                    "checks": _reasonableness_checks(task, plan, schema),
                }
            )
        except Exception as exc:  # noqa: BLE001
            status.update(
                {
                    "ok": False,
                    "error_type": f"{type(exc).__module__}.{type(exc).__name__}",
                    "error": str(exc),
                }
            )
        report["results"].append(status)

    output_path = Path(args.output_json) if args.output_json else (
        THIS_DIR.parent / "assets" / "output" / "spreadsheetbench" / f"plan_inspect_{task['id']}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved report to {output_path}")


if __name__ == "__main__":
    main()
