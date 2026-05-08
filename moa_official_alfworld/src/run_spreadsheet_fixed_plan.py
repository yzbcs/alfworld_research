#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from run_spreadsheetbench_moa import (  # noqa: E402
    SpreadsheetMoARunner,
    _build_executor_prompt_with_diagnoses,
    _derive_sheet_signature,
    _derive_state_signature,
    _infer_operation_family,
    _infer_task_family,
    _load_typed_memory_payload,
    _build_task_prompt,
    _build_workbook_schema,
    _execute_script_on_copy,
    _extract_python_block,
    _lint_script_against_plan,
    _repair_plan_with_feedback,
    _repair_script_with_feedback,
    _repair_script_with_lint_feedback,
)
from spreadsheetbench_loader import SpreadsheetBenchLoader  # noqa: E402


def _load_plan(path: str) -> dict:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if "results" in payload:
        results = payload.get("results") or []
        if not results:
            raise ValueError(f"No results in {path}")
        plan = results[0].get("plan")
        if not isinstance(plan, dict):
            raise ValueError(f"No plan in first result of {path}")
        return plan
    if isinstance(payload, dict) and "plan" in payload:
        plan = payload["plan"]
        if not isinstance(plan, dict):
            raise ValueError(f"Invalid plan payload in {path}")
        return plan
    if isinstance(payload, dict):
        return payload
    raise ValueError(f"Unsupported plan file: {path}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--spreadsheet-root", required=True)
    parser.add_argument("--task-id", required=True)
    parser.add_argument("--plan-file", required=True)
    parser.add_argument("--task-model", default="glm-4.7")
    parser.add_argument("--skill-model", default="glm-4.7")
    parser.add_argument("--api-key", default=os.environ.get("BIGMODEL_CODING_PAAS_API_KEY") or os.environ.get("ZHIPUAI_API_KEY"))
    parser.add_argument("--seed-skills-json", default="")
    parser.add_argument("--seed-diagnosis-json", default="")
    parser.add_argument("--output-json", required=True)
    args = parser.parse_args()

    loader = SpreadsheetBenchLoader(args.spreadsheet_root)
    task = loader.load(task_ids=[args.task_id])[0]
    runner = SpreadsheetMoARunner(api_key=args.api_key, task_model=args.task_model, skill_model=args.skill_model)
    if args.seed_skills_json:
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

    framework = runner.framework
    plan = _load_plan(args.plan_file)
    task_input = _build_task_prompt(task)
    workbook_schema = _build_workbook_schema(task["init_xlsx"], max_rows=8, max_cols=8)
    task_keywords = framework._extract_task_keywords(task["instruction"])
    task_step_types = ["SEARCH", "WRITE", "CHECK"]

    execution_diagnoses = []
    if args.seed_diagnosis_json:
        diag_payload = json.loads(Path(args.seed_diagnosis_json).read_text(encoding="utf-8"))
        if isinstance(diag_payload, dict) and "diagnosis_detail" in diag_payload:
            diag_payload = diag_payload["diagnosis_detail"]
        if isinstance(diag_payload, dict):
            _load_typed_memory_payload(framework, {"legacy_diagnoses": [diag_payload]})
    query_ctx = framework.skill_library.build_query_context(
        task_id=task["id"],
        task_domain="spreadsheet",
        task_keywords=task_keywords,
        task_step_types=task_step_types,
        task_family=_infer_task_family(task),
        operation_family=_infer_operation_family(task),
        sheet_signature=_derive_sheet_signature(workbook_schema, task),
        state_signature=_derive_state_signature(task),
        stage="repair",
    )
    execution_diagnoses = framework.skill_library.store.list_by_type("episode_cases")

    executor_task_input = _build_executor_prompt_with_diagnoses(task_input, plan, execution_diagnoses)
    agg_response, _ = framework.client.call(
        framework.config.get("aggregator_system", framework.AGGREGATOR_SYSTEM) + "\n\n" + "Return ONLY one fenced python code block.",
        executor_task_input,
        max_tokens=framework.config["aggregator_max_tokens"],
        temperature=0.2,
    )
    proposals: list[str] = []

    script_text = _extract_python_block(agg_response)
    verifier_meta: dict = {"error": "no_python_code_block"} if not script_text else {}
    success = False
    repaired_success = False

    if script_text:
        lint_violations = _lint_script_against_plan(script_text, plan, workbook_schema)
        if lint_violations:
            repair_ctx = framework.skill_library.build_repair_context(
                query_ctx,
                failure_signature="UNKNOWN_FAILURE",
                verifier_feedback=json.dumps({"notes": lint_violations}, ensure_ascii=False),
            )
            repaired = _repair_script_with_lint_feedback(
                framework,
                task_input,
                plan,
                script_text,
                lint_violations,
                repair_ctx,
            )
            repaired_script = _extract_python_block(repaired)
            if repaired_script:
                script_text = repaired_script
                agg_response = repaired
        _, verifier_meta = _execute_script_on_copy(task, script_text)
        success = bool(verifier_meta.get("success", False))

    if not success:
        repair_ctx = framework.skill_library.build_repair_context(
            query_ctx,
            failure_signature="UNKNOWN_FAILURE",
            verifier_feedback=json.dumps(verifier_meta, ensure_ascii=False),
        )

        revised_plan = None
        try:
            revised_plan = _repair_plan_with_feedback(
                framework,
                task_input,
                plan,
                script_text or agg_response,
                verifier_meta,
                repair_ctx,
            )
        except Exception as exc:  # noqa: BLE001
            verifier_meta.setdefault("repair_plan_error", str(exc))

        repaired = _repair_script_with_feedback(
            framework,
            task_input,
            revised_plan or plan,
            script_text or agg_response,
            verifier_meta,
            repair_ctx,
        )
        repaired_script = _extract_python_block(repaired)
        if repaired_script:
            _, repair_meta = _execute_script_on_copy(task, repaired_script)
            if repair_meta.get("success", False):
                agg_response = repaired
                script_text = repaired_script
                verifier_meta = repair_meta
                success = True
                repaired_success = True
            else:
                verifier_meta["repair_attempt"] = repair_meta

    result = {
        "task_id": task["id"],
        "task_model": args.task_model,
        "skill_model": args.skill_model,
        "plan_file": args.plan_file,
        "seed_skills_json": args.seed_skills_json,
        "seed_diagnosis_json": args.seed_diagnosis_json,
        "plan": plan,
        "executor_prompt_chars": len(executor_task_input),
        "proposals": proposals,
        "final_answer": agg_response,
        "script_text": script_text,
        "success": success,
        "repaired_success": repaired_success,
        "verifier_meta": verifier_meta,
    }
    out = Path(args.output_json)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved result to {out}")


if __name__ == "__main__":
    main()
