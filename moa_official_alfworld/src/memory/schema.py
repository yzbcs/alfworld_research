from __future__ import annotations

import json
import re
from typing import Any, Dict, List


FAILURE_SIGNATURES = [
    "HEADER_ROW_PARSED_AS_DATA",
    "TYPE_CONVERSION_ON_HEADER_ROW",
    "HEADER_INCLUDED_IN_SORT_RANGE",
    "SORT_APPLIED_TO_KEY_COLUMN_ONLY",
    "FILTER_RANGE_MISMATCH",
    "FORMULA_FILL_DIRECTION_ERROR",
    "RELATIVE_REFERENCE_DRIFT",
    "ABSOLUTE_REFERENCE_MISSING",
    "AGGREGATION_RANGE_OFF_BY_ONE",
    "FORMAT_ONLY_BUT_VALUE_EXPECTED",
    "VALUE_MUTATION_ON_FORMAT_TASK",
    "WRONG_SHEET_CONTEXT",
    "PARTIAL_ROW_OPERATION",
    "VERIFIER_TOKEN_MISMATCH_ONLY",
    "ROW_INDEX_GROUNDING_LOST",
    "LOOKUP_NOT_FOUND_DEREFERENCE",
    "UNKNOWN_FAILURE",
]


def normalize_failure_signature(label: str) -> str:
    normalized = str(label or "").strip().upper()
    if normalized in FAILURE_SIGNATURES:
        return normalized
    if not normalized:
        return "UNKNOWN_FAILURE"
    return _fallback_rule_based_signature(
        {
            "error": label,
            "notes": label,
            "traceback": "",
            "sheet_state": {},
            "trace_summary": [],
        }
    )


def build_query_context(
    *,
    task_id: str,
    task_family: str,
    operation_family: List[str],
    sheet_signature: Dict[str, Any],
    state_signature: Dict[str, Any],
    user_goal_signature: Dict[str, Any],
    stage: str,
) -> Dict[str, Any]:
    return {
        "task_id": task_id,
        "task_family": task_family,
        "operation_family": operation_family,
        "sheet_signature": sheet_signature,
        "state_signature": state_signature,
        "user_goal_signature": user_goal_signature,
        "stage": stage,
    }


FAILURE_CLASSIFIER_SYSTEM = """You classify spreadsheet-agent failures into a fixed taxonomy.

Return JSON only:
{
  "primary_failure_signature": "ONE_OF_THE_ALLOWED_SIGNATURES",
  "secondary_failure_signatures": ["..."],
  "failure_stage": "planner|executor|repair|verify|unknown",
  "root_cause_hypothesis": "...",
  "confidence": 0.0,
  "why_not_others": "..."
}

Rules:
- Choose ONLY from the provided allowed signatures.
- Use stderr/traceback and structured evidence first; do not overfit to incidental code tokens.
- Distinguish header-row parsing from sort-range errors.
- If a header string is parsed as a date/number/formula, prefer HEADER_ROW_PARSED_AS_DATA or TYPE_CONVERSION_ON_HEADER_ROW.
- If confidence is low, still return the best label but lower confidence.
- Output JSON only."""


def build_failure_evidence(
    execution_trace: List[Dict[str, Any]],
    verifier_feedback: Any,
    sheet_state: Dict[str, Any],
) -> Dict[str, Any]:
    traceback_text = ""
    notes_text = ""
    error_text = ""
    if isinstance(verifier_feedback, dict):
        traceback_text = str(verifier_feedback.get("stderr", "") or verifier_feedback.get("traceback", ""))
        notes_text = str(verifier_feedback.get("notes", ""))
        error_text = str(verifier_feedback.get("error", ""))
    else:
        notes_text = str(verifier_feedback or "")

    trace_summary = []
    for item in execution_trace or []:
        if not isinstance(item, dict):
            continue
        summary = {}
        for key in ["plan", "error", "script_excerpt", "subgoal", "operation", "sheet", "target"]:
            if key in item and item.get(key):
                summary[key] = item.get(key)
        if summary:
            trace_summary.append(summary)

    return {
        "error": error_text,
        "notes": notes_text,
        "traceback": traceback_text[-3000:],
        "sheet_state": sheet_state or {},
        "trace_summary": trace_summary[:6],
    }


def _fallback_rule_based_signature(evidence: Dict[str, Any]) -> str:
    text = " ".join(
        [
            str(evidence.get("error", "")),
            str(evidence.get("notes", "")),
            str(evidence.get("traceback", "")),
            json.dumps(evidence.get("sheet_state", {}), ensure_ascii=False),
            json.dumps(evidence.get("trace_summary", []), ensure_ascii=False),
        ]
    ).lower()
    if (
        any(token in text for token in ["strptime", "does not match format", "valueerror", "invalid literal"])
        and any(token in text for token in ["'date'", '"date"', "header", "first row", "column names"])
    ):
        return "HEADER_ROW_PARSED_AS_DATA"
    if (
        any(token in text for token in ["strptime", "does not match format", "valueerror", "typeerror"])
        and any(token in text for token in ["header", "'date'", '"date"', "'ref'", '"ref"'])
    ):
        return "TYPE_CONVERSION_ON_HEADER_ROW"
    if "key column" in text and "sort" in text:
        return "SORT_APPLIED_TO_KEY_COLUMN_ONLY"
    if all(token in text for token in ["sort", "header"]) and any(token in text for token in ["range", "full sheet", "first row moved"]):
        return "HEADER_INCLUDED_IN_SORT_RANGE"
    if "key column" in text and "sort" in text:
        return "SORT_APPLIED_TO_KEY_COLUMN_ONLY"
    if any(token in text for token in ["filter", "range mismatch"]):
        return "FILTER_RANGE_MISMATCH"
    if any(token in text for token in ["formula fill", "fill direction"]):
        return "FORMULA_FILL_DIRECTION_ERROR"
    if any(token in text for token in ["relative reference", "drift"]):
        return "RELATIVE_REFERENCE_DRIFT"
    if "absolute reference" in text:
        return "ABSOLUTE_REFERENCE_MISSING"
    if any(token in text for token in ["off by one", "aggregation range"]):
        return "AGGREGATION_RANGE_OFF_BY_ONE"
    if any(token in text for token in ["format only", "value expected"]):
        return "FORMAT_ONLY_BUT_VALUE_EXPECTED"
    if any(token in text for token in ["value mutation", "format task"]):
        return "VALUE_MUTATION_ON_FORMAT_TASK"
    if any(token in text for token in ["wrong sheet", "worksheet", "sheet context", "unknown sheet"]):
        return "WRONG_SHEET_CONTEXT"
    if any(token in text for token in ["partial row", "only column"]):
        return "PARTIAL_ROW_OPERATION"
    if any(token in text for token in ["token mismatch", "verifier token"]):
        return "VERIFIER_TOKEN_MISMATCH_ONLY"
    if any(token in text for token in ["row index", "same row", "nearest", "above", "below", "upward", "downward"]):
        return "ROW_INDEX_GROUNDING_LOST"
    if any(token in text for token in ["not found", "none", "null", "attributeerror", "keyerror"]):
        return "LOOKUP_NOT_FOUND_DEREFERENCE"
    return "UNKNOWN_FAILURE"


def _llm_classify_failure(evidence: Dict[str, Any], llm_client: Any) -> Dict[str, Any] | None:
    user = "\n".join(
        [
            "Allowed signatures:",
            json.dumps(FAILURE_SIGNATURES, ensure_ascii=False),
            "",
            "Failure evidence:",
            json.dumps(evidence, ensure_ascii=False, indent=2),
        ]
    )
    try:
        response, _ = llm_client.call(FAILURE_CLASSIFIER_SYSTEM, user, max_tokens=600, temperature=0.1)
    except Exception:
        return None
    match = re.search(r"\{[\s\S]*\}", response or "")
    if not match:
        return None
    try:
        data = json.loads(match.group())
    except json.JSONDecodeError:
        return None
    signature = str(data.get("primary_failure_signature", "")).strip()
    confidence = float(data.get("confidence", 0.0))
    if signature not in FAILURE_SIGNATURES:
        return None
    data["primary_failure_signature"] = signature
    data["confidence"] = confidence
    return data


def infer_failure_signature(
    execution_trace: List[Dict[str, Any]],
    verifier_feedback: Any,
    sheet_state: Dict[str, Any],
    llm_client: Any | None = None,
) -> str:
    evidence = build_failure_evidence(execution_trace, verifier_feedback, sheet_state)
    if llm_client is not None:
        result = _llm_classify_failure(evidence, llm_client)
        if result and result.get("confidence", 0.0) >= 0.65:
            return normalize_failure_signature(str(result["primary_failure_signature"]))
    return normalize_failure_signature(_fallback_rule_based_signature(evidence))
