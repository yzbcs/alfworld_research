from __future__ import annotations

from typing import Any, Dict, Iterable


def _safe_set(values: Iterable[str]) -> set[str]:
    return {str(v).strip().lower() for v in values if str(v).strip()}


def overlap_score(lhs: Iterable[str], rhs: Iterable[str]) -> float:
    a = _safe_set(lhs)
    b = _safe_set(rhs)
    if not a or not b:
        return 0.0
    return len(a & b) / max(len(a | b), 1)


def family_match(query_ctx: Dict[str, Any], trigger_signature: Dict[str, Any], fallback_family: str = "") -> float:
    query_family = str(query_ctx.get("task_family", "")).strip().lower()
    candidate_family = str(trigger_signature.get("task_family", fallback_family)).strip().lower()
    if not query_family or not candidate_family:
        return 0.0
    if query_family.startswith("hle::") and candidate_family.startswith("hle::"):
        return 1.0 if query_family == candidate_family else 0.35
    if query_family.startswith("hle::") and candidate_family == "hle":
        return 0.25
    return 1.0 if query_family == candidate_family else 0.0


def sheet_signature_match(query_ctx: Dict[str, Any], trigger_signature: Dict[str, Any]) -> float:
    query_sheet = query_ctx.get("sheet_signature", {}) or {}
    candidate_sheet = trigger_signature.get("sheet_signature", {}) or {}
    matched = 0
    total = 0
    for key in ["sheet_count", "has_header", "formula_density", "answer_sheet", "row_band", "row_index_sensitive"]:
        if key in query_sheet or key in candidate_sheet:
            total += 1
            if query_sheet.get(key) == candidate_sheet.get(key):
                matched += 1
    return matched / total if total else 0.0


def recency_or_support(support_count: int, usage_count: int) -> float:
    return min(max(support_count, usage_count) / 10.0, 1.0)


def hybrid_score(
    *,
    query_ctx: Dict[str, Any],
    trigger_signature: Dict[str, Any],
    stage: str,
    candidate_stage: str,
    confidence: float,
    support_count: int,
    usage_count: int,
    harm_rate: float = 0.0,
    conflict_penalty: float = 0.0,
    failure_signature_match: float = 0.0,
    fallback_family: str = "",
) -> float:
    score = (
        0.35 * family_match(query_ctx, trigger_signature, fallback_family=fallback_family)
        + 0.20 * overlap_score(query_ctx.get("operation_family", []), trigger_signature.get("operation_family", []))
        + 0.15 * sheet_signature_match(query_ctx, trigger_signature)
        + 0.10 * (1.0 if stage and stage == candidate_stage else 0.0)
        + 0.10 * max(min(confidence, 1.0), 0.0)
        + 0.10 * recency_or_support(support_count, usage_count)
    )
    score -= 0.25 * max(min(harm_rate, 1.0), 0.0)
    score -= 0.10 * max(min(conflict_penalty, 1.0), 0.0)
    score += 0.25 * max(min(failure_signature_match, 1.0), 0.0)
    return score
