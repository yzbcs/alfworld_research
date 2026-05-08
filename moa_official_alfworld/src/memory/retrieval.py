from __future__ import annotations

from typing import Dict, List, Optional

from .objects import EpisodeCase, FailureGuard, PlanTemplate, ProceduralSkill, RepairOperator
from .schema import normalize_failure_signature
from .scoring import hybrid_score
from .store import MemoryStore


class MemoryRetriever:
    def __init__(self, store: MemoryStore):
        self.store = store

    def _is_spreadsheet_query(self, query_ctx: Dict[str, object]) -> bool:
        task_domain = str(query_ctx.get("task_domain", "")).strip().lower()
        task_family = str(query_ctx.get("task_family", "")).strip().lower()
        return task_domain == "spreadsheet" or task_family in {
            "sort",
            "filter",
            "formula_fill",
            "format",
            "aggregation",
            "spreadsheet_edit",
        }

    def _minimum_score(self, kind: str, query_ctx: Dict[str, object], *, exact_failure_match: bool = False) -> float:
        if not self._is_spreadsheet_query(query_ctx):
            return 0.0
        thresholds = {
            "plan_template": 0.55,
            "episode_case": 0.72,
            "failure_guard": 0.58,
            "procedural_skill": 0.60,
            "repair_operator": 0.68 if exact_failure_match else 0.80,
        }
        return thresholds.get(kind, 0.0)

    def _has_structured_procedure(self, item: ProceduralSkill) -> bool:
        control_fields = [
            item.applicability_checks,
            item.required_lookup_order,
            item.required_variables,
            item.invariants,
            item.forbidden_patterns,
            item.postchecks,
        ]
        nonempty_fields = sum(1 for value in control_fields if any(str(part).strip() for part in value))
        return any(str(step).strip() for step in item.procedure_steps) and nonempty_fields >= 2

    def _family_compatible(self, query_ctx: Dict[str, object], trigger_signature: Dict[str, object], fallback_family: str = "") -> bool:
        query_family = str(query_ctx.get("task_family", "")).strip().lower()
        candidate_family = str(trigger_signature.get("task_family", fallback_family)).strip().lower()
        if query_family.startswith("hle::"):
            if not candidate_family:
                return True
            if candidate_family == query_family:
                return True
            if candidate_family == "hle":
                return True
            if candidate_family.startswith("hle::"):
                return True
            return False
        return True

    def retrieve_plan_templates(self, query_ctx: Dict[str, object], top_k: int = 3) -> List[PlanTemplate]:
        scored = []
        for item in self.store.plan_templates.values():
            if not item.active:
                continue
            if not self._family_compatible(query_ctx, item.trigger_signature, fallback_family=item.task_family):
                continue
            score = hybrid_score(
                query_ctx=query_ctx,
                trigger_signature=item.trigger_signature,
                stage=str(query_ctx.get("stage", "")),
                candidate_stage="planner",
                confidence=item.confidence,
                support_count=item.support_count,
                usage_count=item.usage_count,
                fallback_family=item.task_family,
            )
            if score < self._minimum_score("plan_template", query_ctx):
                continue
            scored.append((score, item))
        scored.sort(key=lambda x: -x[0])
        return [item for _, item in scored[:top_k]]

    def retrieve_episode_cases(
        self,
        query_ctx: Dict[str, object],
        stage: Optional[str] = None,
        top_k: int = 3,
        exclude_task_id: Optional[str] = None,
        exclude_family_id: Optional[str] = None,
    ) -> List[EpisodeCase]:
        scored = []
        query_family = str(query_ctx.get("task_family", "")).strip().lower()
        for item in self.store.episode_cases.values():
            if not item.active:
                continue
            if exclude_task_id and item.task_id == exclude_task_id:
                continue
            if exclude_family_id and item.task_family == exclude_family_id:
                continue
            if self._is_spreadsheet_query(query_ctx) and query_family and str(item.task_family).strip().lower() != query_family:
                continue
            candidate_stage = item.failure_stage or stage or str(query_ctx.get("stage", ""))
            score = hybrid_score(
                query_ctx=query_ctx,
                trigger_signature={
                    "task_family": item.task_family,
                    "operation_family": item.operation_family,
                    "sheet_signature": item.sheet_signature,
                },
                stage=str(query_ctx.get("stage", "")),
                candidate_stage=candidate_stage,
                confidence=item.confidence,
                support_count=1,
                usage_count=item.usage_count,
                fallback_family=item.task_family,
            )
            if score < self._minimum_score("episode_case", query_ctx):
                continue
            scored.append((score, item))
        scored.sort(key=lambda x: -x[0])
        return [item for _, item in scored[:top_k]]

    def retrieve_failure_guards(self, query_ctx: Dict[str, object], stage: str, top_k: int = 5) -> List[FailureGuard]:
        scored = []
        for item in self.store.failure_guards.values():
            if not item.active or item.stage != stage:
                continue
            if not self._family_compatible(query_ctx, item.trigger_signature, fallback_family=item.scope):
                continue
            score = hybrid_score(
                query_ctx=query_ctx,
                trigger_signature=item.trigger_signature,
                stage=stage,
                candidate_stage=item.stage,
                confidence=item.confidence,
                support_count=item.support_count,
                usage_count=item.usage_count,
                harm_rate=item.harm_rate,
                conflict_penalty=min(len(item.conflict_keys), 5) / 5.0,
            )
            if score < self._minimum_score("failure_guard", query_ctx):
                continue
            scored.append((score, item))
        scored.sort(key=lambda x: -x[0])
        return [item for _, item in scored[:top_k]]

    def retrieve_procedural_skills(self, query_ctx: Dict[str, object], stage: str, top_k: int = 3) -> List[ProceduralSkill]:
        scored = []
        for item in self.store.procedural_skills.values():
            if not item.active or item.stage != stage:
                continue
            if not self._family_compatible(query_ctx, item.trigger_signature, fallback_family=item.scope):
                continue
            if self._is_spreadsheet_query(query_ctx) and not self._has_structured_procedure(item):
                continue
            score = hybrid_score(
                query_ctx=query_ctx,
                trigger_signature=item.trigger_signature,
                stage=stage,
                candidate_stage=item.stage,
                confidence=item.confidence,
                support_count=item.support_count,
                usage_count=item.usage_count,
            )
            if score < self._minimum_score("procedural_skill", query_ctx):
                continue
            scored.append((score, item))
        scored.sort(key=lambda x: -x[0])
        return [item for _, item in scored[:top_k]]

    def retrieve_repair_operators(self, query_ctx: Dict[str, object], failure_signature: str, top_k: int = 3) -> List[RepairOperator]:
        scored = []
        normalized_signature = normalize_failure_signature(failure_signature)
        for item in self.store.repair_operators.values():
            if not item.active:
                continue
            if str(query_ctx.get("task_family", "")).strip().lower().startswith("hle::"):
                candidate_scope = str(item.applicable_scope or "").strip().lower()
                if candidate_scope and candidate_scope != str(query_ctx.get("task_family", "")).strip().lower():
                    continue
            if self._is_spreadsheet_query(query_ctx):
                candidate_scope = str(item.applicable_scope or "").strip().lower()
                query_family = str(query_ctx.get("task_family", "")).strip().lower()
                if candidate_scope and candidate_scope not in {"general", query_family}:
                    continue
                if not any(str(step).strip() for step in (item.patch_rules or item.repair_actions or item.verification_steps)):
                    continue
            match = 1.0 if normalized_signature and normalize_failure_signature(item.failure_signature) == normalized_signature else 0.0
            if self._is_spreadsheet_query(query_ctx) and normalized_signature not in {"", "UNKNOWN_FAILURE"}:
                candidate_signature = normalize_failure_signature(item.failure_signature)
                if candidate_signature not in {normalized_signature, "UNKNOWN_FAILURE"}:
                    continue
            score = hybrid_score(
                query_ctx=query_ctx,
                trigger_signature={
                    "task_family": item.applicable_scope,
                    "operation_family": query_ctx.get("operation_family", []),
                },
                stage="repair",
                candidate_stage="repair",
                confidence=item.confidence,
                support_count=len(item.support_case_ids),
                usage_count=item.usage_count,
                failure_signature_match=match,
            )
            if score < self._minimum_score("repair_operator", query_ctx, exact_failure_match=match >= 1.0):
                continue
            scored.append((score, item))
        scored.sort(key=lambda x: -x[0])
        return [item for _, item in scored[:top_k]]
