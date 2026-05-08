from __future__ import annotations

from typing import Dict, List

from .objects import (
    EpisodeCase,
    FailureGuard,
    FailureGuardCandidate,
    PlanTemplate,
    ProceduralSkill,
    RepairOperator,
    RepairOperatorCandidate,
)
from .schema import infer_failure_signature, normalize_failure_signature


def migrate_skill(skill, task_family: str = "general", operation_family: List[str] | None = None) -> List[object]:
    operation_family = operation_family or []
    checks = list(dict.fromkeys(skill.self_check or ([skill.verification] if skill.verification else [])))
    negative_signals = list(dict.fromkeys(getattr(skill, "negative_signal", []) or []))
    execution_mode = "template" if str(getattr(skill, "domain", "")).strip().lower() == "spreadsheet" else "guideline"
    common_trigger = {
        "task_family": task_family,
        "operation_family": operation_family,
        "sheet_signature": {},
        "domain": getattr(skill, "domain", ""),
        "memory_type": getattr(skill, "memory_type", ""),
    }
    migrated: List[object] = []
    if skill.memory_type == "plan_seed":
        migrated.append(
            PlanTemplate(
                memory_id=f"plan_template:{skill.skill_id}",
                name=skill.name or skill.skill_id,
                task_family=task_family,
                trigger_signature=common_trigger,
                plan_outline=[step for step in [skill.edit_intent, skill.action_rule] if step],
                required_checks=checks,
                anti_goals=list(dict.fromkeys(skill.negative_signal)),
                support_count=max(skill.usage_count, len(skill.source_patches)),
                success_rate=(skill.success_count / skill.usage_count) if skill.usage_count else 0.0,
                confidence=skill.confidence,
                source_case_ids=skill.source_patches[:],
                tags=skill.transfer_scope[:],
                usage_count=skill.usage_count,
                win_count=skill.success_count,
                loss_count=max(skill.usage_count - skill.success_count, 0),
                active=not skill.frozen,
            )
        )
        for idx, anti_goal in enumerate(skill.negative_signal or []):
            migrated.append(
                FailureGuard(
                    memory_id=f"failure_guard:planner:{skill.skill_id}:{idx}",
                    name=f"{skill.name or skill.skill_id} guard",
                    stage="planner",
                    trigger_signature=common_trigger,
                    anti_pattern=skill.failure_pattern or anti_goal,
                    constraint=anti_goal,
                    rationale=skill.action_rule or skill.verification,
                    scope=(skill.transfer_scope[0] if skill.transfer_scope else task_family),
                    support_case_ids=skill.source_patches[:],
                    support_count=max(skill.usage_count, len(skill.source_patches)),
                    confidence=skill.confidence,
                    usage_count=skill.usage_count,
                    win_count=skill.success_count,
                    loss_count=max(skill.usage_count - skill.success_count, 0),
                    active=not skill.frozen,
                )
            )
        migrated.append(
            ProceduralSkill(
                memory_id=f"procedural_skill:planner:{skill.skill_id}",
                name=skill.name or skill.skill_id,
                stage="planner",
                trigger_signature=common_trigger,
                execution_mode=execution_mode,
                preconditions=[skill.trigger] if skill.trigger else [],
                applicability_checks=[skill.trigger] if skill.trigger else [],
                procedure_steps=[step for step in [skill.action_rule, *skill.repair_template] if step],
                required_lookup_order=list(dict.fromkeys(skill.repair_template[:3])),
                required_variables=[],
                invariants=checks,
                forbidden_patterns=negative_signals,
                postchecks=checks,
                scope=(skill.transfer_scope[0] if skill.transfer_scope else task_family),
                support_case_ids=skill.source_patches[:],
                support_count=max(skill.usage_count, len(skill.source_patches)),
                success_rate=(skill.success_count / skill.usage_count) if skill.usage_count else 0.0,
                confidence=skill.confidence,
                usage_count=skill.usage_count,
                win_count=skill.success_count,
                loss_count=max(skill.usage_count - skill.success_count, 0),
                active=not skill.frozen,
            )
        )
        migrated.append(
            ProceduralSkill(
                memory_id=f"procedural_skill:executor:{skill.skill_id}",
                name=skill.name or skill.skill_id,
                stage="executor",
                trigger_signature=common_trigger,
                execution_mode=execution_mode,
                preconditions=[skill.trigger] if skill.trigger else [],
                applicability_checks=[skill.trigger] if skill.trigger else [],
                procedure_steps=[step for step in [skill.action_rule, *skill.repair_template] if step],
                required_lookup_order=list(dict.fromkeys(skill.repair_template[:3])),
                required_variables=[],
                invariants=checks,
                forbidden_patterns=negative_signals,
                postchecks=checks,
                scope=(skill.transfer_scope[0] if skill.transfer_scope else task_family),
                support_case_ids=skill.source_patches[:],
                support_count=max(skill.usage_count, len(skill.source_patches)),
                success_rate=(skill.success_count / skill.usage_count) if skill.usage_count else 0.0,
                confidence=skill.confidence,
                usage_count=skill.usage_count,
                win_count=skill.success_count,
                loss_count=max(skill.usage_count - skill.success_count, 0),
                active=not skill.frozen,
            )
        )
    if skill.memory_type in {"repair_case", "verifier_fix"}:
        for stage in ["executor", "repair"]:
            for idx, anti_goal in enumerate(skill.negative_signal or ([skill.failure_pattern] if skill.failure_pattern else [])):
                migrated.append(
                    FailureGuard(
                        memory_id=f"failure_guard:{stage}:{skill.skill_id}:{idx}",
                        name=f"{skill.name or skill.skill_id} {stage} guard",
                        stage=stage,
                        trigger_signature=common_trigger,
                        anti_pattern=skill.failure_pattern or anti_goal,
                        constraint=anti_goal,
                        rationale=skill.repair_action or skill.action_rule or skill.verification,
                        scope=(skill.transfer_scope[0] if skill.transfer_scope else task_family),
                        support_case_ids=skill.source_patches[:],
                        support_count=max(skill.usage_count, len(skill.source_patches)),
                        confidence=skill.confidence,
                        usage_count=skill.usage_count,
                        win_count=skill.success_count,
                        loss_count=max(skill.usage_count - skill.success_count, 0),
                        active=not skill.frozen,
                    )
                )
        migrated.append(
            RepairOperator(
                memory_id=f"repair_operator:{skill.skill_id}",
                name=skill.name or skill.skill_id,
                failure_signature=normalize_failure_signature(
                    infer_failure_signature([], skill.verifier_symptom or skill.failure_pattern, {})
                ),
                applicable_scope=(skill.transfer_scope[0] if skill.transfer_scope else task_family),
                trigger_conditions=[item for item in [skill.trigger, skill.failure_pattern, skill.verifier_symptom] if item],
                repair_actions=[item for item in [skill.repair_action, skill.action_rule, *skill.repair_template] if item],
                patch_rules=[item for item in [skill.repair_action, *skill.repair_template] if item],
                must_preserve=checks,
                forbidden_patterns=negative_signals,
                verification_steps=checks,
                support_case_ids=skill.source_patches[:],
                success_rate=(skill.success_count / skill.usage_count) if skill.usage_count else 0.0,
                confidence=skill.confidence,
                verifier_specific=(skill.memory_type == "verifier_fix"),
                usage_count=skill.usage_count,
                win_count=skill.success_count,
                loss_count=max(skill.usage_count - skill.success_count, 0),
                active=not skill.frozen,
            )
        )
    return migrated


def migrate_diagnosis(record, query_ctx: Dict[str, object]) -> List[object]:
    failure_signature = infer_failure_signature([], record.failure_signal or record.notes, query_ctx.get("sheet_signature", {}))
    postmortem = " | ".join([item for item in [record.wrong_assumption, record.missing_fix, record.notes] if item]).strip()
    episode = EpisodeCase(
        memory_id=f"episode:{record.task_id}",
        task_id=record.task_id,
        split="unknown",
        task_family=str(query_ctx.get("task_family", "")),
        operation_family=list(query_ctx.get("operation_family", [])),
        sheet_signature=dict(query_ctx.get("sheet_signature", {})),
        state_signature=dict(query_ctx.get("state_signature", {})),
        plan_text="",
        execution_trace=[],
        failure_stage="repair" if failure_signature != "UNKNOWN_FAILURE" else "planner",
        failure_signature=failure_signature,
        postmortem=postmortem,
        outcome="failure",
        verifier_summary=record.failure_signal or record.notes,
        confidence=max(0.2, 1.0 - float(getattr(record, "reusability", 0.0)) * 0.3),
    )
    migrated: List[object] = [episode]
    constraints = list(getattr(record, "generalized_constraints", []) or [])
    if constraints:
        for idx, constraint in enumerate(constraints):
            migrated.append(
                FailureGuardCandidate(
                    candidate_id=f"fgcand:{record.task_id}:{idx}",
                    stage="planner",
                    trigger_signature={
                        "task_family": str(query_ctx.get("task_family", "")),
                        "operation_family": list(query_ctx.get("operation_family", [])),
                        "sheet_signature": dict(query_ctx.get("sheet_signature", {})),
                    },
                    anti_pattern=record.generalized_pattern or record.wrong_assumption or failure_signature,
                    constraint=constraint,
                    support_case_ids=[record.task_id],
                )
            )
    if record.missing_fix:
        migrated.append(
            RepairOperatorCandidate(
                candidate_id=f"ropcand:{record.task_id}",
                failure_signature=normalize_failure_signature(failure_signature),
                applicable_scope=str(query_ctx.get("task_family", "")),
                trigger_conditions=[item for item in [record.failure_signal, record.generalized_pattern] if item],
                repair_actions=[record.missing_fix],
                patch_rules=[record.missing_fix],
                must_preserve=[item for item in constraints[:2] if item],
                verification_steps=[item for item in constraints[:2] if item],
                support_case_ids=[record.task_id],
            )
        )
    return migrated
