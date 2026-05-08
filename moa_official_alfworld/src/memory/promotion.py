from __future__ import annotations

from typing import Dict, Iterable, List

from .objects import FailureGuardCandidate, ProceduralSkillCandidate, RepairOperatorCandidate


def cluster_support_cases(case_ids: Iterable[str]) -> List[str]:
    return sorted({str(case_id) for case_id in case_ids if str(case_id).strip()})


def should_promote(
    *,
    support_count: int,
    holdout_gain: float,
    harm_rate: float,
    min_support: int = 3,
) -> bool:
    return (
        support_count >= min_support
        and holdout_gain >= 0.03
        and harm_rate <= 0.10
    )


def summarize_candidate(candidate: object) -> Dict[str, object]:
    if isinstance(candidate, FailureGuardCandidate):
        return {
            "candidate_type": "failure_guard",
            "stage": candidate.stage,
            "trigger_signature": candidate.trigger_signature,
            "anti_pattern": candidate.anti_pattern,
            "constraint": candidate.constraint,
            "support_case_ids": cluster_support_cases(candidate.support_case_ids),
        }
    if isinstance(candidate, ProceduralSkillCandidate):
        return {
            "candidate_type": "procedural_skill",
            "stage": candidate.stage,
            "trigger_signature": candidate.trigger_signature,
            "execution_mode": candidate.execution_mode,
            "applicability_checks": candidate.applicability_checks,
            "procedure_steps": candidate.procedure_steps,
            "required_lookup_order": candidate.required_lookup_order,
            "required_variables": candidate.required_variables,
            "invariants": candidate.invariants,
            "forbidden_patterns": candidate.forbidden_patterns,
            "postchecks": candidate.postchecks,
            "support_case_ids": cluster_support_cases(candidate.support_case_ids),
        }
    if isinstance(candidate, RepairOperatorCandidate):
        return {
            "candidate_type": "repair_operator",
            "failure_signature": candidate.failure_signature,
            "applicable_scope": candidate.applicable_scope,
            "trigger_conditions": candidate.trigger_conditions,
            "repair_actions": candidate.repair_actions,
            "patch_rules": candidate.patch_rules,
            "must_preserve": candidate.must_preserve,
            "forbidden_patterns": candidate.forbidden_patterns,
            "verification_steps": candidate.verification_steps,
            "support_case_ids": cluster_support_cases(candidate.support_case_ids),
        }
    return {"candidate_type": "unknown"}
