from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List


@dataclass
class MemoryStats:
    usage_count: int = 0
    win_count: int = 0
    loss_count: int = 0
    harm_count: int = 0
    harm_rate: float = 0.0
    confidence: float = 0.0
    active: bool = True


@dataclass
class PlanTemplate(MemoryStats):
    memory_id: str = ""
    name: str = ""
    task_family: str = ""
    trigger_signature: Dict[str, Any] = field(default_factory=dict)
    plan_outline: List[str] = field(default_factory=list)
    required_checks: List[str] = field(default_factory=list)
    anti_goals: List[str] = field(default_factory=list)
    support_count: int = 0
    success_rate: float = 0.0
    source_case_ids: List[str] = field(default_factory=list)
    tags: List[str] = field(default_factory=list)


@dataclass
class EpisodeCase(MemoryStats):
    memory_id: str = ""
    task_id: str = ""
    split: str = ""
    task_family: str = ""
    operation_family: List[str] = field(default_factory=list)
    sheet_signature: Dict[str, Any] = field(default_factory=dict)
    state_signature: Dict[str, Any] = field(default_factory=dict)
    plan_text: str = ""
    execution_trace: List[Dict[str, Any]] = field(default_factory=list)
    failure_stage: str = ""
    failure_signature: str = ""
    postmortem: str = ""
    repair_trace: List[Dict[str, Any]] = field(default_factory=list)
    outcome: str = ""
    verifier_summary: str = ""
    created_at: str = ""


@dataclass
class FailureGuard(MemoryStats):
    memory_id: str = ""
    name: str = ""
    stage: str = ""
    trigger_signature: Dict[str, Any] = field(default_factory=dict)
    anti_pattern: str = ""
    constraint: str = ""
    rationale: str = ""
    scope: str = ""
    support_case_ids: List[str] = field(default_factory=list)
    support_count: int = 0
    conflict_keys: List[str] = field(default_factory=list)
    harmful_count: int = 0


@dataclass
class ProceduralSkill(MemoryStats):
    memory_id: str = ""
    name: str = ""
    stage: str = ""
    trigger_signature: Dict[str, Any] = field(default_factory=dict)
    execution_mode: str = "guideline"
    preconditions: List[str] = field(default_factory=list)
    applicability_checks: List[str] = field(default_factory=list)
    procedure_steps: List[str] = field(default_factory=list)
    required_lookup_order: List[str] = field(default_factory=list)
    required_variables: List[str] = field(default_factory=list)
    invariants: List[str] = field(default_factory=list)
    forbidden_patterns: List[str] = field(default_factory=list)
    postchecks: List[str] = field(default_factory=list)
    scope: str = ""
    support_case_ids: List[str] = field(default_factory=list)
    support_count: int = 0
    success_rate: float = 0.0


@dataclass
class RepairOperator(MemoryStats):
    memory_id: str = ""
    name: str = ""
    failure_signature: str = ""
    applicable_scope: str = ""
    trigger_conditions: List[str] = field(default_factory=list)
    repair_actions: List[str] = field(default_factory=list)
    patch_rules: List[str] = field(default_factory=list)
    must_preserve: List[str] = field(default_factory=list)
    forbidden_patterns: List[str] = field(default_factory=list)
    verification_steps: List[str] = field(default_factory=list)
    rollback_advice: str = ""
    support_case_ids: List[str] = field(default_factory=list)
    success_rate: float = 0.0
    verifier_specific: bool = False


@dataclass
class FailureGuardCandidate:
    candidate_id: str
    stage: str
    trigger_signature: Dict[str, Any]
    anti_pattern: str
    constraint: str
    support_case_ids: List[str] = field(default_factory=list)


@dataclass
class ProceduralSkillCandidate:
    candidate_id: str
    stage: str
    trigger_signature: Dict[str, Any]
    procedure_steps: List[str]
    execution_mode: str = "guideline"
    applicability_checks: List[str] = field(default_factory=list)
    required_lookup_order: List[str] = field(default_factory=list)
    required_variables: List[str] = field(default_factory=list)
    invariants: List[str] = field(default_factory=list)
    forbidden_patterns: List[str] = field(default_factory=list)
    postchecks: List[str] = field(default_factory=list)
    support_case_ids: List[str] = field(default_factory=list)


@dataclass
class RepairOperatorCandidate:
    candidate_id: str
    failure_signature: str
    applicable_scope: str
    trigger_conditions: List[str]
    repair_actions: List[str]
    patch_rules: List[str] = field(default_factory=list)
    must_preserve: List[str] = field(default_factory=list)
    forbidden_patterns: List[str] = field(default_factory=list)
    verification_steps: List[str] = field(default_factory=list)
    support_case_ids: List[str] = field(default_factory=list)


@dataclass
class ProtoMemoryCandidate:
    candidate_id: str
    candidate_type: str
    stage: str
    recommended_memory_type: str
    abstraction_tier: str
    abstracted_rule: str
    rationale: str = ""
    trigger_signature: Dict[str, Any] = field(default_factory=dict)
    support_case_ids: List[str] = field(default_factory=list)
    confidence: float = 0.0
