from __future__ import annotations

from dataclasses import asdict
from typing import Any, Dict, List

from .objects import (
    EpisodeCase,
    FailureGuard,
    FailureGuardCandidate,
    PlanTemplate,
    ProtoMemoryCandidate,
    ProceduralSkill,
    ProceduralSkillCandidate,
    RepairOperator,
    RepairOperatorCandidate,
)


class MemoryStore:
    def __init__(self) -> None:
        self.plan_templates: Dict[str, PlanTemplate] = {}
        self.episode_cases: Dict[str, EpisodeCase] = {}
        self.failure_guards: Dict[str, FailureGuard] = {}
        self.procedural_skills: Dict[str, ProceduralSkill] = {}
        self.repair_operators: Dict[str, RepairOperator] = {}
        self.failure_guard_candidates: Dict[str, FailureGuardCandidate] = {}
        self.procedural_skill_candidates: Dict[str, ProceduralSkillCandidate] = {}
        self.repair_operator_candidates: Dict[str, RepairOperatorCandidate] = {}
        self.proto_memory_candidates: Dict[str, ProtoMemoryCandidate] = {}

    def load_all(self) -> Dict[str, Dict[str, Any]]:
        return {
            "plan_templates": self.plan_templates,
            "episode_cases": self.episode_cases,
            "failure_guards": self.failure_guards,
            "procedural_skills": self.procedural_skills,
            "repair_operators": self.repair_operators,
            "failure_guard_candidates": self.failure_guard_candidates,
            "procedural_skill_candidates": self.procedural_skill_candidates,
            "repair_operator_candidates": self.repair_operator_candidates,
            "proto_memory_candidates": self.proto_memory_candidates,
        }

    def save_object(self, obj: Any) -> None:
        if isinstance(obj, PlanTemplate):
            self.plan_templates[obj.memory_id] = obj
        elif isinstance(obj, EpisodeCase):
            self.episode_cases[obj.memory_id] = obj
        elif isinstance(obj, FailureGuard):
            self.failure_guards[obj.memory_id] = obj
        elif isinstance(obj, ProceduralSkill):
            self.procedural_skills[obj.memory_id] = obj
        elif isinstance(obj, RepairOperator):
            self.repair_operators[obj.memory_id] = obj
        elif isinstance(obj, FailureGuardCandidate):
            self.failure_guard_candidates[obj.candidate_id] = obj
        elif isinstance(obj, ProceduralSkillCandidate):
            self.procedural_skill_candidates[obj.candidate_id] = obj
        elif isinstance(obj, RepairOperatorCandidate):
            self.repair_operator_candidates[obj.candidate_id] = obj
        elif isinstance(obj, ProtoMemoryCandidate):
            self.proto_memory_candidates[obj.candidate_id] = obj
        else:
            raise TypeError(f"Unsupported memory object: {type(obj)!r}")

    def update_stats(self, memory_id: str, delta: Dict[str, Any]) -> None:
        obj = self.get(memory_id)
        if obj is None:
            return
        for key, value in delta.items():
            if hasattr(obj, key):
                setattr(obj, key, value)

    def list_by_type(self, obj_type: str) -> List[Any]:
        mapping = self.load_all()
        return list(mapping.get(obj_type, {}).values())

    def get(self, memory_id: str) -> Any | None:
        for bucket in self.load_all().values():
            if memory_id in bucket:
                return bucket[memory_id]
        return None

    def export_items(self) -> Dict[str, List[Dict[str, Any]]]:
        exported: Dict[str, List[Dict[str, Any]]] = {}
        for key, bucket in self.load_all().items():
            exported[key] = [asdict(item) for item in bucket.values()]
        return exported
