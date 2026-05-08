from __future__ import annotations

from typing import Dict

from .retrieval import MemoryRetriever


class ContextCompiler:
    def __init__(self, retriever: MemoryRetriever):
        self.retriever = retriever

    def _is_hle_query(self, query_ctx: Dict[str, object]) -> bool:
        task_family = str(query_ctx.get("task_family", "")).strip().lower()
        benchmark = str((query_ctx.get("state_signature", {}) or {}).get("benchmark", "")).strip().lower()
        return task_family.startswith("hle::") or benchmark == "hle"

    def build_planner_context(self, query_ctx: Dict[str, object]) -> Dict[str, object]:
        is_hle = self._is_hle_query(query_ctx)
        is_spreadsheet = str(query_ctx.get("task_domain", "")).strip().lower() == "spreadsheet"
        templates = self.retriever.retrieve_plan_templates(query_ctx, top_k=1 if (is_hle or is_spreadsheet) else 3)
        skills = self.retriever.retrieve_procedural_skills(
            {**query_ctx, "stage": "planner"},
            stage="planner",
            top_k=1 if (is_hle or is_spreadsheet) else 3,
        )
        guards = self.retriever.retrieve_failure_guards(
            {**query_ctx, "stage": "planner"},
            stage="planner",
            top_k=2 if is_hle else (3 if is_spreadsheet else 5),
        )
        episodes = self.retriever.retrieve_episode_cases(
            {**query_ctx, "stage": "planner"},
            stage="planner",
            top_k=1 if (is_hle or is_spreadsheet) else 2,
            exclude_task_id=str(query_ctx.get("task_id", "")) or None,
        )
        return {
            "task_summary": query_ctx.get("user_goal_signature", {}),
            "active_plan_templates": templates,
            "active_procedural_skills": skills,
            "active_failure_guards": guards,
            "episodic_exemplars": episodes[:1] if is_spreadsheet else episodes[:2],
        }

    def build_executor_context(self, query_ctx: Dict[str, object], current_subgoal: str) -> Dict[str, object]:
        is_hle = self._is_hle_query(query_ctx)
        is_spreadsheet = str(query_ctx.get("task_domain", "")).strip().lower() == "spreadsheet"
        skills = self.retriever.retrieve_procedural_skills(
            {**query_ctx, "stage": "executor"},
            stage="executor",
            top_k=1 if (is_hle or is_spreadsheet) else 3,
        )
        if is_spreadsheet and not skills:
            skills = self.retriever.retrieve_procedural_skills(
                {**query_ctx, "stage": "planner"},
                stage="planner",
                top_k=1,
            )
        guards = self.retriever.retrieve_failure_guards(
            {**query_ctx, "stage": "executor"},
            stage="executor",
            top_k=2 if is_hle else (4 if is_spreadsheet else 6),
        )
        primary_skill = skills[0] if skills else None
        supporting_skills = skills[1:2] if is_hle else ([] if is_spreadsheet else (skills[1:3] if len(skills) > 1 else []))
        layered_guards = {
            "api_correctness": [],
            "data_boundary": [],
            "task_logic": [],
        }
        for guard in guards:
            text = f"{guard.anti_pattern} {guard.constraint} {guard.rationale}".lower()
            if any(token in text for token in ["cell", "values_only", "coordinate", "range", "openpyxl", "attributeerror", "syntax"]):
                layered_guards["api_correctness"].append(guard)
            elif any(token in text for token in ["header", "row", "date", "type conversion", "first row"]):
                layered_guards["data_boundary"].append(guard)
            else:
                layered_guards["task_logic"].append(guard)
        required_postchecks = []
        applicability_checks = []
        required_lookup_order = []
        required_variables = []
        forbidden_patterns = []
        for skill in ([primary_skill] if primary_skill is not None else []) + supporting_skills:
            applicability_checks.extend(skill.applicability_checks or skill.preconditions)
            required_lookup_order.extend(skill.required_lookup_order)
            required_variables.extend(skill.required_variables)
            forbidden_patterns.extend(skill.forbidden_patterns)
            required_postchecks.extend(skill.postchecks)
        return {
            "current_subgoal": current_subgoal,
            "primary_procedure": primary_skill,
            "supporting_procedures": supporting_skills,
            "applicability_checks": list(dict.fromkeys(applicability_checks))[:6],
            "required_lookup_order": list(dict.fromkeys(required_lookup_order))[:6],
            "required_variables": list(dict.fromkeys(required_variables))[:6],
            "step_invariants": (primary_skill.invariants if primary_skill else []),
            "forbidden_patterns": list(dict.fromkeys(forbidden_patterns))[:6],
            "layered_guards": layered_guards,
            "required_postchecks": list(dict.fromkeys(required_postchecks))[:8],
        }

    def build_repair_context(
        self,
        query_ctx: Dict[str, object],
        failure_signature: str,
        verifier_feedback: str,
    ) -> Dict[str, object]:
        is_hle = self._is_hle_query(query_ctx)
        is_spreadsheet = str(query_ctx.get("task_domain", "")).strip().lower() == "spreadsheet"
        operators = self.retriever.retrieve_repair_operators(
            {**query_ctx, "stage": "repair"},
            failure_signature,
            top_k=1 if (is_hle or is_spreadsheet) else 3,
        )
        guards = self.retriever.retrieve_failure_guards(
            {**query_ctx, "stage": "repair"},
            stage="repair",
            top_k=1 if is_hle else (3 if is_spreadsheet else 4),
        )
        exemplars = self.retriever.retrieve_episode_cases(
            {**query_ctx, "stage": "repair"},
            stage="repair",
            top_k=1,
            exclude_task_id=str(query_ctx.get("task_id", "")) or None,
        )
        primary_operator = operators[0] if operators else None
        return {
            "failure_signature": failure_signature,
            "primary_operator": primary_operator,
            "supporting_operators": [] if is_spreadsheet else (operators[1:3] if len(operators) > 1 else []),
            "patch_rules": list(dict.fromkeys((primary_operator.patch_rules if primary_operator else [])))[:6],
            "must_preserve": list(dict.fromkeys((primary_operator.must_preserve if primary_operator else [])))[:6],
            "forbidden_patterns": list(dict.fromkeys((primary_operator.forbidden_patterns if primary_operator else [])))[:6],
            "repair_guards": guards,
            "verifier_feedback": verifier_feedback,
            "repair_exemplar": exemplars[0] if exemplars else None,
        }
