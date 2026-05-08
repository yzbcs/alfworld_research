from __future__ import annotations


def render_executor_memory(context: dict) -> str:
    sections = ["[EXECUTION MEMORY]", f"Current subgoal:\n- {context.get('current_subgoal', '')}"]
    skill = context.get("primary_procedure")
    if skill is not None:
        sections.extend(
            [
                "",
                "Primary execution template:",
                f"- mode: {skill.execution_mode}",
            ]
        )
        for item in context.get("applicability_checks", [])[:4]:
            sections.append(f"- apply only when: {item}")
        for item in context.get("required_lookup_order", [])[:5]:
            sections.append(f"- preserve lookup order: {item}")
        for item in context.get("required_variables", [])[:5]:
            sections.append(f"- keep intermediate variable: {item}")
        for step in skill.procedure_steps[:6]:
            sections.append(f"- step: {step}")
    supporting = context.get("supporting_procedures", [])
    if supporting:
        sections.extend(["", "Supporting procedures:"])
        for item in supporting:
            sections.append(f"- {item.name}: {' | '.join(item.procedure_steps[:4])}")
    invariants = context.get("step_invariants", [])
    if invariants:
        sections.extend(["", "Required invariants:", *(f"- {item}" for item in invariants[:6])])
    forbidden_patterns = context.get("forbidden_patterns", [])
    if forbidden_patterns:
        sections.extend(["", "Forbidden patterns:", *(f"- {item}" for item in forbidden_patterns[:6])])
    layered_guards = context.get("layered_guards", {})
    for label, guards in [
        ("API correctness guards", layered_guards.get("api_correctness", [])),
        ("Data-boundary guards", layered_guards.get("data_boundary", [])),
        ("Task-logic guards", layered_guards.get("task_logic", [])),
    ]:
        if guards:
            sections.extend(["", f"{label}:"])
            sections.extend(f"- avoid {item.anti_pattern}; enforce {item.constraint}" for item in guards[:4])
    postchecks = context.get("required_postchecks", [])
    if postchecks:
        sections.extend(["", "Required postchecks:", *(f"- {item}" for item in postchecks[:6])])
    return "\n".join(sections).strip() + "\n\n"
