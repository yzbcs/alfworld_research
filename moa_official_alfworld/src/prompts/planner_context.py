from __future__ import annotations


def render_planner_memory(context: dict) -> str:
    sections: list[str] = [
        "[PLANNING MEMORY]",
        "Use retrieved memory with clear provenance and only when the applicability checks match.",
        "1. plan templates define reusable plan skeletons",
        "2. procedural skills define ordered control requirements",
        "3. failure guards define what to avoid",
        "4. episodic exemplars are supporting references only",
        "",
    ]
    templates = context.get("active_plan_templates", [])
    if templates:
        sections.append("[PLANNING TEMPLATES]")
        for item in templates:
            sections.append(f"- {item.name}: {' | '.join(item.plan_outline[:4])}")
    skills = context.get("active_procedural_skills", [])
    if skills:
        sections.append("")
        sections.append("[STRUCTURED PROCEDURES]")
        for item in skills:
            sections.append(f"- {item.name}: mode={item.execution_mode}")
            if item.applicability_checks:
                sections.append(f"  apply when: {' | '.join(item.applicability_checks[:3])}")
            if item.required_lookup_order:
                sections.append(f"  ordered steps: {' | '.join(item.required_lookup_order[:4])}")
            if item.required_variables:
                sections.append(f"  required variables: {' | '.join(item.required_variables[:4])}")
            sections.append(f"  core procedure: {' | '.join(item.procedure_steps[:4])}")
            if item.forbidden_patterns:
                sections.append(f"  avoid: {' | '.join(item.forbidden_patterns[:3])}")
            if item.postchecks:
                sections.append(f"  verify: {' | '.join(item.postchecks[:3])}")
    guards = context.get("active_failure_guards", [])
    if guards:
        sections.append("")
        sections.append("[FAILURE GUARDS]")
        for item in guards:
            sections.append(f"- {item.name}: avoid {item.anti_pattern}; enforce {item.constraint}")
    episodes = context.get("episodic_exemplars", [])
    if episodes:
        sections.append("")
        sections.append("[OPTIONAL PRIOR EPISODES]")
        for item in episodes[:2]:
            sections.append(f"- {item.task_id}: evidence only; do not copy literals blindly. {item.postmortem[:200]}")
    return "\n".join(sections).strip() + "\n\n"
