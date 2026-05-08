from __future__ import annotations


def render_repair_memory(context: dict) -> str:
    sections = ["[REPAIR MEMORY]", f"Detected failure signature:\n- {context.get('failure_signature', '')}"]
    primary = context.get("primary_operator")
    if primary is not None:
        sections.append("")
        sections.append("Primary repair template:")
        sections.append(f"- {primary.name}: {' | '.join(primary.repair_actions[:6])}")
    patch_rules = context.get("patch_rules", [])
    if patch_rules:
        sections.append("")
        sections.append("Patch rules:")
        sections.extend(f"- {item}" for item in patch_rules[:6])
    must_preserve = context.get("must_preserve", [])
    if must_preserve:
        sections.append("")
        sections.append("Must preserve:")
        sections.extend(f"- {item}" for item in must_preserve[:6])
    forbidden_patterns = context.get("forbidden_patterns", [])
    if forbidden_patterns:
        sections.append("")
        sections.append("Forbidden during repair:")
        sections.extend(f"- {item}" for item in forbidden_patterns[:6])
    operators = context.get("supporting_operators", [])
    if operators:
        sections.append("")
        sections.append("Supporting repair operators:")
        for item in operators:
            sections.append(f"- {item.name}: {' | '.join(item.repair_actions[:4])}")
    guards = context.get("repair_guards", [])
    if guards:
        sections.append("")
        sections.append("Repair guards:")
        for item in guards:
            sections.append(f"- avoid {item.anti_pattern}; enforce {item.constraint}")
    feedback = context.get("verifier_feedback")
    if feedback:
        sections.extend(["", "Verifier feedback:", str(feedback)])
    exemplar = context.get("repair_exemplar")
    if exemplar is not None:
        sections.extend(["", "Repair exemplar:", f"- {exemplar.task_id}: {exemplar.postmortem[:220]}"])
    return "\n".join(sections).strip() + "\n\n"
