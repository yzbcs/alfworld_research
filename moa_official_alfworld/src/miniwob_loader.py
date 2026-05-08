from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence


DEFAULT_NOSEARCH_ENVS: List[str] = [
    "click-button",
    "click-button-sequence",
    "click-checkboxes",
    "click-dialog",
    "click-dialog-2",
    "click-link",
    "click-option",
    "click-tab",
    "click-tab-2",
    "choose-list",
    "enter-password",
    "enter-text",
    "enter-time",
    "focus-text",
]


def _infer_operation_family(env_name: str) -> List[str]:
    lower = env_name.lower()
    ops: List[str] = []
    if any(token in lower for token in ["enter", "password", "text", "focus", "login"]):
        ops.append("TYPE")
    if any(token in lower for token in ["click", "choose", "dialog", "tab", "link", "checkbox", "option"]):
        ops.append("CLICK")
    if "sequence" in lower:
        ops.append("SEQUENCE")
    if "checkbox" in lower:
        ops.append("MULTI_SELECT")
    if "tab" in lower or "option" in lower or "choose" in lower:
        ops.append("SELECT")
    if not ops:
        ops.append("GENERAL")
    return list(dict.fromkeys(ops))


def build_nosearch_tasks(
    env_names: Sequence[str] | None = None,
    seeds_per_env: int = 16,
    seed_start: int = 0,
    limit: int | None = None,
) -> List[Dict[str, Any]]:
    names = [str(item).strip() for item in (env_names or DEFAULT_NOSEARCH_ENVS) if str(item).strip()]
    tasks: List[Dict[str, Any]] = []
    for env_name in names:
        for offset in range(max(1, int(seeds_per_env))):
            seed = int(seed_start) + offset
            tasks.append(
                {
                    "id": f"{env_name}/seed-{seed}",
                    "benchmark": "MiniWoB++",
                    "split": "nosearch",
                    "env_name": env_name,
                    "env_id": f"miniwob/{env_name}-v1",
                    "seed": seed,
                    "task_family": env_name,
                    "operation_family": _infer_operation_family(env_name),
                    "state_signature": {
                        "env_name": env_name,
                        "seed": seed,
                    },
                }
            )
    if limit is not None and int(limit) > 0:
        return tasks[: int(limit)]
    return tasks


def parse_env_names(value: str | Sequence[str] | None) -> List[str]:
    if value is None:
        return list(DEFAULT_NOSEARCH_ENVS)
    if isinstance(value, str):
        return [item.strip() for item in value.split(",") if item.strip()]
    return [str(item).strip() for item in value if str(item).strip()]


def group_tasks_by_env(tasks: Iterable[Dict[str, Any]]) -> Dict[str, List[Dict[str, Any]]]:
    grouped: Dict[str, List[Dict[str, Any]]] = {}
    for task in tasks:
        grouped.setdefault(str(task["env_name"]), []).append(task)
    return grouped
