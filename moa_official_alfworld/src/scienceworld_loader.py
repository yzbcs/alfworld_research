from __future__ import annotations

from typing import Any, Dict, List, Sequence


DEFAULT_TASKS: List[str] = [
    "boil",
    "change-the-state-of-matter-of",
    "chemistry-mix",
    "chemistry-mix-paint-secondary-color",
    "chemistry-mix-paint-tertiary-color",
    "find-animal",
    "find-living-thing",
    "find-non-living-thing",
    "find-plant",
    "freeze",
    "grow-fruit",
    "grow-plant",
    "identify-life-stages-1",
    "identify-life-stages-2",
    "inclined-plane-determine-angle",
    "inclined-plane-friction-named-surfaces",
    "inclined-plane-friction-unnamed-surfaces",
    "lifespan-longest-lived",
    "lifespan-longest-lived-then-shortest-lived",
    "lifespan-shortest-lived",
    "measure-melting-point-known-substance",
    "measure-melting-point-unknown-substance",
    "melt",
    "mendelian-genetics-known-plant",
    "mendelian-genetics-unknown-plant",
    "power-component",
    "power-component-renewable-vs-nonrenewable-energy",
    "test-conductivity",
    "test-conductivity-of-unknown-substances",
    "use-thermometer",
]


def _infer_operation_family(task_name: str) -> List[str]:
    lower = task_name.lower()
    ops: List[str] = ["OBSERVE"]
    if any(token in lower for token in ["boil", "freeze", "melt", "heat", "thermal"]):
        ops.append("STATE_CHANGE")
    if any(token in lower for token in ["mix", "paint"]):
        ops.append("MIX")
    if any(token in lower for token in ["measure", "thermometer"]):
        ops.append("MEASURE")
    if any(token in lower for token in ["conduct", "test", "power"]):
        ops.append("TEST")
    if any(token in lower for token in ["grow", "life", "lifespan"]):
        ops.append("BIOLOGY")
    if any(token in lower for token in ["inclined-plane", "angle", "friction"]):
        ops.append("PHYSICS")
    return list(dict.fromkeys(ops))


def build_tasks(
    env,
    task_names: Sequence[str] | None = None,
    split: str = "dev",
    variations_per_task: int = 2,
    limit: int | None = None,
) -> List[Dict[str, Any]]:
    selected = [str(item).strip() for item in (task_names or DEFAULT_TASKS) if str(item).strip()]
    split = str(split or "dev").strip().lower()
    tasks: List[Dict[str, Any]] = []

    for task_name in selected:
        env.load(task_name, 0, "easy")
        if split == "train":
            variations = list(env.getVariationsTrain())
        elif split == "test":
            variations = list(env.getVariationsTest())
        else:
            variations = list(env.getVariationsDev())
        if not variations:
            max_variations = int(env.getMaxVariations(task_name))
            variations = list(range(max_variations))
        for variation_idx in variations[: max(1, int(variations_per_task))]:
            tasks.append(
                {
                    "id": f"{task_name}/variation-{variation_idx}",
                    "benchmark": "ScienceWorld",
                    "split": split,
                    "task_name": task_name,
                    "variation_idx": int(variation_idx),
                    "task_family": task_name,
                    "operation_family": _infer_operation_family(task_name),
                    "state_signature": {
                        "task_name": task_name,
                        "variation_idx": int(variation_idx),
                        "split": split,
                    },
                }
            )
    if limit is not None and int(limit) > 0:
        return tasks[: int(limit)]
    return tasks


def parse_task_names(value: str | Sequence[str] | None) -> List[str]:
    if value is None:
        return list(DEFAULT_TASKS)
    if isinstance(value, str):
        return [item.strip() for item in value.split(",") if item.strip()]
    return [str(item).strip() for item in value if str(item).strip()]
