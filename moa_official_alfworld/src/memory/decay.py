from __future__ import annotations

from .store import MemoryStore


def apply_decay(store: MemoryStore) -> None:
    for bucket_name in ["plan_templates", "failure_guards", "procedural_skills", "repair_operators", "episode_cases"]:
        for item in getattr(store, bucket_name).values():
            if hasattr(item, "harm_rate") and item.harm_rate > 0.25:
                item.active = False
            if getattr(item, "usage_count", 0) > 10:
                total = max(getattr(item, "win_count", 0) + getattr(item, "loss_count", 0), 1)
                success_rate = getattr(item, "win_count", 0) / total
                if success_rate < 0.45:
                    item.confidence = max(0.0, item.confidence - 0.1)
