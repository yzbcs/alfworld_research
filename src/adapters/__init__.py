from __future__ import annotations

from typing import Protocol


class SkillInjector(Protocol):
    """将方法特定的技能注入到 planner/executor/repair prompt 中。"""

    def inject_planner_memory(self, task: dict, observation: str) -> str:
        """返回注入到 planner prompt 的技能文本。Round 0 时返回空字符串。"""
        ...

    def inject_executor_memory(self, task: dict, plan: dict, admissible_commands: list[str]) -> str:
        """返回注入到 executor prompt 的技能文本。"""
        ...

    def inject_repair_memory(self, task: dict, history: list[dict]) -> str:
        """返回注入到 repair prompt 的技能文本。"""
        ...
