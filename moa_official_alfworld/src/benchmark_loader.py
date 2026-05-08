"""
ClawBench Benchmark Loader

从 claw-bench-official 加载任务，适配 MoA-Evo-T2S 框架
"""

import os
import json
try:
    import tomllib  # Python 3.11+
except ImportError:
    try:
        import tomli as tomllib  # type: ignore[no-redef]
    except ImportError:
        tomllib = None  # type: ignore[assignment]
from pathlib import Path
from typing import List, Dict, Optional


class ClawBenchLoader:
    """
    加载 claw-bench-official 任务

    任务格式：
    - task.toml: 任务元信息
    - instruction.md: 任务描述
    - environment/: 环境文件
    - solution/: 参考解决方案
    - verifier/: 验证脚本
    """

    BENCHMARK_PATH = "/home/admin32/as/AwesomeSkill-main/work/nanopro/benchmarks/claw-bench-official"

    # 选择加载的领域
    DOMAINS = [
        "code-assistance",
        "calendar",
        "data-analysis",
        "debugging",
        "file-operations",
        "document-editing",
    ]

    def __init__(self, domain: Optional[str] = None, max_tasks_per_domain: int = 5):
        self.domain = domain
        self.max_tasks_per_domain = max_tasks_per_domain

    def load_tasks(self) -> List[Dict]:
        """加载所有任务"""
        tasks = []
        domains = [self.domain] if self.domain else self.DOMAINS

        for domain in domains:
            domain_tasks = self._load_domain_tasks(domain)
            tasks.extend(domain_tasks)

        return tasks

    def _load_domain_tasks(self, domain: str) -> List[Dict]:
        """加载单个领域的任务"""
        tasks = []
        domain_path = Path(self.BENCHMARK_PATH) / "tasks" / domain

        if not domain_path.exists():
            print(f"[Warning] Domain path not found: {domain_path}")
            return tasks

        # 遍历该领域下的所有任务
        task_dirs = sorted(domain_path.glob("*/"))
        for task_dir in task_dirs[:self.max_tasks_per_domain]:
            if not task_dir.is_dir():
                continue

            task = self._load_single_task(task_dir, domain)
            if task:
                tasks.append(task)

        return tasks

    def _load_single_task(self, task_dir: Path, domain: str) -> Optional[Dict]:
        """加载单个任务"""
        # 读取 task.toml
        task_toml_path = task_dir / "task.toml"
        if not task_toml_path.exists():
            return None

        try:
            if tomllib is None:
                raise RuntimeError("tomllib/tomli unavailable")
            task_config = tomllib.loads(task_toml_path.read_text())
        except Exception as e:
            print(f"[Warning] Failed to load task.toml: {task_dir}")
            return None

        # 读取 instruction.md
        instruction_path = task_dir / "instruction.md"
        instruction = ""
        if instruction_path.exists():
            instruction = instruction_path.read_text()

        # 检查 environment 目录
        env_path = task_dir / "environment"
        has_workspace = env_path.exists() and (env_path / "workspace").exists()

        return {
            "id": task_config.get("id", task_dir.name),
            "title": task_config.get("title", ""),
            "domain": domain,
            "level": task_config.get("level", "L2"),
            "instruction": instruction,
            "instruction_only": instruction,  # 用于 MoA-Evo-T2S
            "timeout": task_config.get("timeout", 180),
            "capabilities": task_config.get("capabilities", []),
            "skills_allowed": task_config.get("skills_allowed", True),
            "has_workspace": has_workspace,
            "task_path": str(task_dir),
        }

    def get_tasks_by_level(self, tasks: List[Dict], level: str) -> List[Dict]:
        """按难度筛选任务"""
        return [t for t in tasks if t.get("level") == level]

    def save(self, tasks: List[Dict], path: str):
        """保存任务到文件"""
        with open(path, 'w', encoding='utf-8') as f:
            json.dump({
                "num_tasks": len(tasks),
                "tasks": tasks
            }, f, indent=2, ensure_ascii=False)


if __name__ == "__main__":
    # 测试加载
    loader = ClawBenchLoader(domain="code-assistance", max_tasks_per_domain=5)
    tasks = loader.load_tasks()

    print(f"Loaded {len(tasks)} tasks")
    for task in tasks:
        print(f"  [{task['id']}] {task['domain']} - {task['title']}")
        print(f"    Level: {task['level']}, Has Workspace: {task['has_workspace']}")
