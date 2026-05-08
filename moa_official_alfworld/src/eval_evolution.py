"""
MoA-Evo-T2S multi-round evolution evaluation on a small ClawBench subset.
"""

import argparse
import json
import os
import re
import signal
import subprocess
import sys
import time
import tempfile
from collections import defaultdict
from datetime import datetime
from pathlib import Path

sys.path.insert(0, os.path.dirname(__file__))

from benchmark_loader import ClawBenchLoader
from moa_evo_t2s import LLMClient, MoAEvoT2S, Trajectory
from skill_library import Skill, SkillExtractor, SkillLibrary


class TimeoutRetryLLMClient:
    """LLM client wrapper with per-call timeout and retry."""

    def __init__(
        self,
        api_key: str | None = None,
        model: str = "glm-4-flash",
        timeout_seconds: int = 90,
        max_retries: int = 2,
        backoff_base: float = 2.0,
    ):
        self._base_client = LLMClient(api_key=api_key, model=model)
        self.model = model
        self.timeout_seconds = timeout_seconds
        self.max_retries = max_retries
        self.backoff_base = backoff_base

    def call(
        self,
        system: str,
        user: str,
        max_tokens: int = 512,
        temperature: float = 0.3,
    ) -> tuple[str, int]:
        last_error: Exception | None = None

        for attempt in range(1, self.max_retries + 1):
            try:
                return self._call_with_timeout(system, user, max_tokens, temperature)
            except Exception as exc:  # noqa: BLE001
                last_error = exc

            if attempt < self.max_retries:
                sleep_seconds = self.backoff_base ** (attempt - 1)
                print(
                    "  [Retry "
                    f"{attempt}/{self.max_retries}] "
                    f"{type(last_error).__module__}.{type(last_error).__name__}: "
                    f"{str(last_error)[:200]}"
                )
                time.sleep(sleep_seconds)

        if last_error is not None:
            raise last_error
        raise RuntimeError("LLM call failed without a captured exception")

    def _call_with_timeout(
        self,
        system: str,
        user: str,
        max_tokens: int,
        temperature: float,
    ) -> tuple[str, int]:
        def _handle_timeout(signum, frame):  # noqa: ARG001
            raise TimeoutError(f"LLM call timed out after {self.timeout_seconds}s")

        previous_handler = signal.getsignal(signal.SIGALRM)
        signal.signal(signal.SIGALRM, _handle_timeout)
        signal.alarm(self.timeout_seconds)
        try:
            return self._base_client.call(system, user, max_tokens, temperature)
        finally:
            signal.alarm(0)
            signal.signal(signal.SIGALRM, previous_handler)


def load_subset(domains: list[str], tasks_per_domain: int) -> list[dict]:
    tasks = []
    for domain in domains:
        loader = ClawBenchLoader(domain=domain, max_tasks_per_domain=tasks_per_domain)
        tasks.extend(loader.load_tasks())
    return tasks


def filter_tasks_by_ids(tasks: list[dict], task_ids: list[str] | None) -> list[dict]:
    if not task_ids:
        return tasks
    wanted = set(task_ids)
    return [task for task in tasks if task.get("id") in wanted]


def apply_task_skill_map(tasks: list[dict], mapping: dict | None) -> list[dict]:
    if not mapping:
        return tasks
    updated = []
    for task in tasks:
        task_id = task.get("id")
        extra = mapping.get(task_id) or {}
        if extra:
            merged = dict(task)
            if "forced_skill_ids" in extra:
                merged["forced_skill_ids"] = list(extra["forced_skill_ids"])
            if "repair_skill_ids" in extra:
                merged["repair_skill_ids"] = list(extra["repair_skill_ids"])
            updated.append(merged)
        else:
            updated.append(task)
    return updated


class EvoEvaluator:
    """Multi-round evaluator with a shared evolving skill library."""
    TEXT_PREVIEW_SUFFIXES = {
        ".py", ".json", ".txt", ".md", ".csv", ".tsv", ".yaml", ".yml", ".xml", ".sql", ".html"
    }
    MAX_CONTEXT_FILE_BYTES = 24_000
    VERIFIER_REPAIR_SYSTEM = (
        "You are a repair pass for structured file generation tasks. "
        "You will receive the task, the current draft output, and verifier failures. "
        "Rewrite the final output file so it satisfies the verifier. "
        "Return only one fenced block for the target file, with no explanation."
    )

    SEEDED_WORKSPACE_FILES = {
        "code-001": {
            "calculator.py": '''class Calculator:
    def add(self, a, b):
        return a + b

    def subtract(self, a, b):
        return a - b

    def multiply(self, a, b):
        return a * b

    def divide(self, a, b):
        if b == 0:
            raise ValueError("Cannot divide by zero")
        return a / b
''',
        },
        "code-003": {
            "utils.py": '''def clamp(value, minimum, maximum):
    if value < minimum:
        return minimum
    if value > maximum:
        return maximum
    return value

def flatten(items):
    result = []
    for group in items:
        for item in group:
            result.append(item)
    return result

def merge_dicts(left, right):
    merged = dict(left)
    merged.update(right)
    return merged

def truncate(text, limit):
    if len(text) <= limit:
        return text
    return text[: max(0, limit - 3)] + "..."

def safe_divide(a, b):
    if b == 0:
        return None
    return a / b
''',
        },
        "debug-001": {
            "buggy.py": '''def greet(name):
    if name == "World"
        return "Hello, World!"
    return f"Hi, {name}!"

def calculate_sum(values):
    total = 0
    for value in values:
        total += value
      return total

def format_output(values):
    result = "Output: " + ", ".join(str(v) for v in values
    return result

def main():
    print(greet("World"))
    print(f"Sum: {calculate_sum([1, 2, 3, 4, 5])}")
    print(format_output([1, 2, 3, 4, 5]))

if __name__ == "__main__":
    main()
''',
        },
        "debug-002": {
            "calculator.py": '''def factorial(n):
    if n == 0:
        return 1
    result = 1
    for i in range(1, n):
        result *= i
    return result

def is_eligible(age, min_age):
    return age > min_age

def divide(a, b):
    if b == 0:
        return 0.0
    return a // b

def compute_stats(values):
    count = len(values)
    total = sum(values)
    average = divide(total, count) if count else 0.0
    return {
        "sum": total,
        "count": count,
        "average": average,
        "factorial_of_count": factorial(count),
    }
def check_eligibility(ages, min_age):
    return {age: is_eligible(age, min_age) for age in ages}
''',
        },
        "debug-003": {
            "processor.py": '''def get_user_name(user):
    """Extract the full name from a user dict."""
    return user["first_name"] + " " + user["last_name"]

def get_config_value(config, key):
    """Get a configuration value by key."""
    return config[key]

def get_first_element(items):
    """Get the first element from a list."""
    return items[0]

def process_records(records):
    results = []
    for record in records:
        results.append({
            "name": get_user_name(record.get("user")),
            "theme": get_config_value(record.get("settings", {}), "theme"),
            "primary_tag": get_first_element(record.get("tags", [])),
        })
    return results

def main():
    sample = [
        {"user": None, "settings": {}, "tags": []},
        {"user": {"first_name": "Alice", "last_name": "Smith"}, "settings": {"theme": "dark"}, "tags": ["admin"]},
    ]
    print(process_records(sample))

if __name__ == "__main__":
    main()
''',
        },
    }

    def __init__(
        self,
        api_key: str | None = None,
        timeout_seconds: int = 90,
        max_retries: int = 2,
        task_model: str = "glm-4-flash",
        skill_model: str | None = "glm-4-flash",
    ):
        self.client = TimeoutRetryLLMClient(
            api_key=api_key,
            model=task_model,
            timeout_seconds=timeout_seconds,
            max_retries=max_retries,
        )
        self.skill_client = TimeoutRetryLLMClient(
            api_key=api_key,
            model=skill_model or task_model,
            timeout_seconds=timeout_seconds,
            max_retries=max_retries,
        )
        self.framework = MoAEvoT2S(self.client, skill_client=self.skill_client)
        self.shared_skill_library = SkillLibrary(min_confidence=0.6)
        self.shared_extractor = SkillExtractor(self.skill_client)
        self.framework.skill_library = self.shared_skill_library
        self.framework.skill_extractor = self.shared_extractor
        self.rounds: list[dict] = []

    def _build_round_result(
        self,
        tasks: list[dict],
        round_num: int,
        trajectories: list[Trajectory],
        all_patches: list,
        lib_stats_before: dict,
    ) -> dict:
        success_count = sum(1 for t in trajectories if t.success)
        success_rate = success_count / len(tasks) if tasks else 0.0
        lib_stats_after = self.shared_skill_library.get_stats()
        domain_breakdown = defaultdict(lambda: {"success": 0, "failed": 0})
        for traj in trajectories:
            key = "success" if traj.success else "failed"
            domain_breakdown[traj.domain][key] += 1

        return {
            "round": round_num,
            "tasks": len(tasks),
            "success": success_count,
            "success_rate": success_rate,
            "patches": len(all_patches),
            "skill_library_stats_before": lib_stats_before,
            "skill_library_stats_after": lib_stats_after,
            "domain_breakdown": dict(domain_breakdown),
            "task_results": [
                {
                    "task_id": t.task_id,
                    "domain": t.domain,
                    "task_input": t.task_input,
                    "success": t.success,
                    "error": t.error,
                    "verifier_meta": getattr(t, "verifier_meta", None),
                    "step_types": t.step_types,
                    "final_answer": t.final_answer,
                    "trajectory": t.trajectory,
                }
                for t in trajectories
            ],
            "skills_detail": [
                {
                    "skill_id": sid,
                    "domain": s.domain,
                    "name": s.name,
                    "memory_type": s.memory_type,
                    "trigger": s.trigger,
                    "failure_pattern": s.failure_pattern,
                    "action_rule": s.action_rule,
                    "verification": s.verification,
                    "localization_hint": s.localization_hint,
                    "edit_intent": s.edit_intent,
                    "verifier_symptom": s.verifier_symptom,
                    "repair_action": s.repair_action,
                    "repair_template": s.repair_template,
                    "self_check": s.self_check,
                    "negative_signal": s.negative_signal,
                    "abstraction_level": s.abstraction_level,
                    "transfer_scope": s.transfer_scope,
                    "confidence": s.confidence,
                    "usage_count": s.usage_count,
                    "success_count": s.success_count,
                    "memory_score": s.memory_score,
                    "failure_streak": s.failure_streak,
                    "frozen": s.frozen,
                    "frozen_reason": s.frozen_reason,
                    "last_outcome": s.last_outcome,
                }
                for sid, s in self.shared_skill_library.skills.items()
            ],
        }

    def _seed_workspace_files_for_task(self, task: dict) -> dict[str, str]:
        return dict(self.SEEDED_WORKSPACE_FILES.get(task.get("id", ""), {}))

    def _prepare_workspace_snapshot(self, task: dict) -> dict[str, str]:
        task_path = Path(task.get("task_path", ""))
        setup_script = task_path / "environment" / "setup.sh"
        collected: dict[str, str] = {}

        if not setup_script.exists():
            return collected

        with tempfile.TemporaryDirectory(prefix=f"{task.get('id', 'task')}_ctx_") as tmpdir:
            workspace = Path(tmpdir) / "workspace"
            try:
                subprocess.run(
                    ["bash", str(setup_script), str(workspace)],
                    check=True,
                    capture_output=True,
                    text=True,
                    cwd=str(task_path),
                    timeout=120,
                )
            except subprocess.CalledProcessError:
                seeded_files = self._seed_workspace_files_for_task(task)
                if not seeded_files:
                    return collected
                workspace.mkdir(parents=True, exist_ok=True)
                for filename, content in seeded_files.items():
                    path = workspace / filename
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_text(content, encoding="utf-8")

            output_rel = self._infer_single_output_path(task)
            for path in sorted(workspace.rglob("*")):
                if not path.is_file():
                    continue
                rel = path.relative_to(workspace).as_posix()
                if output_rel and rel == output_rel.replace("workspace/", "", 1):
                    continue
                if path.suffix.lower() not in self.TEXT_PREVIEW_SUFFIXES:
                    continue
                if path.stat().st_size > self.MAX_CONTEXT_FILE_BYTES:
                    continue
                try:
                    collected[rel] = path.read_text(encoding="utf-8")
                except UnicodeDecodeError:
                    continue
        return collected

    def _augment_task_for_runtime(self, task: dict) -> dict:
        workspace_files = self._prepare_workspace_snapshot(task)
        seeded_files = self._seed_workspace_files_for_task(task)
        if not workspace_files and not seeded_files:
            return task
        context_lines = [task.get("instruction", ""), "", "## Workspace Files"]
        for filename, content in workspace_files.items():
            context_lines.append(f"### workspace/{filename}")
            context_lines.append(f"```{Path(filename).suffix.lstrip('.') or 'text'}")
            context_lines.append(content.rstrip())
            context_lines.append("```")
            context_lines.append("")
        for filename, content in seeded_files.items():
            if filename in workspace_files:
                continue
            context_lines.append(f"### workspace/{filename}")
            context_lines.append("```python")
            context_lines.append(content.rstrip())
            context_lines.append("```")
            context_lines.append("")
        enriched = dict(task)
        enriched["instruction"] = "\n".join(context_lines).strip()
        enriched["seed_workspace_files"] = seeded_files
        enriched["workspace_context_files"] = workspace_files
        return enriched

    def _preferred_fence_tags(self, target_rel: str) -> list[str]:
        suffix = Path(target_rel).suffix.lower()
        mapping = {
            ".py": ["python", "py"],
            ".json": ["json"],
            ".md": ["markdown", "md"],
            ".txt": ["text", "txt"],
            ".csv": ["csv"],
            ".tsv": ["tsv"],
            ".html": ["html"],
            ".xml": ["xml"],
            ".yaml": ["yaml", "yml"],
            ".yml": ["yaml", "yml"],
        }
        return mapping.get(suffix, [])

    def _extract_fenced_content(self, text: str, target_rel: str) -> list[str]:
        preferred_tags = self._preferred_fence_tags(target_rel)
        blocks: list[str] = []
        for tag in preferred_tags:
            blocks.extend(
                block.strip()
                for block in re.findall(rf"```{re.escape(tag)}\s+([\s\S]*?)```", text or "", flags=re.IGNORECASE)
                if block.strip()
            )
        if blocks:
            return blocks
        return [
            block.strip()
            for block in re.findall(r"```(?:[A-Za-z0-9_+-]+)?\s*([\s\S]*?)```", text or "", flags=re.IGNORECASE)
            if block.strip()
        ]

    def _infer_single_output_path(self, task: dict) -> str | None:
        instruction = task.get("instruction", "")
        save_matches = re.findall(r"Save[^\n`]*`(workspace/[^`]+)`", instruction, flags=re.IGNORECASE)
        file_matches = [m for m in save_matches if not m.endswith("/")]
        if len(set(file_matches)) == 1:
            return file_matches[0]
        return None

    def _can_verify_with_materialization(self, task: dict) -> bool:
        task_path = Path(task.get("task_path", ""))
        if not task_path.exists():
            return False
        if not (task_path / "verifier" / "test_output.py").exists():
            return False
        if not (task_path / "environment" / "setup.sh").exists():
            return False
        output_path = self._infer_single_output_path(task)
        return bool(output_path)

    def _materialize_and_verify(self, task: dict, final_answer: str) -> tuple[bool | None, dict]:
        if not self._can_verify_with_materialization(task):
            return None, {"mode": "unsupported"}

        target_rel = self._infer_single_output_path(task)
        content_blocks = self._extract_fenced_content(final_answer, target_rel or "")
        if not content_blocks:
            return False, {
                "mode": "verifier",
                "score": 0.0,
                "passed": False,
                "error": "no_fenced_output_block",
                "breakdown": {"pytest_score": 0.0, "pytest_details": ["No fenced output block found"]},
                "notes": "FAIL - 0/100 (no fenced output block)",
            }

        task_path = Path(task["task_path"])
        bench_tasks_root = task_path.parents[1]

        with tempfile.TemporaryDirectory(prefix=f"{task['id']}_") as tmpdir:
            workspace = Path(tmpdir) / "workspace"
            setup_script = task_path / "environment" / "setup.sh"
            try:
                subprocess.run(
                    ["bash", str(setup_script), str(workspace)],
                    check=True,
                    capture_output=True,
                    text=True,
                    cwd=str(task_path),
                    timeout=120,
                )
            except subprocess.CalledProcessError as exc:
                seeded_files = task.get("seed_workspace_files") or self._seed_workspace_files_for_task(task)
                if not seeded_files:
                    return False, {
                        "mode": "verifier",
                        "score": 0.0,
                        "passed": False,
                        "error": "setup_failed",
                        "breakdown": {"pytest_score": 0.0, "pytest_details": [exc.stderr[-4000:]]},
                        "notes": "FAIL - 0/100 (setup failed)",
                    }
                workspace.mkdir(parents=True, exist_ok=True)
                for filename, content in seeded_files.items():
                    path = workspace / filename
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_text(content, encoding="utf-8")

            target_path = Path(tmpdir) / target_rel
            target_path.parent.mkdir(parents=True, exist_ok=True)
            target_path.write_text(content_blocks[0] + "\n", encoding="utf-8")

            verifier = task_path / "verifier" / "test_output.py"
            proc = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "pytest",
                    str(verifier),
                    "-v",
                    f"--workspace={workspace}",
                    "--tb=short",
                    "-p",
                    "no:cacheprovider",
                ],
                capture_output=True,
                text=True,
                cwd=str(workspace),
                timeout=180,
            )

            output = proc.stdout + proc.stderr
            test_results: dict[str, tuple[bool, int]] = {}
            for line in output.splitlines():
                match = re.search(r'(?:test_\w+::)?(test_\w+)\s+(PASSED|FAILED)', line)
                if match:
                    test_name = match.group(1)
                    passed = match.group(2) == "PASSED"
                    test_results[test_name] = (passed, 1)

            if test_results:
                total_weight = len(test_results)
                passed_weight = sum(1 for passed, _ in test_results.values() if passed)
                pytest_score = (passed_weight / total_weight) * 100 if total_weight else 0.0
            else:
                pytest_score = 100.0 if proc.returncode == 0 else 0.0

            passed = pytest_score >= 60.0
            meta = {
                "mode": "verifier",
                "workspace": str(workspace),
                "target_path": str(target_path),
                "returncode": proc.returncode,
                "score": pytest_score,
                "passed": passed,
                "breakdown": {
                    "pytest_score": pytest_score,
                    "pytest_details": [],
                },
                "notes": f"{'PASS' if passed else 'FAIL'} - {pytest_score:.0f}/100",
                "stdout": proc.stdout[-4000:],
                "stderr": proc.stderr[-4000:],
            }
            return passed, meta

    def _apply_real_verification(self, tasks: list[dict], trajectories: list[Trajectory]) -> None:
        task_map = {task["id"]: task for task in tasks}
        for traj in trajectories:
            task = task_map.get(traj.task_id)
            if not task:
                continue
            result, meta = self._materialize_and_verify(task, traj.final_answer or "")
            setattr(traj, "verifier_meta", meta)
            if result is None:
                continue
            traj.success = bool(result)
            traj.error = None if result else meta.get("error") or meta.get("notes") or "Verifier failed"

    def _repair_failed_with_verifier(self, tasks: list[dict], trajectories: list[Trajectory]) -> None:
        task_map = {task["id"]: task for task in tasks}
        for traj in trajectories:
            if traj.success:
                continue
            task = task_map.get(traj.task_id)
            if not task or not self._can_verify_with_materialization(task):
                continue
            verifier_meta = getattr(traj, "verifier_meta", None) or {}
            failure_summary = "\n".join(
                part for part in [
                    verifier_meta.get("notes"),
                    verifier_meta.get("stdout"),
                    verifier_meta.get("stderr"),
                ] if part
            )[-5000:]
            if not failure_summary:
                continue
            target_rel = self._infer_single_output_path(task)
            output_contract = self.framework._build_output_contract(task.get("instruction", ""))
            user_prompt = (
                output_contract
                + "\n\n# Task\n"
                + task.get("instruction", "")
                + "\n\n# Current Draft Output\n"
                + (traj.final_answer or "")
                + "\n\n# Verifier Failures\n"
                + failure_summary
                + "\n\nRewrite the target file so the verifier failures are fixed."
            )
            try:
                repaired, _ = self.client.call(
                    self.VERIFIER_REPAIR_SYSTEM,
                    user_prompt,
                    max_tokens=2048,
                    temperature=0.2,
                )
            except Exception as exc:  # noqa: BLE001
                print(f"  [Repair:{traj.task_id}] skipped due to LLM error: {exc}")
                continue
            if not repaired.strip():
                continue
            new_result, new_meta = self._materialize_and_verify(task, repaired)
            if new_result is None:
                continue
            print(
                f"  [Repair:{traj.task_id}] "
                f"{verifier_meta.get('score', 0):.1f} -> {new_meta.get('score', 0):.1f}"
            )
            traj.final_answer = repaired
            traj.trajectory = [{"role": "assistant", "content": repaired}]
            setattr(traj, "verifier_meta", new_meta)
            setattr(traj, "repaired_from_failure", True)
            traj.success = bool(new_result)
            traj.error = None if new_result else new_meta.get("error") or new_meta.get("notes") or "Verifier failed"

    def restore_from_rounds(self, rounds: list[dict]) -> None:
        self.rounds = list(rounds)
        self.shared_skill_library.clear()
        if not rounds:
            return

        latest = rounds[-1]
        for item in latest.get("skills_detail", []):
            skill = Skill(
                skill_id=item["skill_id"],
                name=item.get("name", ""),
                memory_type=item.get("memory_type", "plan_seed"),
                trigger=item.get("trigger", ""),
                failure_pattern=item.get("failure_pattern", ""),
                action_rule=item.get("action_rule", ""),
                verification=item.get("verification", ""),
                localization_hint=item.get("localization_hint", []),
                edit_intent=item.get("edit_intent", ""),
                verifier_symptom=item.get("verifier_symptom", ""),
                repair_action=item.get("repair_action", ""),
                repair_template=item.get("repair_template", []),
                self_check=item.get("self_check", []),
                negative_signal=item.get("negative_signal", []),
                abstraction_level=item.get("abstraction_level", "pattern-level"),
                transfer_scope=item.get("transfer_scope", []),
                domain=item.get("domain", ""),
                confidence=float(item.get("confidence", 0.0)),
                usage_count=int(item.get("usage_count", 0)),
                success_count=int(item.get("success_count", 0)),
                memory_score=float(item.get("memory_score", item.get("confidence", 0.0))),
                failure_streak=int(item.get("failure_streak", 0)),
                frozen=bool(item.get("frozen", False)),
                frozen_reason=item.get("frozen_reason", ""),
                last_outcome=item.get("last_outcome", ""),
            )
            self.shared_skill_library.add_skill(skill, library="general")

    def load_seed_skills(self, skills_payload: list[dict]) -> None:
        for item in skills_payload:
            skill = Skill(
                skill_id=item["skill_id"],
                name=item.get("name", ""),
                memory_type=item.get("memory_type", "plan_seed"),
                trigger=item.get("trigger", ""),
                failure_pattern=item.get("failure_pattern", ""),
                action_rule=item.get("action_rule", ""),
                verification=item.get("verification", ""),
                localization_hint=item.get("localization_hint", []),
                edit_intent=item.get("edit_intent", ""),
                verifier_symptom=item.get("verifier_symptom", ""),
                repair_action=item.get("repair_action", ""),
                repair_template=item.get("repair_template", []),
                self_check=item.get("self_check", []),
                negative_signal=item.get("negative_signal", []),
                abstraction_level=item.get("abstraction_level", "pattern-level"),
                transfer_scope=item.get("transfer_scope", []),
                domain=item.get("domain", ""),
                confidence=float(item.get("confidence", 0.9)),
                usage_count=int(item.get("usage_count", 0)),
                success_count=int(item.get("success_count", 0)),
                memory_score=float(item.get("memory_score", item.get("confidence", 0.9))),
                failure_streak=int(item.get("failure_streak", 0)),
                frozen=bool(item.get("frozen", False)),
                frozen_reason=item.get("frozen_reason", ""),
                last_outcome=item.get("last_outcome", ""),
                source_patches=item.get("source_patches", []),
            )
            target_library = item.get("library", "general")
            self.shared_skill_library.add_skill(skill, library=target_library)

    def run_round(self, tasks: list[dict], round_num: int, checkpoint_callback=None) -> dict:
        print(f"\n{'=' * 60}")
        print(f"Round {round_num}" + (" (baseline)" if round_num == 0 else " (+evolved skills)"))
        print(f"{'=' * 60}")

        lib_stats_before = self.shared_skill_library.get_stats()
        print(
            "Skill Library before round: "
            f"{lib_stats_before['total_skills']} skills "
            f"(general={lib_stats_before['general_skills']}, contrast={lib_stats_before['contrast_skills']})"
        )

        runtime_tasks = [self._augment_task_for_runtime(task) for task in tasks]
        trajectories = self.framework._generate_trajectories_moa(runtime_tasks, None, None)
        self._apply_real_verification(runtime_tasks, trajectories)
        self._repair_failed_with_verifier(runtime_tasks, trajectories)
        all_patches = []
        for index, traj in enumerate(trajectories, start=1):
            analyst_type = "error" if not traj.success else "success"
            all_patches.extend(self.framework._extract_patches_from_trajectory_moa(traj, analyst_type))
            if checkpoint_callback is not None:
                partial_result = self._build_round_result(
                    tasks=tasks,
                    round_num=round_num,
                    trajectories=trajectories[:index],
                    all_patches=all_patches,
                    lib_stats_before=lib_stats_before,
                )
                checkpoint_callback(partial_result, f"round_{round_num}_task_{index}_{traj.task_id}")

        if all_patches:
            self.framework._consolidate_patches(all_patches)
        self.shared_skill_library.decay_all()
        result = self._build_round_result(
            tasks=tasks,
            round_num=round_num,
            trajectories=trajectories,
            all_patches=all_patches,
            lib_stats_before=lib_stats_before,
        )
        self.rounds.append(result)

        print(
            f"Round {round_num} result: {result['success']}/{len(tasks)} "
            f"({result['success_rate']:.1%}), patches={len(all_patches)}, "
            f"skills={result['skill_library_stats_after']['total_skills']}"
        )
        return result

    def replay_round_from_saved_results(self, tasks: list[dict], round_num: int, saved_task_results: list[dict]) -> dict:
        print(f"\n{'=' * 60}")
        print(f"Round {round_num} (reused baseline trajectories)")
        print(f"{'=' * 60}")

        lib_stats_before = self.shared_skill_library.get_stats()
        print(
            "Skill Library before round: "
            f"{lib_stats_before['total_skills']} skills "
            f"(general={lib_stats_before['general_skills']}, contrast={lib_stats_before['contrast_skills']})"
        )

        trajectories = [
            Trajectory(
                task_id=item["task_id"],
                domain=item.get("domain", "unknown"),
                task_input=item.get("task_input", ""),
                trajectory=item.get("trajectory", []),
                success=bool(item.get("success", False)),
                error=item.get("error"),
                final_answer=item.get("final_answer"),
                step_types=item.get("step_types", []),
            )
            for item in saved_task_results
        ]

        all_patches = []
        for traj in trajectories:
            analyst_type = "error" if not traj.success else "success"
            all_patches.extend(self.framework._extract_patches_from_trajectory_moa(traj, analyst_type))

        if all_patches:
            self.framework._consolidate_patches(all_patches)
        self.shared_skill_library.decay_all()

        success_count = sum(1 for t in trajectories if t.success)
        success_rate = success_count / len(tasks) if tasks else 0.0
        lib_stats_after = self.shared_skill_library.get_stats()
        domain_breakdown = defaultdict(lambda: {"success": 0, "failed": 0})
        for traj in trajectories:
            key = "success" if traj.success else "failed"
            domain_breakdown[traj.domain][key] += 1

        result = {
            "round": round_num,
            "tasks": len(tasks),
            "success": success_count,
            "success_rate": success_rate,
            "patches": len(all_patches),
            "skill_library_stats_before": lib_stats_before,
            "skill_library_stats_after": lib_stats_after,
            "domain_breakdown": dict(domain_breakdown),
            "task_results": saved_task_results,
            "skills_detail": [
                {
                    "skill_id": sid,
                    "domain": s.domain,
                    "name": s.name,
                    "memory_type": s.memory_type,
                    "trigger": s.trigger,
                    "failure_pattern": s.failure_pattern,
                    "action_rule": s.action_rule,
                    "verification": s.verification,
                    "localization_hint": s.localization_hint,
                    "edit_intent": s.edit_intent,
                    "verifier_symptom": s.verifier_symptom,
                    "repair_action": s.repair_action,
                    "repair_template": s.repair_template,
                    "self_check": s.self_check,
                    "negative_signal": s.negative_signal,
                    "abstraction_level": s.abstraction_level,
                    "transfer_scope": s.transfer_scope,
                    "confidence": s.confidence,
                    "usage_count": s.usage_count,
                    "success_count": s.success_count,
                    "memory_score": s.memory_score,
                    "failure_streak": s.failure_streak,
                    "frozen": s.frozen,
                    "frozen_reason": s.frozen_reason,
                    "last_outcome": s.last_outcome,
                }
                for sid, s in self.shared_skill_library.skills.items()
            ],
        }
        self.rounds.append(result)

        print(
            f"Round {round_num} result: {success_count}/{len(tasks)} "
            f"({success_rate:.1%}), patches={len(all_patches)}, "
            f"skills={lib_stats_after['total_skills']}"
        )
        return result


def save_checkpoint(
    output_path: Path,
    tasks: list[dict],
    rounds: list[dict],
    config: dict,
    stage: str,
) -> None:
    payload = {
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "stage": stage,
        "config": config,
        "tasks": [{"id": t.get("id"), "domain": t.get("domain"), "title": t.get("title", "")} for t in tasks],
        "rounds": rounds,
    }
    output_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--domains", type=str, default="code-assistance,debugging")
    parser.add_argument("--tasks-per-domain", type=int, default=3)
    parser.add_argument("--task-ids", type=str, default=None)
    parser.add_argument("--num-rounds", type=int, default=4, help="Total rounds including baseline")
    parser.add_argument("--resume-from", type=str, default=None)
    parser.add_argument("--append-rounds", type=int, default=0, help="Additional rounds when resuming")
    parser.add_argument("--seed-skills-json", type=str, default=None)
    parser.add_argument("--task-skill-map-json", type=str, default=None)
    parser.add_argument("--reuse-baseline-from", type=str, default=None)
    parser.add_argument("--reuse-baseline-round", type=int, default=0)
    parser.add_argument("--stop-after-round", type=int, default=None)
    parser.add_argument("--task-model", type=str, default="glm-4-flash")
    parser.add_argument("--skill-model", type=str, default="glm-4-flash")
    parser.add_argument("--api-key", type=str, default=None)
    parser.add_argument("--timeout-seconds", type=int, default=60)
    parser.add_argument("--max-retries", type=int, default=2)
    parser.add_argument(
        "--output-dir",
        type=str,
        default=str(Path(__file__).resolve().parents[1] / "assets" / "output" / "evolution"),
    )
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    resume_payload = None
    if args.resume_from:
        resume_path = Path(args.resume_from)
        resume_payload = json.loads(resume_path.read_text())
        output_path = resume_path
        domains = resume_payload["config"]["domains"]
        tasks = load_subset(domains, int(resume_payload["config"]["tasks_per_domain"]))
        previous_rounds = resume_payload.get("rounds", [])
        start_round = previous_rounds[-1]["round"] + 1 if previous_rounds else 0
        total_rounds = start_round + args.append_rounds
        config = dict(resume_payload["config"])
        args.task_model = config.get("task_model", args.task_model)
        args.skill_model = config.get("skill_model", args.skill_model)
        config["resume_from"] = str(resume_path)
        config["append_rounds"] = args.append_rounds
        config["num_rounds"] = total_rounds
    else:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_path = output_dir / f"evolution_eval_{timestamp}.json"
        domains = [item.strip() for item in args.domains.split(",") if item.strip()]
        tasks = load_subset(domains, args.tasks_per_domain)
        task_ids = [item.strip() for item in (args.task_ids or "").split(",") if item.strip()]
        tasks = filter_tasks_by_ids(tasks, task_ids)
        task_skill_map = {}
        if args.task_skill_map_json:
            task_skill_map = json.loads(Path(args.task_skill_map_json).read_text())
            tasks = apply_task_skill_map(tasks, task_skill_map)
        previous_rounds = []
        start_round = 0
        total_rounds = args.num_rounds
        config = {
            "domains": domains,
            "tasks_per_domain": args.tasks_per_domain,
            "task_ids": task_ids,
            "num_rounds": total_rounds,
            "timeout_seconds": args.timeout_seconds,
            "max_retries": args.max_retries,
            "task_model": args.task_model,
            "skill_model": args.skill_model or args.task_model,
            "reuse_baseline_from": args.reuse_baseline_from,
            "reuse_baseline_round": args.reuse_baseline_round,
            "task_skill_map_json": args.task_skill_map_json,
        }

    print("=" * 60)
    print("MoA-Evo-T2S Multi-Round Evolution")
    print("=" * 60)
    print(f"Domains: {domains}")
    print(f"Tasks: {len(tasks)}")
    print(f"Rounds: {total_rounds}")
    print(f"Output: {output_path}")

    evaluator = EvoEvaluator(
        api_key=args.api_key,
        timeout_seconds=args.timeout_seconds,
        max_retries=args.max_retries,
        task_model=args.task_model,
        skill_model=args.skill_model,
    )

    if previous_rounds:
        evaluator.restore_from_rounds(previous_rounds)
        save_checkpoint(output_path, tasks, evaluator.rounds, config, stage=f"resumed_from_round_{start_round - 1}")
    else:
        save_checkpoint(output_path, tasks, [], config, stage="initialized")

    if args.seed_skills_json:
        seed_payload = json.loads(Path(args.seed_skills_json).read_text())
        if isinstance(seed_payload, dict):
            seed_skills = seed_payload.get("skills", [])
        else:
            seed_skills = seed_payload
        evaluator.load_seed_skills(seed_skills)
        save_checkpoint(output_path, tasks, evaluator.rounds, config, stage="seed_skills_loaded")

    if not previous_rounds and args.reuse_baseline_from:
        baseline_payload = json.loads(Path(args.reuse_baseline_from).read_text())
        baseline_rounds = baseline_payload.get("rounds", [])
        baseline_round = next(
            (r for r in baseline_rounds if int(r.get("round", -1)) == args.reuse_baseline_round),
            None,
        )
        if baseline_round is None:
            raise ValueError(
                f"Round {args.reuse_baseline_round} not found in {args.reuse_baseline_from}"
            )
        evaluator.replay_round_from_saved_results(
            tasks,
            round_num=args.reuse_baseline_round,
            saved_task_results=baseline_round.get("task_results", []),
        )
        save_checkpoint(
            output_path,
            tasks,
            evaluator.rounds,
            config,
            stage=f"round_{args.reuse_baseline_round}_complete_reused",
        )
        start_round = args.reuse_baseline_round + 1

    for round_num in range(start_round, total_rounds):
        def _round_checkpoint(partial_result: dict, stage: str) -> None:
            staged_rounds = list(evaluator.rounds) + [partial_result]
            save_checkpoint(output_path, tasks, staged_rounds, config, stage=stage)

        evaluator.run_round(tasks, round_num=round_num, checkpoint_callback=_round_checkpoint)
        save_checkpoint(
            output_path,
            tasks,
            evaluator.rounds,
            config,
            stage=f"round_{round_num}_complete",
        )
        if args.stop_after_round is not None and round_num >= args.stop_after_round:
            save_checkpoint(output_path, tasks, evaluator.rounds, config, stage=f"stopped_after_round_{round_num}")
            break
    else:
        save_checkpoint(output_path, tasks, evaluator.rounds, config, stage="completed")

    print("\nSummary")
    for item in evaluator.rounds:
        print(
            f"  Round {item['round']}: {item['success']}/{item['tasks']} "
            f"({item['success_rate']:.1%}), patches={item['patches']}, "
            f"skills={item['skill_library_stats_after']['total_skills']}"
        )
    print(f"  Saved: {output_path}")


if __name__ == "__main__":
    main()
