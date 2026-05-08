"""
Trace2Skill-style evaluation for MoA-Evo-T2S on ClawBench Official tasks.

Important:
- This script does NOT inject the method into nanopro.
- It only reuses the local ClawBench Official task files through benchmark_loader.py.
- Execution, trajectory generation, patch distillation, and replay are handled
  entirely inside MOA_Evo's own codepath.

Design:
1. Run a no-skill baseline on train and holdout tasks.
2. Distill skills from train trajectories only.
3. Replay the same train tasks with the distilled skills.
4. Evaluate transfer on holdout tasks with the same distilled skills.

This measures two signals inspired by Trace2Skill:
- Same-task repair: can distilled skills fix tasks that previously failed?
- Holdout transfer: do distilled skills help on unseen tasks?
"""

import argparse
import json
import os
import re
import signal
import sys
import time
from collections import defaultdict
from dataclasses import dataclass, asdict
from datetime import datetime
from pathlib import Path
from typing import Dict, List

sys.path.insert(0, os.path.join(os.path.dirname(__file__)))

from benchmark_loader import ClawBenchLoader
from moa_evo_t2s import LLMClient, MoAEvoT2S, Trajectory, SkillPatch


@dataclass
class SplitSummary:
    split: str
    total_tasks: int
    success_count: int
    failed_count: int
    success_rate: float
    domain_breakdown: Dict[str, Dict[str, int]]
    task_results: List[Dict]


@dataclass
class RepairSummary:
    eligible_failures: int
    repaired: int
    repair_rate: float
    regressed_successes: int
    net_success_delta: int
    repaired_task_ids: List[str]
    regressed_task_ids: List[str]


class TimeoutRetryLLMClient:
    """LLM client wrapper with per-call timeout and retry."""

    def __init__(
        self,
        api_key: str | None = None,
        model: str = "glm-4-flash",
        timeout_seconds: int = 90,
        max_retries: int = 3,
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
                print(f"  [Retry {attempt}/{self.max_retries}] {str(last_error)[:120]}")
                time.sleep(sleep_seconds)

        raise RuntimeError(f"LLM call failed after {self.max_retries} attempts: {last_error}")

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


def _load_and_split_tasks(
    domains: List[str],
    tasks_per_domain: int,
    train_per_domain: int,
    train_ratio: float | None = None,
) -> tuple[List[Dict], List[Dict]]:
    train_tasks: List[Dict] = []
    holdout_tasks: List[Dict] = []

    for domain in domains:
        loader = ClawBenchLoader(domain=domain, max_tasks_per_domain=tasks_per_domain)
        domain_tasks = loader.load_tasks()
        if train_ratio is not None:
            computed_train = max(1, int(len(domain_tasks) * train_ratio))
            if computed_train >= len(domain_tasks):
                computed_train = max(1, len(domain_tasks) - 1)
        else:
            computed_train = train_per_domain

        if len(domain_tasks) < computed_train:
            raise ValueError(
                f"Domain {domain} only has {len(domain_tasks)} tasks, "
                f"but train split requires {computed_train}"
            )

        train_tasks.extend(domain_tasks[:computed_train])
        holdout_tasks.extend(domain_tasks[computed_train:])

    return train_tasks, holdout_tasks


def _summarize_trajectories(split_name: str, trajectories: List[Trajectory]) -> SplitSummary:
    domain_breakdown = defaultdict(lambda: {"success": 0, "failed": 0})
    task_results = []

    for traj in trajectories:
        if traj.success:
            domain_breakdown[traj.domain]["success"] += 1
        else:
            domain_breakdown[traj.domain]["failed"] += 1

        task_results.append(
            {
                "task_id": traj.task_id,
                "domain": traj.domain,
                "success": traj.success,
                "error": traj.error,
                "step_types": traj.step_types,
            }
        )

    total = len(trajectories)
    success_count = sum(1 for traj in trajectories if traj.success)
    failed_count = total - success_count
    success_rate = (success_count / total) if total else 0.0

    return SplitSummary(
        split=split_name,
        total_tasks=total,
        success_count=success_count,
        failed_count=failed_count,
        success_rate=success_rate,
        domain_breakdown=dict(domain_breakdown),
        task_results=task_results,
    )


def _compare_replay(
    baseline: List[Trajectory],
    replay: List[Trajectory],
) -> RepairSummary:
    baseline_map = {traj.task_id: traj for traj in baseline}
    replay_map = {traj.task_id: traj for traj in replay}

    repaired_task_ids: List[str] = []
    regressed_task_ids: List[str] = []
    eligible_failures = 0

    for task_id, base_traj in baseline_map.items():
        replay_traj = replay_map.get(task_id)
        if replay_traj is None:
            continue

        if not base_traj.success:
            eligible_failures += 1
            if replay_traj.success:
                repaired_task_ids.append(task_id)
        elif not replay_traj.success:
            regressed_task_ids.append(task_id)

    repaired = len(repaired_task_ids)
    regressed_successes = len(regressed_task_ids)
    repair_rate = (repaired / eligible_failures) if eligible_failures else 0.0

    return RepairSummary(
        eligible_failures=eligible_failures,
        repaired=repaired,
        repair_rate=repair_rate,
        regressed_successes=regressed_successes,
        net_success_delta=repaired - regressed_successes,
        repaired_task_ids=repaired_task_ids,
        regressed_task_ids=regressed_task_ids,
    )


def _serialize_patches(patches: List[SkillPatch]) -> List[Dict]:
    return [
        {
            "patch_id": p.patch_id,
            "patch_type": p.patch_type,
            "source_trajectory_id": p.source_trajectory_id,
            "domain": p.domain,
            "skill_location": p.skill_location,
            "confidence": p.confidence,
            "content": p.content[:400],
        }
        for p in patches
    ]


def _serialize_skill_library(framework: MoAEvoT2S) -> Dict:
    skills = []
    for skill_id, skill in framework.skill_library.skills.items():
        skills.append(
            {
                "skill_id": skill_id,
                "name": skill.name,
                "domain": skill.domain,
                "trigger": skill.trigger,
                "failure_pattern": skill.failure_pattern,
                "action_rule": skill.action_rule,
                "verification": skill.verification,
                "abstraction_level": skill.abstraction_level,
                "transfer_scope": skill.transfer_scope,
                "confidence": skill.confidence,
                "usage_count": skill.usage_count,
                "success_count": skill.success_count,
            }
        )

    return {
        "stats": framework.skill_library.get_stats(),
        "general_skills": [
            skill_id for skill_id in framework.skill_library.general_skills.keys()
        ],
        "contrast_skills": [
            skill_id for skill_id in framework.skill_library.contrast_skills.keys()
        ],
        "skills": skills,
        "skill_graph_nodes": len(framework.skill_graph_nodes),
        "skill_graph_edges": len(framework.skill_graph_edges),
    }


def _distill_contrast_patches(
    framework: MoAEvoT2S,
    trajectories: List[Trajectory],
) -> List[SkillPatch]:
    """Distill delta skills from matched success/failure pairs in the same domain."""
    grouped = defaultdict(lambda: {"success": [], "failure": []})
    for traj in trajectories:
        grouped[traj.domain]["success" if traj.success else "failure"].append(traj)

    patches: List[SkillPatch] = []
    for domain, bucket in grouped.items():
        if not bucket["success"] or not bucket["failure"]:
            continue

        for failure_traj in bucket["failure"]:
            success_traj = _select_best_success_match(framework, failure_traj, bucket["success"])
            if success_traj is None:
                continue

            try:
                strict_prompt = f"""You are a Contrast Analyst.

Compare one successful trajectory and one failed trajectory from the same domain.
Extract the MINIMAL reusable delta skill that explains what the failed run missed.
Do NOT output generic advice like "write more tests", "check carefully", or "debug thoroughly".
You must identify a concrete behavioral difference between the successful run and the failed run.

## Domain
{domain}

## Successful Task
Task ID: {success_traj.task_id}
Task: {success_traj.task_input[:500]}
Step Types: {", ".join(success_traj.step_types or ["GENERAL"])}
Final Response:
{success_traj.final_answer or success_traj.trajectory}

## Failed Task
Task ID: {failure_traj.task_id}
Task: {failure_traj.task_input[:500]}
Step Types: {", ".join(failure_traj.step_types or ["GENERAL"])}
Error:
{failure_traj.error or "Unknown error"}
Final Response:
{failure_traj.final_answer or failure_traj.trajectory}

Output ONLY valid JSON:
{{
  "trigger": "When does this delta skill apply?",
  "failure_pattern": "What specific mistake or omission distinguishes the failed run?",
  "missed_step": "What concrete step did the failed run omit that the successful run effectively performed?",
  "wrong_assumption": "What incorrect assumption likely caused the failure?",
  "action_rule": "Concrete repair rule in imperative form. Must be operational, not abstract.",
  "verification": "How to verify the delta was applied correctly?",
  "forbidden_behavior": "What the agent must avoid doing again",
  "abstraction_level": "pattern-level or policy-level or task-level",
  "transfer_scope": ["generalized task types"],
  "confidence": 0.0
}}

Rules:
- action_rule must contain at least one explicit action verb such as inspect, run, compare, create, verify, parse, check, isolate, or rerun
- missed_step must be specific enough that a reviewer could tell whether it happened
- wrong_assumption must mention the failed reasoning, not just the bad outcome
- forbidden_behavior must name a behavior to avoid
- If you cannot identify a concrete delta, output task-level
"""

                fallback_prompt = f"""You are a Repair Delta Analyst.

Extract one concrete repair rule from a failed run by contrasting it with a successful run in the same domain.
The output must be specific enough to change behavior on the failed task.
Avoid generic best practices.

## Domain
{domain}

## Failed Task
Task ID: {failure_traj.task_id}
Task: {failure_traj.task_input[:500]}
Step Types: {", ".join(failure_traj.step_types or ["GENERAL"])}
Error:
{failure_traj.error or "Unknown error"}

## Reference Successful Task
Task ID: {success_traj.task_id}
Task: {success_traj.task_input[:500]}
Step Types: {", ".join(success_traj.step_types or ["GENERAL"])}

Return ONLY valid JSON:
{{
  "trigger": "specific trigger",
  "failure_pattern": "specific observed mistake",
  "missed_step": "single missing step",
  "wrong_assumption": "likely failed assumption",
  "action_rule": "single concrete imperative repair step",
  "verification": "single concrete verification",
  "forbidden_behavior": "behavior to avoid",
  "abstraction_level": "pattern-level or task-level",
  "transfer_scope": ["short generalized scope"],
  "confidence": 0.0
}}
"""

                data = _extract_contrast_payload(framework, strict_prompt, fallback_prompt)
                if not data:
                    continue

                action_rule = str(data.get("action_rule", "")).strip()
                missed_step = str(data.get("missed_step", "")).strip()
                wrong_assumption = str(data.get("wrong_assumption", "")).strip()
                forbidden_behavior = str(data.get("forbidden_behavior", "")).strip()
                if not _is_operational_delta(action_rule, missed_step, wrong_assumption, forbidden_behavior):
                    continue

                normalized = {
                    "trigger": data.get("trigger", ""),
                    "failure_pattern": (
                        f"{str(data.get('failure_pattern', '')).strip()} | "
                        f"Missed step: {missed_step} | "
                        f"Wrong assumption: {wrong_assumption} | "
                        f"Avoid: {forbidden_behavior}"
                    ).strip(),
                    "action_rule": action_rule,
                    "verification": data.get("verification", ""),
                    "abstraction_level": data.get("abstraction_level", "task-level"),
                    "transfer_scope": data.get("transfer_scope", []),
                }
                patches.append(
                    SkillPatch(
                        patch_id=f"{domain}_{failure_traj.task_id}_contrast_delta",
                        patch_type="error",
                        source_trajectory_id=failure_traj.task_id,
                        domain=domain,
                        skill_location="Error Prevention",
                        content=json.dumps(normalized, ensure_ascii=False),
                        confidence=float(data.get("confidence", 0.7)),
                        rationale=normalized["action_rule"],
                        step_types=sorted(set(success_traj.step_types + failure_traj.step_types)),
                    )
                )
            except Exception as exc:  # noqa: BLE001
                print(f"  [Contrast skipped] {domain}/{failure_traj.task_id}: {str(exc)[:120]}")

    return patches


def _extract_contrast_payload(
    framework: MoAEvoT2S,
    strict_prompt: str,
    fallback_prompt: str,
) -> Dict | None:
    for prompt, temperature in ((strict_prompt, 0.2), (fallback_prompt, 0.1)):
        response, _ = framework.skill_merge_agent.propose(prompt, max_tokens=512, temperature=temperature)
        json_match = re.search(r"\{[\s\S]*\}", response)
        if not json_match:
            continue
        try:
            data = json.loads(json_match.group())
        except json.JSONDecodeError:
            continue
        return data
    return None


def _is_operational_delta(
    action_rule: str,
    missed_step: str,
    wrong_assumption: str,
    forbidden_behavior: str,
) -> bool:
    operational_verbs = (
        "inspect", "run", "compare", "create", "verify", "parse", "check",
        "isolate", "rerun", "read", "trace", "add", "assert", "validate", "fix",
    )
    generic_phrases = (
        "be careful", "check carefully", "write more tests", "debug thoroughly",
        "ensure correctness", "follow best practices", "improve coverage",
    )
    action_lower = action_rule.lower()
    if not any(verb in action_lower for verb in operational_verbs):
        return False
    if any(phrase in action_lower for phrase in generic_phrases):
        return False
    if len(missed_step.split()) < 4 or len(wrong_assumption.split()) < 4 or len(forbidden_behavior.split()) < 3:
        return False
    return True


def _select_best_success_match(
    framework: MoAEvoT2S,
    failure_traj: Trajectory,
    success_trajs: List[Trajectory],
) -> Trajectory | None:
    failure_keywords = set(framework._extract_task_keywords(failure_traj.task_input))
    failure_steps = set(failure_traj.step_types or [])
    ranked = []

    for success_traj in success_trajs:
        success_keywords = set(framework._extract_task_keywords(success_traj.task_input))
        keyword_overlap = len(failure_keywords & success_keywords)
        step_overlap = len(failure_steps & set(success_traj.step_types or []))
        score = keyword_overlap * 2 + step_overlap
        ranked.append((score, success_traj))

    ranked.sort(key=lambda item: item[0], reverse=True)
    return ranked[0][1] if ranked else None


def _distill_general_patches(
    framework: MoAEvoT2S,
    trajectories: List[Trajectory],
) -> List[SkillPatch]:
    """Distill reusable general skills from baseline trajectories."""
    return framework._generate_patches_moa(trajectories)


def _build_result_payload(
    *,
    domains: List[str],
    tasks_per_domain: int,
    train_per_domain: int,
    train_ratio: float | None,
    timeout_seconds: int,
    max_retries: int,
    use_general: bool,
    use_contrast: bool,
    replay_libraries: List[str],
    stage: str,
    baseline_train_summary: SplitSummary | None = None,
    baseline_holdout_summary: SplitSummary | None = None,
    replay_train_summary: SplitSummary | None = None,
    replay_holdout_summary: SplitSummary | None = None,
    same_task_repair: RepairSummary | None = None,
    holdout_transfer: RepairSummary | None = None,
    train_patches: List[SkillPatch] | None = None,
    general_patches: List[SkillPatch] | None = None,
    contrast_patches: List[SkillPatch] | None = None,
    skill_library_snapshot: Dict | None = None,
) -> Dict:
    result = {
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "evaluation_type": "trace2skill_style",
        "stage": stage,
        "task_source": {
            "benchmark": "clawbench_official",
            "loader": "benchmark_loader.ClawBenchLoader",
            "nanopro_runner_used": False,
        },
        "config": {
            "domains": domains,
            "tasks_per_domain": tasks_per_domain,
            "train_per_domain": train_per_domain,
            "train_ratio": train_ratio,
            "holdout_per_domain": max(tasks_per_domain - train_per_domain, 0),
            "timeout_seconds": timeout_seconds,
            "max_retries": max_retries,
            "use_general": use_general,
            "use_contrast": use_contrast,
            "replay_libraries": replay_libraries,
        },
    }

    if baseline_train_summary is not None:
        result["baseline_train"] = asdict(baseline_train_summary)
    if baseline_holdout_summary is not None:
        result["baseline_holdout"] = asdict(baseline_holdout_summary)
    if replay_train_summary is not None:
        result["replay_train"] = asdict(replay_train_summary)
    if replay_holdout_summary is not None:
        result["replay_holdout"] = asdict(replay_holdout_summary)
    if same_task_repair is not None:
        result["same_task_repair"] = asdict(same_task_repair)
    if holdout_transfer is not None:
        result["holdout_transfer"] = asdict(holdout_transfer)

    if any(item is not None for item in (train_patches, general_patches, contrast_patches, skill_library_snapshot)):
        result["skill_distillation"] = {
            "train_patch_count": len(train_patches or []),
            "general_patch_count": len(general_patches or []),
            "contrast_patch_count": len(contrast_patches or []),
            "patches": _serialize_patches(train_patches or []),
            "library": skill_library_snapshot or {},
        }

    train_delta = None
    if baseline_train_summary is not None and replay_train_summary is not None:
        train_delta = replay_train_summary.success_rate - baseline_train_summary.success_rate
    holdout_delta = None
    if baseline_holdout_summary is not None and replay_holdout_summary is not None:
        holdout_delta = replay_holdout_summary.success_rate - baseline_holdout_summary.success_rate

    result["delta_metrics"] = {
        "train_success_delta": train_delta,
        "holdout_success_delta": holdout_delta,
    }
    return result


def _save_progress(output_path: str | None, result: Dict) -> None:
    if not output_path:
        return
    Path(output_path).write_text(json.dumps(result, ensure_ascii=False, indent=2))


def run_trace2skill_style_eval(
    domains: List[str],
    tasks_per_domain: int,
    train_per_domain: int,
    train_ratio: float | None = None,
    api_key: str | None = None,
    timeout_seconds: int = 90,
    max_retries: int = 3,
    use_general: bool = True,
    use_contrast: bool = False,
    replay_libraries: List[str] | None = None,
    output_path: str | None = None,
) -> Dict:
    train_tasks, holdout_tasks = _load_and_split_tasks(
        domains,
        tasks_per_domain,
        train_per_domain,
        train_ratio=train_ratio,
    )

    client = TimeoutRetryLLMClient(
        api_key=api_key,
        timeout_seconds=timeout_seconds,
        max_retries=max_retries,
    )
    framework = MoAEvoT2S(client)

    print("=" * 60)
    print("Trace2Skill-Style Evaluation")
    print("=" * 60)
    print("Task source: ClawBench Official (loaded directly, no nanopro runner)")
    print(f"Domains: {domains}")
    print(f"Train tasks: {len(train_tasks)}")
    print(f"Holdout tasks: {len(holdout_tasks)}")

    # Step 1: Baseline without any skills.
    print("\n[1/5] Baseline on train split...")
    baseline_train = framework._generate_trajectories_moa(train_tasks, None, None, skill_libraries=["general"])
    baseline_train_summary = _summarize_trajectories("baseline_train", baseline_train)
    print(
        f"  Train baseline: {baseline_train_summary.success_count}/"
        f"{baseline_train_summary.total_tasks} "
        f"({baseline_train_summary.success_rate:.1%})"
    )
    _save_progress(
        output_path,
        _build_result_payload(
            domains=domains,
            tasks_per_domain=tasks_per_domain,
            train_per_domain=train_per_domain,
            train_ratio=train_ratio,
            timeout_seconds=timeout_seconds,
            max_retries=max_retries,
            use_general=use_general,
            use_contrast=use_contrast,
            replay_libraries=replay_libraries or ["general", "contrast"],
            stage="baseline_train_complete",
            baseline_train_summary=baseline_train_summary,
        ),
    )

    print("\n[2/5] Baseline on holdout split...")
    baseline_holdout = framework._generate_trajectories_moa(holdout_tasks, None, None, skill_libraries=["general"])
    baseline_holdout_summary = _summarize_trajectories("baseline_holdout", baseline_holdout)
    print(
        f"  Holdout baseline: {baseline_holdout_summary.success_count}/"
        f"{baseline_holdout_summary.total_tasks} "
        f"({baseline_holdout_summary.success_rate:.1%})"
    )

    replay_libraries = replay_libraries or ["general", "contrast"]
    _save_progress(
        output_path,
        _build_result_payload(
            domains=domains,
            tasks_per_domain=tasks_per_domain,
            train_per_domain=train_per_domain,
            train_ratio=train_ratio,
            timeout_seconds=timeout_seconds,
            max_retries=max_retries,
            use_general=use_general,
            use_contrast=use_contrast,
            replay_libraries=replay_libraries,
            stage="baseline_holdout_complete",
            baseline_train_summary=baseline_train_summary,
            baseline_holdout_summary=baseline_holdout_summary,
        ),
    )

    # Step 2: Distill skills from train trajectories only.
    print("\n[3/5] Distilling skills from train trajectories...")
    general_patches: List[SkillPatch] = []
    contrast_patches: List[SkillPatch] = []

    if use_general:
        general_patches = _distill_general_patches(framework, baseline_train)
        framework._consolidate_patches(general_patches)
        print(f"  General mode: {len(general_patches)} patches")

    if use_contrast:
        contrast_patches = _distill_contrast_patches(framework, baseline_train)
        print(f"  Contrast mode: {len(contrast_patches)} delta patches")
        for patch in contrast_patches:
            skill = framework._parse_merged_skill_content(
                patch.patch_id,
                patch.patch_type,
                patch.content,
                patch.domain,
                patch.skill_location,
                patch.confidence,
            )
            framework.skill_library.add_skill(skill, library="contrast")

    train_patches = general_patches + contrast_patches
    skill_library_snapshot = _serialize_skill_library(framework)
    print(
        f"  Distilled {len(train_patches)} patches -> "
        f"{skill_library_snapshot['stats']['total_skills']} reusable skills"
    )
    _save_progress(
        output_path,
        _build_result_payload(
            domains=domains,
            tasks_per_domain=tasks_per_domain,
            train_per_domain=train_per_domain,
            train_ratio=train_ratio,
            timeout_seconds=timeout_seconds,
            max_retries=max_retries,
            use_general=use_general,
            use_contrast=use_contrast,
            replay_libraries=replay_libraries,
            stage="distillation_complete",
            baseline_train_summary=baseline_train_summary,
            baseline_holdout_summary=baseline_holdout_summary,
            train_patches=train_patches,
            general_patches=general_patches,
            contrast_patches=contrast_patches,
            skill_library_snapshot=skill_library_snapshot,
        ),
    )

    # Step 3: Replay train tasks with the distilled skill library.
    print("\n[4/5] Replaying train split with distilled skills...")
    replay_train = framework._generate_trajectories_moa(
        train_tasks,
        None,
        None,
        skill_libraries=replay_libraries,
    )
    replay_train_summary = _summarize_trajectories("replay_train", replay_train)
    print(
        f"  Train replay: {replay_train_summary.success_count}/"
        f"{replay_train_summary.total_tasks} "
        f"({replay_train_summary.success_rate:.1%})"
    )
    same_task_repair = _compare_replay(baseline_train, replay_train)
    _save_progress(
        output_path,
        _build_result_payload(
            domains=domains,
            tasks_per_domain=tasks_per_domain,
            train_per_domain=train_per_domain,
            train_ratio=train_ratio,
            timeout_seconds=timeout_seconds,
            max_retries=max_retries,
            use_general=use_general,
            use_contrast=use_contrast,
            replay_libraries=replay_libraries,
            stage="replay_train_complete",
            baseline_train_summary=baseline_train_summary,
            baseline_holdout_summary=baseline_holdout_summary,
            replay_train_summary=replay_train_summary,
            same_task_repair=same_task_repair,
            train_patches=train_patches,
            general_patches=general_patches,
            contrast_patches=contrast_patches,
            skill_library_snapshot=skill_library_snapshot,
        ),
    )

    # Step 4: Evaluate transfer on holdout tasks.
    print("\n[5/5] Holdout transfer with distilled skills...")
    replay_holdout = framework._generate_trajectories_moa(
        holdout_tasks,
        None,
        None,
        skill_libraries=replay_libraries,
    )
    replay_holdout_summary = _summarize_trajectories("replay_holdout", replay_holdout)
    print(
        f"  Holdout replay: {replay_holdout_summary.success_count}/"
        f"{replay_holdout_summary.total_tasks} "
        f"({replay_holdout_summary.success_rate:.1%})"
    )

    holdout_transfer = _compare_replay(baseline_holdout, replay_holdout)
    result = _build_result_payload(
        domains=domains,
        tasks_per_domain=tasks_per_domain,
        train_per_domain=train_per_domain,
        train_ratio=train_ratio,
        timeout_seconds=timeout_seconds,
        max_retries=max_retries,
        use_general=use_general,
        use_contrast=use_contrast,
        replay_libraries=replay_libraries,
        stage="completed",
        baseline_train_summary=baseline_train_summary,
        baseline_holdout_summary=baseline_holdout_summary,
        replay_train_summary=replay_train_summary,
        replay_holdout_summary=replay_holdout_summary,
        same_task_repair=same_task_repair,
        holdout_transfer=holdout_transfer,
        train_patches=train_patches,
        general_patches=general_patches,
        contrast_patches=contrast_patches,
        skill_library_snapshot=skill_library_snapshot,
    )
    _save_progress(output_path, result)

    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--domains",
        type=str,
        default="code-assistance,debugging,calendar",
        help="Comma-separated ClawBench domains",
    )
    parser.add_argument("--tasks-per-domain", type=int, default=4)
    parser.add_argument("--train-per-domain", type=int, default=2)
    parser.add_argument("--train-ratio", type=float, default=None)
    parser.add_argument("--api-key", type=str, default=None)
    parser.add_argument("--timeout-seconds", type=int, default=90)
    parser.add_argument("--max-retries", type=int, default=3)
    parser.add_argument("--use-general", action="store_true")
    parser.add_argument("--use-contrast", action="store_true")
    parser.add_argument(
        "--replay-libraries",
        type=str,
        default="general,contrast",
        help="Comma-separated replay libraries: general, contrast",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=str(Path(__file__).resolve().parents[1] / "assets" / "output" / "trace2skill_eval"),
    )
    args = parser.parse_args()

    if args.train_ratio is not None and not (0.0 < args.train_ratio < 1.0):
        raise SystemExit("--train-ratio must be between 0 and 1")

    if args.train_ratio is None and args.train_per_domain > args.tasks_per_domain:
        raise SystemExit("--train-per-domain cannot exceed --tasks-per-domain")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_path = output_dir / f"trace2skill_style_eval_{timestamp}.json"

    domains = [item.strip() for item in args.domains.split(",") if item.strip()]
    replay_libraries = [item.strip() for item in args.replay_libraries.split(",") if item.strip()]
    result = run_trace2skill_style_eval(
        domains=domains,
        tasks_per_domain=args.tasks_per_domain,
        train_per_domain=args.train_per_domain,
        train_ratio=args.train_ratio,
        api_key=args.api_key,
        timeout_seconds=args.timeout_seconds,
        max_retries=args.max_retries,
        use_general=args.use_general,
        use_contrast=args.use_contrast,
        replay_libraries=replay_libraries,
        output_path=str(output_path),
    )
    output_path.write_text(json.dumps(result, ensure_ascii=False, indent=2))

    print("\nSummary")
    print(f"  Train delta: {result['delta_metrics']['train_success_delta']:+.1%}")
    print(f"  Holdout delta: {result['delta_metrics']['holdout_success_delta']:+.1%}")
    print(
        f"  Same-task repair: {result['same_task_repair']['repaired']}/"
        f"{result['same_task_repair']['eligible_failures']} "
        f"({result['same_task_repair']['repair_rate']:.1%})"
    )
    print(f"  Saved: {output_path}")


if __name__ == "__main__":
    main()
