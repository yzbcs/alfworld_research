#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import re
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List


THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from eval_evolution import TimeoutRetryLLMClient  # noqa: E402
from gaia_context import GAIAContextAugmenter  # noqa: E402
from gaia_loader import GAIALoader  # noqa: E402
from moa_evo_t2s import MoAEvoT2S  # noqa: E402


def _json_safe(value: Any) -> Any:
    if isinstance(value, datetime):
        return value.isoformat()
    if isinstance(value, dict):
        return {k: _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    return value


def _extract_answer_text(text: str) -> str:
    raw = (text or "").strip()
    tag_match = re.search(r"<answer>\s*([\s\S]*?)\s*</answer>", raw, re.IGNORECASE)
    if tag_match:
        return tag_match.group(1).strip()
    fence_match = re.search(r"```(?:[A-Za-z0-9_+-]+)?\s*([\s\S]*?)```", raw, re.IGNORECASE)
    if fence_match:
        return fence_match.group(1).strip()
    lines = [line.strip() for line in raw.splitlines() if line.strip()]
    if len(lines) == 1:
        return lines[0]
    if lines:
        return lines[-1]
    return raw


def _normalize_answer(text: str) -> str:
    value = _extract_answer_text(text)
    value = value.strip().strip("`").strip().strip('"').strip("'")
    value = re.sub(r"\s+", " ", value)
    return value.lower()


def _try_float(text: str) -> float | None:
    candidate = text.strip().lower().replace(",", "")
    if candidate.endswith("%"):
        candidate = candidate[:-1]
    if re.fullmatch(r"[-+]?\d+(\.\d+)?", candidate):
        try:
            return float(candidate)
        except ValueError:
            return None
    return None


def _answer_correct(prediction: str, gold: str) -> bool:
    pred_norm = _normalize_answer(prediction)
    gold_norm = _normalize_answer(gold)
    if pred_norm == gold_norm:
        return True

    pred_num = _try_float(pred_norm)
    gold_num = _try_float(gold_norm)
    if pred_num is not None and gold_num is not None:
        return abs(pred_num - gold_num) <= 1e-6

    if "|" in gold_norm:
        return pred_norm in {part.strip() for part in gold_norm.split("|") if part.strip()}
    return False


class GAIARunner:
    def __init__(
        self,
        api_key: str | None = None,
        timeout_seconds: int = 90,
        max_retries: int = 2,
        task_model: str = "glm-4-flash",
        skill_model: str | None = "glm-4-flash",
        enable_web: bool = False,
        enable_query_planner: bool = False,
        web_top_k: int = 3,
        search_backend: str = "duckduckgo",
    ) -> None:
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
        self.augmenter = GAIAContextAugmenter(
            client=self.client,
            enable_web=enable_web,
            enable_query_planner=enable_query_planner,
            web_top_k=web_top_k,
            search_backend=search_backend,
        )

    def run_round(self, tasks: List[Dict[str, Any]], round_num: int) -> Dict[str, Any]:
        print(f"\n{'=' * 60}")
        print(f"GAIA Round {round_num}")
        print(f"{'=' * 60}")

        runtime_tasks = self.augmenter.augment_tasks(tasks)
        trajectories = self.framework._generate_trajectories_moa(runtime_tasks, None, None)
        task_map = {task["id"]: task for task in tasks}

        for traj in trajectories:
            task = task_map.get(traj.task_id, {})
            gold = str(task.get("expected_answer", ""))
            pred = traj.final_answer or ""
            correct = _answer_correct(pred, gold)
            pred_text = _extract_answer_text(pred)
            gold_text = _extract_answer_text(gold)
            traj.success = correct
            traj.error = None if correct else "answer_mismatch"
            setattr(
                traj,
                "verifier_meta",
                {
                    "mode": "answer_match",
                    "passed": correct,
                    "score": 100.0 if correct else 0.0,
                    "predicted_answer": pred_text,
                    "expected_answer": gold_text,
                    "normalized_prediction": _normalize_answer(pred),
                    "normalized_expected": _normalize_answer(gold),
                    "matched": correct,
                    "notes": "PASS - exact/normalized match" if correct else "FAIL - answer mismatch",
                },
            )

        patches = []
        for traj in trajectories:
            analyst_type = "success" if traj.success else "error"
            patches.extend(self.framework._extract_patches_from_trajectory_moa(traj, analyst_type))
        if patches:
            self.framework._consolidate_patches(patches)
        self.framework.skill_library.decay_all()

        success = sum(1 for traj in trajectories if traj.success)
        return {
            "round": round_num,
            "tasks": len(tasks),
            "success": success,
            "success_rate": success / len(tasks) if tasks else 0.0,
            "patches": len(patches),
            "typed_memory_detail": self.framework.skill_library.memory_items(),
            "task_results": [
                {
                    "task_id": traj.task_id,
                    "level": task_map.get(traj.task_id, {}).get("level", ""),
                    "success": traj.success,
                    "error": traj.error,
                    "expected_answer": task_map.get(traj.task_id, {}).get("expected_answer", ""),
                    "final_answer": traj.final_answer,
                    "trajectory": traj.trajectory,
                    "verifier_meta": getattr(traj, "verifier_meta", {}),
                }
                for traj in trajectories
            ],
            "skill_library_stats": self.framework.skill_library.get_stats(),
        }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-path", type=str, required=True)
    parser.add_argument("--attachments-root", type=str, default=None)
    parser.add_argument("--level", type=str, default=None)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--text-only", action="store_true")
    parser.add_argument("--rounds", type=int, default=2)
    parser.add_argument("--task-model", type=str, default="glm-4-flash")
    parser.add_argument("--skill-model", type=str, default="glm-4-flash")
    parser.add_argument("--api-key", type=str, default=os.environ.get("BIGMODEL_CODING_PAAS_API_KEY") or os.environ.get("ZHIPUAI_API_KEY"))
    parser.add_argument("--timeout-seconds", type=int, default=90)
    parser.add_argument("--max-retries", type=int, default=2)
    parser.add_argument("--enable-web", action="store_true")
    parser.add_argument("--enable-query-planner", action="store_true")
    parser.add_argument("--web-top-k", type=int, default=3)
    parser.add_argument("--search-backend", type=str, default="duckduckgo")
    parser.add_argument("--output-json", type=str, default=None)
    args = parser.parse_args()

    loader = GAIALoader(
        data_path=args.data_path,
        attachments_root=args.attachments_root,
        level=args.level,
        limit=args.limit,
        text_only=args.text_only,
    )
    tasks = loader.load_tasks()
    if not tasks:
        raise SystemExit("No GAIA tasks loaded.")

    runner = GAIARunner(
        api_key=args.api_key,
        timeout_seconds=args.timeout_seconds,
        max_retries=args.max_retries,
        task_model=args.task_model,
        skill_model=args.skill_model,
        enable_web=args.enable_web,
        enable_query_planner=args.enable_query_planner,
        web_top_k=args.web_top_k,
        search_backend=args.search_backend,
    )

    results = {
        "benchmark": "GAIA",
        "data_path": str(Path(args.data_path).resolve()),
        "attachments_root": str(Path(args.attachments_root).resolve()) if args.attachments_root else "",
        "tasks": [task["id"] for task in tasks],
        "rounds": [],
    }
    for round_num in range(args.rounds):
        round_result = runner.run_round(tasks, round_num)
        results["rounds"].append(round_result)
        if args.output_json:
            Path(args.output_json).write_text(json.dumps(_json_safe(results), ensure_ascii=False, indent=2))

    if args.output_json:
        Path(args.output_json).write_text(json.dumps(_json_safe(results), ensure_ascii=False, indent=2))
        print(f"Saved results to {args.output_json}")
    else:
        print(json.dumps(_json_safe(results), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
