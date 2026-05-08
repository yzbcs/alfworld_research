#!/usr/bin/env python3
"""
Run MOA_Evo as a SWE-bench patch generator.

This script does not modify the official SWE-bench harness. It only produces a
predictions JSONL file in the format expected by `swebench.harness.run_evaluation`.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Dict, Iterable, List

import unidiff


THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from moa_evo_t2s import LLMClient, MoAEvoT2S  # noqa: E402
from skill_library import Skill  # noqa: E402


LOCALIZER_SYSTEM = """You are a repository file localizer.
Given a bug report and a list of repository files, identify the smallest set of files that are most likely relevant.

Rules:
- Return ONLY JSON.
- Do not explain.
- Select at most 5 files.
- Prefer source files over tests unless the issue is clearly test-only.
- Do not invent file paths.

JSON schema:
{
  "files": ["path/one.py", "path/two.py"],
  "confidence": 0.0
}
"""

EDIT_PLANNER_SYSTEM = """You are a repository edit planner.
Given:
- an issue
- a small set of candidate files
- the file contents

Produce a concise edit plan before patch writing.

Rules:
- Return ONLY JSON.
- Do not explain outside JSON.
- Prefer the smallest viable fix.
- Do not invent files, symbols, or behavior not supported by the shown code.
- If uncertain, say which file is most likely and keep the plan narrow.

JSON schema:
{
  "summary": "one sentence",
  "target_files": ["path/one.py"],
  "edits": [
    {
      "file": "path/one.py",
      "symbol": "ClassName.method or function_name or module-level",
      "change": "specific behavioral change to implement"
    }
  ],
  "validation": [
    "specific condition the patch should satisfy"
  ],
  "confidence": 0.0
}
"""

PATCH_REPAIR_SYSTEM = """You are a patch repairer for repository tasks.
You will be given:
- an issue
- a set of allowed repository files
- an edit plan
- a draft patch that may contain placeholders or wrong file paths

Your job:
- return ONLY one corrected unified diff patch inside a single <patch>...</patch> block
- patch files must be chosen only from the allowed file list
- do not use placeholder file names like file1.txt, file2.txt, example.py
- do not emit empty hunks
- do not explain
"""


def _add_swebench_to_path(swebench_root: Path) -> None:
    if str(swebench_root) not in sys.path:
        sys.path.insert(0, str(swebench_root))


def _load_seed_skills(path: Path) -> List[Skill]:
    payload = json.loads(path.read_text())
    if isinstance(payload, dict):
        if "skills" in payload and isinstance(payload["skills"], list):
            payload = payload["skills"]
        else:
            payload = [payload]
    skills: List[Skill] = []
    for item in payload:
        if not isinstance(item, dict):
            continue
        fields = {
            "skill_id": item["skill_id"],
            "name": item.get("name", ""),
            "trigger": item.get("trigger", ""),
            "failure_pattern": item.get("failure_pattern", ""),
            "action_rule": item.get("action_rule", ""),
            "verification": item.get("verification", ""),
            "abstraction_level": item.get("abstraction_level", "task-level"),
            "transfer_scope": item.get("transfer_scope", []),
            "domain": item.get("domain", ""),
            "confidence": float(item.get("confidence", 0.8)),
            "usage_count": int(item.get("usage_count", 0)),
            "success_count": int(item.get("success_count", 0)),
            "source_patches": item.get("source_patches", []),
        }
        skills.append(Skill(**fields))
    return skills


def _ingest_instance_context(
    instance: Dict,
    prompt_style: str,
    file_source: str,
    root_dir: str | None,
):
    from swebench.inference.make_datasets.utils import (
        AutoContextManager,
        ingest_directory_contents,
    )

    if prompt_style not in {"style-2", "style-2-edits-only"}:
        raise ValueError(f"Unsupported prompt_style: {prompt_style}")

    with AutoContextManager(instance, root_dir=root_dir, verbose=False) as cm:
        processed = dict(instance)
        readmes = cm.get_readme_files()
        processed["readmes"] = _ingest_files(readmes)
        processed["repo_path"] = cm.repo_path

        if file_source == "all":
            processed["file_contents"] = ingest_directory_contents(cm.repo_path)
        elif file_source == "oracle":
            processed["file_contents"] = _ingest_files(_get_oracle_filenames(processed))
        elif file_source == "none":
            processed["file_contents"] = {}
        else:
            raise ValueError(f"Unsupported file_source: {file_source}")

        if prompt_style == "style-2-edits-only":
            processed["text_inputs"] = _prompt_style_2_edits_only(processed)
        else:
            processed["text_inputs"] = _prompt_style_2(processed)
        return processed


def _extract_patch(final_answer: str) -> str:
    from swebench.inference.make_datasets.utils import extract_diff
    from swebench.harness.utils import extract_minimal_patch

    raw_patch = extract_diff(final_answer or "")
    raw_patch = raw_patch or ""
    minimal_patch = extract_minimal_patch(raw_patch)
    return minimal_patch or raw_patch


def _extract_localized_files(response: str, valid_files: List[str]) -> List[str]:
    try:
        match = response[response.find("{"): response.rfind("}") + 1]
        data = json.loads(match)
        files = data.get("files", [])
        if isinstance(files, list):
            valid = []
            valid_set = set(valid_files)
            for path in files:
                if path in valid_set and path not in valid:
                    valid.append(path)
            return valid[:5]
    except Exception:
        pass
    return []


def _extract_patch_files(patch_text: str) -> List[str]:
    files: List[str] = []
    if not patch_text:
        return files
    for line in patch_text.splitlines():
        if line.startswith("--- a/"):
            files.append(line[len("--- a/"):].strip())
    return files


def _patch_has_real_changes(patch_text: str) -> bool:
    if not patch_text:
        return False
    for line in patch_text.splitlines():
        if line.startswith("+++ ") or line.startswith("--- ") or line.startswith("@@"):
            continue
        if line.startswith("+") or line.startswith("-"):
            return True
    return False


def _patch_looks_placeholder(patch_text: str) -> bool:
    if not patch_text:
        return True
    bad_tokens = {
        "file1.txt",
        "file2.txt",
        "old_line()",
        "new_line()",
        "unchanged()",
    }
    lowered = patch_text.lower()
    return any(token in lowered for token in bad_tokens)


def _patch_is_usable(patch_text: str, allowed_files: List[str]) -> bool:
    files = _extract_patch_files(patch_text)
    if not files:
        return False
    if _patch_looks_placeholder(patch_text):
        return False
    if not _patch_has_real_changes(patch_text):
        return False
    allowed = set(allowed_files)
    return all(path in allowed for path in files)


def _repair_patch_candidate(
    client: LLMClient,
    problem_statement: str,
    allowed_files: List[str],
    file_contents: Dict[str, str],
    edit_plan: str,
    draft_patch: str,
) -> str:
    selected_contents = _filter_file_contents(file_contents, allowed_files)
    user = "\n".join(
        [
            "<issue>",
            problem_statement,
            "</issue>",
            "",
            "<allowed_files>",
            *allowed_files,
            "</allowed_files>",
            "",
            "<edit_plan>",
            edit_plan,
            "</edit_plan>",
            "",
            "<code>",
            _make_code_text(selected_contents),
            "</code>",
            "",
            "<draft_patch>",
            draft_patch,
            "</draft_patch>",
        ]
    )
    response, _ = client.call(PATCH_REPAIR_SYSTEM, user, max_tokens=1536, temperature=0.2)
    return _extract_patch(response)


def _iter_instances(dataset: Iterable[Dict], limit: int | None) -> Iterable[Dict]:
    count = 0
    for item in dataset:
        yield item
        count += 1
        if limit is not None and count >= limit:
            break


STRICT_PATCH_RULES = """# Patch Output Rules
Return ONLY a unified git patch inside a single <patch>...</patch> block.
Do not include analysis, explanation, bullets, prose, or markdown fences.
Do not invent files, symbols, or surrounding lines that are not supported by the provided code context.
Only modify files shown in the provided code context unless the issue explicitly requires a new file.
Each hunk must match the shown surrounding lines exactly so that `git apply` can succeed.
If you are uncertain, make a smaller patch rather than a broader patch.
Do not output placeholder or template lines such as `old_line()`, `new_line()`, `unchanged()`, `file.py`, or any copied example text.
Do not copy a formatting example verbatim; produce a real patch against the provided repository files.
"""


PATCH_FORMAT_SPEC = """# Required Patch Format
Use standard unified diff format:
- start each file with `--- a/<path>` and `+++ b/<path>`
- use one or more `@@ -start,count +start,count @@` hunks
- include exact removed lines prefixed with `-`
- include exact added lines prefixed with `+`
- include unchanged context lines with a leading space
"""


def _ingest_files(filenames: Iterable[str]) -> Dict[str, str]:
    files_dict: Dict[str, str] = {}
    for filename in filenames:
        with open(filename, encoding="utf-8", errors="ignore") as f:
            files_dict[filename] = f.read()
    return files_dict


def _get_oracle_filenames(instance: Dict) -> List[str]:
    return sorted(
        {
            patch_file.source_file.split("a/", 1)[-1]
            for patch_file in unidiff.PatchSet(instance["patch"])
        }
    )


def _add_lines(content: str) -> str:
    return "\n".join(f"{idx} {line}" for idx, line in enumerate(content.split("\n"), start=1))


def _make_code_text(files_dict: Dict[str, str], add_line_numbers: bool = True) -> str:
    chunks: List[str] = []
    for filename, contents in sorted(files_dict.items()):
        chunks.append(f"[start of {filename}]")
        chunks.append(_add_lines(contents) if add_line_numbers else contents)
        chunks.append(f"[end of {filename}]")
    return "\n".join(chunks).strip()


def _filter_file_contents(files_dict: Dict[str, str], selected_files: List[str]) -> Dict[str, str]:
    if not selected_files:
        return files_dict
    filtered: Dict[str, str] = {}
    for path in selected_files:
        if path in files_dict:
            filtered[path] = files_dict[path]
    return filtered


def _make_code_text_edits_only(files_dict: Dict[str, str], patch_text: str, add_line_numbers: bool = True) -> str:
    files: Dict[str, List[tuple[int, int]]] = {}
    patch = unidiff.PatchSet(patch_text)
    for patched_file in patch:
        source_file = patched_file.source_file.split("a/", 1)[-1]
        files[source_file] = []
        for hunk in patched_file:
            start = max(0, hunk.source_start - 15)
            end = start + hunk.source_length + 15
            files[source_file].append((start, end))

    chunks: List[str] = []
    for filename, ranges in files.items():
        if filename not in files_dict:
            continue
        chunks.append(f"[start of {filename}]")
        content_with_lines = _add_lines(files_dict[filename]).splitlines()
        for start, end in ranges:
            if start > 0:
                chunks.append("...")
            chunks.extend(content_with_lines[start:end])
            if end < len(content_with_lines):
                chunks.append("...")
        chunks.append(f"[end of {filename}]")
    return "\n".join(chunks).strip()


def _prompt_style_2(instance: Dict, edit_plan: str = "") -> str:
    premise = "You will be provided with a partial code base and an issue statement explaining a problem to resolve."
    readmes_text = _make_code_text(instance["readmes"])
    code_text = _make_code_text(instance["file_contents"])
    instructions = (
        "I need you to solve this issue by generating a single patch file that I can apply "
        "directly to this repository using git apply. Please respond with a single patch "
        "file in the following format."
    )
    parts = [
        premise,
        STRICT_PATCH_RULES,
        "<issue>",
        instance["problem_statement"],
        "</issue>",
    ]
    if edit_plan:
        parts.extend(
            [
                "<edit_plan>",
                edit_plan,
                "</edit_plan>",
            ]
        )
    parts.extend(
        [
            "<code>",
            readmes_text,
            code_text,
            "</code>",
            instructions,
            PATCH_FORMAT_SPEC,
        ]
    )
    return "\n".join(parts)


def _prompt_style_2_edits_only(instance: Dict, edit_plan: str = "") -> str:
    premise = "You will be provided with a partial code base and an issue statement explaining a problem to resolve."
    readmes_text = _make_code_text(instance["readmes"])
    code_text = _make_code_text_edits_only(instance["file_contents"], instance["patch"])
    instructions = (
        "Generate a minimal patch that fixes the issue in the shown files. "
        "The patch must apply cleanly with git apply."
    )
    parts = [
        premise,
        STRICT_PATCH_RULES,
        "<issue>",
        instance["problem_statement"],
        "</issue>",
    ]
    if edit_plan:
        parts.extend(
            [
                "<edit_plan>",
                edit_plan,
                "</edit_plan>",
            ]
        )
    parts.extend(
        [
            "<code>",
            readmes_text,
            code_text,
            "</code>",
            instructions,
            PATCH_FORMAT_SPEC,
        ]
    )
    return "\n".join(parts)


def _localize_files(
    client: LLMClient,
    problem_statement: str,
    file_paths: List[str],
) -> List[str]:
    if not file_paths:
        return []
    user = "\n".join(
        [
            "<issue>",
            problem_statement,
            "</issue>",
            "",
            "<files>",
            *file_paths,
            "</files>",
        ]
    )
    response, _ = client.call(LOCALIZER_SYSTEM, user, max_tokens=512, temperature=0.2)
    return _extract_localized_files(response, file_paths)


def _extract_plan_json(response: str) -> Dict:
    try:
        start = response.find("{")
        end = response.rfind("}")
        if start >= 0 and end > start:
            data = json.loads(response[start : end + 1])
            if isinstance(data, dict):
                return data
    except Exception:
        pass
    return {}


def _make_edit_plan(
    client: LLMClient,
    problem_statement: str,
    file_contents: Dict[str, str],
    candidate_files: List[str],
) -> str:
    selected_contents = _filter_file_contents(file_contents, candidate_files)
    user = "\n".join(
        [
            "<issue>",
            problem_statement,
            "</issue>",
            "",
            "<candidate_files>",
            *candidate_files,
            "</candidate_files>",
            "",
            "<code>",
            _make_code_text(selected_contents),
            "</code>",
        ]
    )
    try:
        response, _ = client.call(EDIT_PLANNER_SYSTEM, user, max_tokens=1024, temperature=0.2)
    except Exception:
        return ""
    data = _extract_plan_json(response)
    if not data:
        return ""
    return json.dumps(data, ensure_ascii=False, indent=2)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate SWE-bench predictions with MOA_Evo.")
    parser.add_argument("--swebench-root", default="/home/admin32/SWE-bench")
    parser.add_argument("--dataset-name", default="SWE-bench/SWE-bench_Verified")
    parser.add_argument("--split", default="test")
    parser.add_argument("--instance-ids", default="")
    parser.add_argument("--max-instances", type=int, default=None)
    parser.add_argument("--prompt-style", default="style-2-edits-only")
    parser.add_argument("--file-source", choices=["all", "oracle", "none"], default="all")
    parser.add_argument("--task-model", default="glm-4-flash")
    parser.add_argument("--skill-model", default="glm-4-flash")
    parser.add_argument("--api-key", default=os.environ.get("ZHIPUAI_API_KEY", ""))
    parser.add_argument("--seed-skills-json", default="")
    parser.add_argument("--output-jsonl", required=True)
    parser.add_argument("--model-name-or-path", default="skill-moa")
    parser.add_argument("--repo-root-cache", default="")
    parser.add_argument("--disable-planner", action="store_true")
    args = parser.parse_args()

    swebench_root = Path(args.swebench_root).resolve()
    _add_swebench_to_path(swebench_root)

    from swebench.harness.utils import load_swebench_dataset

    instance_ids = [x.strip() for x in args.instance_ids.split(",") if x.strip()] or None
    dataset = load_swebench_dataset(args.dataset_name, args.split, instance_ids=instance_ids)

    output_path = Path(args.output_jsonl).resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)

    client = LLMClient(api_key=args.api_key or None, model=args.task_model)
    skill_client = LLMClient(api_key=args.api_key or None, model=args.skill_model)
    moa = MoAEvoT2S(
        client=client,
        skill_client=skill_client,
        config={
            "proposer_max_tokens": 1536,
            "aggregator_max_tokens": 2048,
            "repair_max_tokens": 2048,
            "aggregator_system": MoAEvoT2S.PATCH_ONLY_AGGREGATOR_SYSTEM,
        },
    )

    if args.seed_skills_json:
        for skill in _load_seed_skills(Path(args.seed_skills_json)):
            moa.skill_library.add_skill(skill)

    root_dir = args.repo_root_cache or None
    temp_root: TemporaryDirectory[str] | None = None
    if root_dir is None:
        temp_root = TemporaryDirectory(prefix="swebench_moa_")
        root_dir = temp_root.name

    try:
        with output_path.open("w", encoding="utf-8") as f:
            for instance in _iter_instances(dataset, args.max_instances):
                enriched = _ingest_instance_context(
                    instance=instance,
                    prompt_style=args.prompt_style,
                    file_source=args.file_source,
                    root_dir=root_dir,
                )
                edit_plan = ""
                if args.file_source == "all":
                    all_paths = sorted(enriched["file_contents"].keys())
                    selected_files = _localize_files(
                        client,
                        enriched["problem_statement"],
                        all_paths,
                    )
                    if selected_files:
                        enriched["file_contents"] = _filter_file_contents(
                            enriched["file_contents"],
                            selected_files,
                        )
                        print(
                            f"[swebench-moa] localized {enriched['instance_id']} "
                            f"files={selected_files}"
                        )
                else:
                    selected_files = sorted(enriched["file_contents"].keys())
                if selected_files and not args.disable_planner:
                    edit_plan = _make_edit_plan(
                        client=client,
                        problem_statement=enriched["problem_statement"],
                        file_contents=enriched["file_contents"],
                        candidate_files=selected_files,
                    )
                    if edit_plan:
                        print(
                            f"[swebench-moa] planned edits for {enriched['instance_id']} "
                            f"files={selected_files}"
                        )
                if args.prompt_style == "style-2-edits-only":
                    enriched["text_inputs"] = _prompt_style_2_edits_only(enriched, edit_plan=edit_plan)
                else:
                    enriched["text_inputs"] = _prompt_style_2(enriched, edit_plan=edit_plan)
                task = {
                    "id": enriched["instance_id"],
                    "domain": "debugging",
                    "instruction": enriched["text_inputs"],
                }
                result = moa.run([task], domain="debugging")
                trajectory = result["trajectories"][0]
                model_patch = _extract_patch(trajectory.final_answer or "")
                if selected_files and not _patch_is_usable(model_patch, selected_files):
                    print(
                        f"[swebench-moa] repairing patch for {enriched['instance_id']} "
                        f"allowed_files={selected_files}"
                    )
                    try:
                        repaired_patch = _repair_patch_candidate(
                            client=client,
                            problem_statement=enriched["problem_statement"],
                            allowed_files=selected_files,
                            file_contents=enriched["file_contents"],
                            edit_plan=edit_plan,
                            draft_patch=model_patch or (trajectory.final_answer or ""),
                        )
                        if _patch_is_usable(repaired_patch, selected_files):
                            model_patch = repaired_patch
                            print(
                                f"[swebench-moa] repaired prediction for {enriched['instance_id']} "
                                f"patch_chars={len(model_patch)}"
                            )
                    except Exception as exc:  # noqa: BLE001
                        print(
                            f"[swebench-moa] patch repair failed for {enriched['instance_id']}: {exc}. "
                            "Keeping original patch."
                        )
                record = {
                    "instance_id": enriched["instance_id"],
                    "model_name_or_path": args.model_name_or_path,
                    "model_patch": model_patch,
                    "full_output": trajectory.final_answer or "",
                }
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
                f.flush()
                print(
                    f"[swebench-moa] wrote prediction for {enriched['instance_id']} "
                    f"patch_chars={len(model_patch)}"
                )
    finally:
        if temp_root is not None:
            temp_root.cleanup()


if __name__ == "__main__":
    main()
