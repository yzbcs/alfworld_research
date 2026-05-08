from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional


TEXT_PREVIEW_SUFFIXES = {
    ".txt", ".md", ".csv", ".tsv", ".json", ".yaml", ".yml", ".xml", ".html", ".py"
}


class GAIALoader:
    """Load GAIA-style tasks from local dataset exports.

    Supported source formats:
    - .json
    - .jsonl
    - .csv
    - .parquet (if pandas is available)

    Expected fields are mapped loosely from common GAIA exports:
    - task id: task_id / id
    - question: Question / question / prompt / instruction
    - answer: Final answer / final_answer / answer / ground_truth
    - level: Level / level
    - attachment name/path: file_name / file_path
    """

    def __init__(
        self,
        data_path: str,
        attachments_root: str | None = None,
        level: str | None = None,
        limit: int | None = None,
        text_only: bool = False,
        max_attachment_chars: int = 4000,
    ) -> None:
        self.data_path = Path(data_path)
        self.attachments_root = Path(attachments_root) if attachments_root else self.data_path.parent
        self.level = level
        self.limit = limit
        self.text_only = text_only
        self.max_attachment_chars = max_attachment_chars

    def load_tasks(self) -> List[Dict[str, Any]]:
        rows = self._load_rows()
        tasks: List[Dict[str, Any]] = []
        for row in rows:
            task = self._convert_row(row)
            if not task:
                continue
            if self.level and str(task.get("level", "")).strip() != self.level:
                continue
            if self.text_only and task.get("has_binary_attachment"):
                continue
            tasks.append(task)
            if self.limit is not None and len(tasks) >= self.limit:
                break
        return tasks

    def _load_rows(self) -> List[Dict[str, Any]]:
        suffix = self.data_path.suffix.lower()
        if suffix == ".json":
            payload = json.loads(self.data_path.read_text(encoding="utf-8"))
            if isinstance(payload, dict):
                for key in ("data", "tasks", "examples"):
                    value = payload.get(key)
                    if isinstance(value, list):
                        return [item for item in value if isinstance(item, dict)]
                return [payload]
            if isinstance(payload, list):
                return [item for item in payload if isinstance(item, dict)]
            return []
        if suffix == ".jsonl":
            rows = []
            for line in self.data_path.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if not line:
                    continue
                item = json.loads(line)
                if isinstance(item, dict):
                    rows.append(item)
            return rows
        if suffix == ".csv":
            with self.data_path.open("r", encoding="utf-8", newline="") as handle:
                return list(csv.DictReader(handle))
        if suffix == ".parquet":
            try:
                import pandas as pd  # type: ignore
            except Exception as exc:  # noqa: BLE001
                raise RuntimeError("Loading .parquet GAIA tasks requires pandas.") from exc
            frame = pd.read_parquet(self.data_path)
            return frame.to_dict(orient="records")
        raise ValueError(f"Unsupported GAIA data format: {self.data_path}")

    def _convert_row(self, row: Dict[str, Any]) -> Dict[str, Any] | None:
        task_id = self._first_nonempty(row, ["task_id", "id", "Task ID", "question_id"])
        question = self._first_nonempty(row, ["Question", "question", "prompt", "instruction"])
        answer = self._first_nonempty(
            row,
            ["Final answer", "final_answer", "answer", "ground_truth", "gold_answer"],
        )
        if not task_id or not question:
            return None

        attachments = self._collect_attachments(row)
        attachment_lines = self._build_attachment_lines(attachments)
        instruction = self._build_instruction(str(question), attachment_lines)

        return {
            "id": str(task_id),
            "title": str(question)[:80],
            "domain": "gaia",
            "level": str(self._first_nonempty(row, ["Level", "level"]) or ""),
            "instruction": instruction,
            "instruction_only": str(question),
            "expected_answer": "" if answer is None else str(answer),
            "attachments": attachments,
            "has_binary_attachment": any(not item.get("is_text", False) for item in attachments),
            "source_row": row,
        }

    def _collect_attachments(self, row: Dict[str, Any]) -> List[Dict[str, Any]]:
        attachments: List[Dict[str, Any]] = []

        raw_paths = self._as_list(row.get("file_path") or row.get("filepath") or row.get("attachment_path"))
        raw_names = self._as_list(row.get("file_name") or row.get("filename") or row.get("attachment_name"))

        if not raw_paths and not raw_names:
            attachments_field = row.get("attachments")
            if isinstance(attachments_field, list):
                for item in attachments_field:
                    if not isinstance(item, dict):
                        continue
                    raw_paths.extend(self._as_list(item.get("path")))
                    raw_names.extend(self._as_list(item.get("name")))

        length = max(len(raw_paths), len(raw_names))
        for idx in range(length):
            rel_path = raw_paths[idx] if idx < len(raw_paths) else ""
            name = raw_names[idx] if idx < len(raw_names) else (Path(rel_path).name if rel_path else "")
            resolved = self._resolve_attachment_path(rel_path, name)
            suffix = resolved.suffix.lower() if resolved else Path(name).suffix.lower()
            is_text = bool(resolved and resolved.exists() and suffix in TEXT_PREVIEW_SUFFIXES)
            preview = ""
            if is_text and resolved is not None:
                try:
                    preview = resolved.read_text(encoding="utf-8")[: self.max_attachment_chars].strip()
                except Exception:  # noqa: BLE001
                    preview = ""
                    is_text = False
            attachments.append(
                {
                    "name": name or (resolved.name if resolved else ""),
                    "relative_path": rel_path,
                    "resolved_path": str(resolved) if resolved else "",
                    "is_text": is_text,
                    "preview": preview,
                }
            )
        return attachments

    def _resolve_attachment_path(self, rel_path: str, name: str) -> Optional[Path]:
        candidates: List[Path] = []
        if rel_path:
            rel = Path(str(rel_path))
            if rel.is_absolute():
                candidates.append(rel)
            else:
                candidates.append(self.attachments_root / rel)
                candidates.append(self.data_path.parent / rel)
        if name:
            candidates.append(self.attachments_root / str(name))
            candidates.append(self.data_path.parent / str(name))
        for candidate in candidates:
            if candidate.exists():
                return candidate.resolve()
        return candidates[0] if candidates else None

    def _build_attachment_lines(self, attachments: List[Dict[str, Any]]) -> List[str]:
        if not attachments:
            return []
        lines = ["## Attachments"]
        for item in attachments:
            label = item.get("name") or item.get("relative_path") or "attachment"
            resolved = item.get("resolved_path") or item.get("relative_path") or ""
            lines.append(f"- {label}")
            if resolved:
                lines.append(f"  path: {resolved}")
            if item.get("is_text") and item.get("preview"):
                lines.append("  preview:")
                lines.append("```text")
                lines.append(str(item["preview"]))
                lines.append("```")
            elif resolved:
                lines.append("  note: non-text attachment; path provided for reference.")
        return lines

    def _build_instruction(self, question: str, attachment_lines: List[str]) -> str:
        parts = [
            "# Output Contract",
            "Return ONLY the final answer.",
            "If the answer is short, output exactly the answer with no explanation.",
            "If you choose to use tags, use exactly one <answer>...</answer> block and nothing else.",
            "",
            "# Task",
            question.strip(),
        ]
        if attachment_lines:
            parts.extend(["", *attachment_lines])
        return "\n".join(parts).strip()

    def _first_nonempty(self, row: Dict[str, Any], keys: Iterable[str]) -> Any:
        for key in keys:
            value = row.get(key)
            if value is None:
                continue
            if isinstance(value, str) and not value.strip():
                continue
            return value
        return None

    def _as_list(self, value: Any) -> List[str]:
        if value is None:
            return []
        if isinstance(value, list):
            return [str(v).strip() for v in value if str(v).strip()]
        text = str(value).strip()
        if not text:
            return []
        if text.startswith("[") and text.endswith("]"):
            try:
                parsed = json.loads(text)
            except Exception:  # noqa: BLE001
                parsed = None
            if isinstance(parsed, list):
                return [str(v).strip() for v in parsed if str(v).strip()]
        if "|" in text:
            return [part.strip() for part in text.split("|") if part.strip()]
        if "," in text and "/" not in text and "\\" not in text:
            return [part.strip() for part in text.split(",") if part.strip()]
        return [text]
