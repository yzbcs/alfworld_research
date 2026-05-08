"""
SpreadsheetBench-Verified loader.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Iterable

from openpyxl import load_workbook
from openpyxl.utils.cell import range_boundaries


def _split_csvish(text: str) -> list[str]:
    return [part.strip().strip("'") for part in str(text).split(",") if part.strip()]


def _count_answer_cells(answer_position: str) -> int:
    total = 0
    for rng in _split_csvish(answer_position):
        if "!" in rng:
            rng = rng.split("!", 1)[1]
        try:
            min_col, min_row, max_col, max_row = range_boundaries(rng)
        except Exception:
            continue
        if None in (min_col, min_row, max_col, max_row):
            continue
        total += (max_col - min_col + 1) * (max_row - min_row + 1)
    return total or 10**9


class SpreadsheetBenchLoader:
    def __init__(self, root: str | Path):
        self.root = Path(root)
        self.dataset_path = self.root / "dataset.json"
        if not self.dataset_path.exists():
            raise FileNotFoundError(f"dataset.json not found under {self.root}")
        self.items = json.loads(self.dataset_path.read_text(encoding="utf-8"))
        self.spreadsheetbench_root = self._infer_spreadsheetbench_root()

    def load(
        self,
        task_ids: Iterable[str] | None = None,
        limit: int | None = None,
        sort_by_smallest_answer: bool = False,
    ) -> list[dict]:
        selected = set(task_ids or [])
        tasks = []
        for item in self.items:
            item_id = str(item["id"])
            if selected and item_id not in selected:
                continue
            if "answer_position" not in item:
                continue
            task_dir = self.root / item["spreadsheet_path"]
            init_matches = list(task_dir.glob("*_init.xlsx"))
            golden_matches = list(task_dir.glob("*_golden.xlsx"))
            if not init_matches or not golden_matches:
                continue
            init_xlsx = init_matches[0]
            golden_xlsx = golden_matches[0]
            prompt_path = task_dir / "prompt.txt"
            answer_sheet = item.get("answer_sheet")
            if not answer_sheet:
                answer_sheet = self._infer_answer_sheet(str(golden_xlsx), item["answer_position"])
            tasks.append(
                {
                    "id": item_id,
                    "instruction": item["instruction"],
                    "instruction_type": item.get("instruction_type", ""),
                    "answer_sheet": answer_sheet or "",
                    "answer_position": item["answer_position"],
                    "answer_cell_count": _count_answer_cells(item["answer_position"]),
                    "data_position": item.get("data_position", ""),
                    "task_path": str(task_dir),
                    "prompt_path": str(prompt_path),
                    "init_xlsx": str(init_xlsx),
                    "golden_xlsx": str(golden_xlsx),
                    "spreadsheetbench_root": str(self.spreadsheetbench_root) if self.spreadsheetbench_root else "",
                }
            )
        if sort_by_smallest_answer:
            tasks.sort(key=lambda x: (int(x["answer_cell_count"]), str(x["id"])))
        if limit is not None:
            tasks = tasks[:limit]
        return tasks

    def _infer_answer_sheet(self, golden_xlsx: str, answer_position: str) -> str | None:
        wb = load_workbook(golden_xlsx, read_only=True, data_only=False)
        sheet_names = wb.sheetnames
        parts = _split_csvish(answer_position)
        inferred: list[str] = []
        for rng in parts:
            if "!" in rng:
                sheet = rng.split("!", 1)[0].strip().strip("'")
                if sheet not in sheet_names:
                    return None
                inferred.append(sheet)
            elif len(sheet_names) == 1:
                inferred.append(sheet_names[0])
            else:
                return None
        return ",".join(inferred) if inferred else None

    def _infer_spreadsheetbench_root(self) -> Path | None:
        for parent in [self.root] + list(self.root.parents):
            if parent.name != "SpreadsheetBench":
                continue
            if (parent / "evaluation" / "evaluation.py").exists():
                return parent
        return None
