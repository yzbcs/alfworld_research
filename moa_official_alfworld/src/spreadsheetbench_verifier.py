"""
SpreadsheetBench verifier wired to the official comparator.

This wrapper delegates workbook checking to SpreadsheetBench's official
`evaluation.py::compare_workbooks` and, when available, runs the official
LibreOffice recalculation helper before comparison.
"""

from __future__ import annotations

from dataclasses import dataclass
import importlib.util
import os
from pathlib import Path
import sys

from openpyxl.utils.cell import range_boundaries


def _split_csvish(text: str) -> list[str]:
    return [part.strip().strip("'") for part in text.split(",") if part.strip()]


def _count_answer_cells(answer_position: str) -> int:
    total = 0
    for rng in _split_csvish(str(answer_position)):
        if "!" in rng:
            rng = rng.split("!", 1)[1]
        try:
            min_col, min_row, max_col, max_row = range_boundaries(rng)
        except Exception:
            continue
        if None in (min_col, min_row, max_col, max_row):
            continue
        total += (max_col - min_col + 1) * (max_row - min_row + 1)
    return total


def _load_module(path: Path, module_name: str):
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot import module from {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def _resolve_spreadsheetbench_root(task: dict) -> Path:
    env_root = os.environ.get("SPREADSHEETBENCH_ROOT", "").strip()
    if env_root:
        root = Path(env_root).expanduser().resolve()
        if (root / "evaluation" / "evaluation.py").exists():
            return root
    explicit = str(task.get("spreadsheetbench_root", "")).strip()
    if explicit:
        root = Path(explicit).expanduser().resolve()
        if (root / "evaluation" / "evaluation.py").exists():
            return root
    for key in ("init_xlsx", "golden_xlsx", "task_path"):
        raw = str(task.get(key, "")).strip()
        if not raw:
            continue
        path = Path(raw).expanduser().resolve()
        for parent in [path] + list(path.parents):
            if parent.name != "SpreadsheetBench":
                continue
            if (parent / "evaluation" / "evaluation.py").exists():
                return parent
    probe_roots = []
    here = Path(__file__).resolve()
    probe_roots.extend(parent / "SpreadsheetBench" for parent in here.parents)
    probe_roots.extend(
        [
            Path.cwd() / "SpreadsheetBench",
            Path.home() / "SpreadsheetBench",
        ]
    )
    seen: set[Path] = set()
    for root in probe_roots:
        root = root.expanduser().resolve()
        if root in seen:
            continue
        seen.add(root)
        if (root / "evaluation" / "evaluation.py").exists():
            return root
    raise FileNotFoundError(
        "Official SpreadsheetBench repo not found. Expected a task field "
        "`spreadsheetbench_root` or a parent directory named `SpreadsheetBench` "
        "containing `evaluation/evaluation.py`, or set SPREADSHEETBENCH_ROOT."
    )


def _recalc_candidate(candidate_xlsx: Path, spreadsheetbench_root: Path) -> str:
    try:
        module = _load_module(
            spreadsheetbench_root / "evaluation" / "open_spreadsheet.py",
            "spreadsheetbench_open_spreadsheet_official",
        )
    except Exception as exc:
        return f"recalc_unavailable: {type(exc).__name__}: {exc}"
    try:
        backend = module.detect_backend()
        if backend is None:
            return "recalc_skipped: no_backend"
        soffice = module.find_libreoffice() if backend == "libreoffice" else None
        module.open_all_spreadsheet_in_dir(str(candidate_xlsx.parent), backend, soffice)
        return f"recalc_ok: {backend}"
    except Exception as exc:
        return f"recalc_failed: {type(exc).__name__}: {exc}"


@dataclass
class SpreadsheetVerifyResult:
    success: bool
    total_cells: int
    matched_cells: int
    score: float
    notes: str


def verify_spreadsheet_task(task: dict, candidate_xlsx: str | Path) -> SpreadsheetVerifyResult:
    try:
        spreadsheetbench_root = _resolve_spreadsheetbench_root(task)
    except Exception as exc:
        return SpreadsheetVerifyResult(
            success=False,
            total_cells=0,
            matched_cells=0,
            score=0.0,
            notes=f"verifier_setup_error: {type(exc).__name__}: {exc}",
        )
    candidate_path = Path(candidate_xlsx).expanduser().resolve()
    recalc_note = _recalc_candidate(candidate_path, spreadsheetbench_root)
    total = _count_answer_cells(str(task.get("answer_position", "")))
    try:
        module = _load_module(
            spreadsheetbench_root / "evaluation" / "evaluation.py",
            "spreadsheetbench_evaluation_official",
        )
        ok, compare_note = module.compare_workbooks(
            str(task["golden_xlsx"]),
            str(candidate_path),
            str(task.get("instruction_type", "")),
            str(task.get("answer_position", "")),
        )
    except Exception as exc:
        return SpreadsheetVerifyResult(
            success=False,
            total_cells=total,
            matched_cells=0,
            score=0.0,
            notes=f"{recalc_note}; verifier_exception: {type(exc).__name__}: {exc}",
        )
    matched = total if ok else 0
    compare_text = str(compare_note).strip() if compare_note is not None else ""
    notes = "; ".join(part for part in [recalc_note, compare_text or ("exact_match" if ok else "compare_failed")] if part)
    return SpreadsheetVerifyResult(
        success=bool(ok),
        total_cells=total,
        matched_cells=matched,
        score=100.0 if ok else 0.0,
        notes=notes,
    )
