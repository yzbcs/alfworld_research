# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

**MOA-Evo-T2S (Multi-Domain Trajectory-Driven Skill Evolution)** applied to ALFWorld. This is an isolated experiment copy under `exp13_alfworld/`, separated from the upstream `trace2skill_alfworld/` package.

The system evaluates ALFWorld tasks using a planner → executor → repair loop with a typed memory system (plan templates, procedural skills, failure guards, repair operators) that evolves across rounds via skill extraction and promotion.

## Running Evaluations

```bash
cd moa_official_alfworld/src

# Basic ALFWorld run (3 rounds, default model)
python3 run_alfworld_moa.py \
  --alfworld-data-root /path/to/alfworld/data \
  --rounds 3 \
  --task-model glm-4-flash \
  --output-json /tmp/alfworld_moa.json \
  --checkpoint-json /tmp/alfworld_moa.json.checkpoint.json

# Segmented Round1 with seed skills
python3 run_alfworld_moa.py \
  --alfworld-data-root /path/to/alfworld/data \
  --start-round 1 --rounds 2 \
  --seed-skills-json /path/to/seed_skills.json \
  --task-ids "pick_and_place_simple/..." \
  --checkpoint-json /path/to/checkpoint.json

# Ablation: disable all memory injection
python3 run_alfworld_moa.py --memory-roles none ...

# Ablation: keep retrieval but remove episodic exemplars
python3 run_alfworld_moa.py --disable-planner-episode-memory --disable-repair-episode-memory ...

# Disable writeback (no skill evolution/promotion)
python3 run_alfworld_moa.py --disable-writeback ...
```

The API key is read from `BIGMODEL_CODING_PAAS_API_KEY` env var or `--api-key` flag.

## Architecture

### Entry Point & Runner

- **`run_alfworld_moa.py`** — `OfficialALFWorldMoARunner` class orchestrates the full evaluation loop. Each round: enumerates tasks → runs episodes → extracts patches → consolidates memory. Supports checkpoint/resume via JSON files.

### Core Framework (`moa_evo_t2s.py`)

`MoAEvoT2S` is the central orchestrator holding:
- `SkillLibrary` — typed memory store + retrieval + context compilation
- `TimeoutRetryLLMClient` — LLM call wrapper with retry
- Patch extraction (`_extract_patches_from_trajectory_moa`, `_generate_patches_moa`) and consolidation (`_consolidate_patches`) methods

### Memory System (`memory/`)

Typed memory objects (`memory/objects.py`):
- **PlanTemplate** — reusable task plans with trigger signatures
- **ProceduralSkill** — structured execution procedures with preconditions/postchecks
- **FailureGuard** — anti-patterns and constraints to inject into planner/executor
- **RepairOperator** — failure-specific repair strategies
- **EpisodeCase** — episodic exemplars from trajectory traces
- Candidate types (`*Candidate`) are pre-promotion drafts awaiting consolidation

Memory subsystems:
- **`store.py`** — `MemoryStore`: in-memory dict-based CRUD for all typed objects
- **`retrieval.py`** — `MemoryRetriever`: relevance scoring and top-k retrieval per type
- **`compiler.py`** — `ContextCompiler`: assembles planner/executor/repair contexts from retrieved memory
- **`promotion.py`** — candidate clustering and promotion logic
- **`decay.py`** — usage-based decay of memory scores
- **`scoring.py`** — hybrid scoring for retrieval relevance
- **`schema.py`** — failure signatures and query context building

### Prompt Rendering (`prompts/`)

Each role has a dedicated context renderer:
- **`planner_context.py`** → `render_planner_memory()` — injects plan templates, skills, guards, episodes
- **`executor_context.py`** → `render_executor_memory()` — injects procedures, invariants, forbidden patterns
- **`repair_context.py`** → `render_repair_memory()` — injects repair operators, exemplars, patch rules

### Skill Library (`skill_library.py`)

`SkillLibrary` wraps `MemoryStore` + `MemoryRetriever` + `ContextCompiler` and provides:
- `build_query_context()` / `build_planner_context()` / `build_executor_context()` / `build_repair_context()`
- `promote()` — usage tracking with success/harm counters
- `ingest_legacy_skill()` / `ingest_legacy_diagnosis()` — backward-compatible seeding
- `memory_items()` / `get_stats()` — introspection

### Task Loading (`alfworld_loader.py`)

- `build_official_env_config()` — creates config for ALFWorld's `AlfredTWEnv`
- `build_task_from_gamefile()` — parses `traj_data.json` into task dicts with id, type, signature
- `OFFICIAL_SPLIT_MAP` — maps `valid_seen` / `valid_unseen` to ALFWorld eval splits

### Evaluation & Analysis

- **`eval_evolution.py`** — multi-round evaluation harness with `TimeoutRetryLLMClient`
- **`eval_comprehensive.py`** / **`eval_robust.py`** / **`eval_trace2skill_style.py`** — metric computation variants
- **`finalize_alfworld_segmented_round0.py`** — post-hoc skill extraction for segmented runs

## Key Patterns

- **Round semantics**: Round 0 = initial rollout (no memory). Round ≥ 1 = seeded with evolved memory from prior round.
- **Writeback flow**: After each episode, `promote(memory_id, success=True/False)` updates stats. At round boundary, `decay_all()` ages memory.
- **Checkpointing**: JSON checkpoint files track per-task progress; resume picks up from last completed task index.
- **Stagnation detection**: If observation doesn't change for `stagnation_limit` steps, the repair loop triggers replanning.
- **All memory is in-memory** — no database. State is serialized via `memory_items()` / `_load_typed_memory_payload()` across rounds.