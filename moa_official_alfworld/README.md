# MOA Official ALFWorld Runner

This directory contains an isolated copy of the MOA ALFWorld implementation used for the current experiments. It is intentionally placed outside the original `trace2skill_alfworld/` package so the upstream Trace2Skill reproduction remains unchanged.

## Entry Points

- `src/run_alfworld_moa.py`: main ALFWorld evaluation and skill-evolution runner.
- `src/finalize_alfworld_segmented_round0.py`: helper for finalizing segmented Round0 runs by extracting skills once at the full-round boundary.
- `src/alfworld_loader.py`: official ALFWorld task loading and task metadata helpers.

## Evaluation Semantics

- Uses ALFWorld's official `AlfredTWEnv` through `alfworld.agents.environment.get_environment`.
- Enumerates tasks from official `env_factory.game_files`.
- Binds executed episodes back to real `extra.gamefile` task ids.
- Treats action parse failures as `invalid_action_parse` instead of falling back to the first admissible command.
- Uses official `infos["won"]` as the success signal.
- Defaults to `--max-steps 50`.

## Example

```bash
cd moa_official_alfworld/src
python run_alfworld_moa.py \
  --alfworld-data-root /path/to/alfworld/data \
  --rounds 2 \
  --task-model glm-4-flash \
  --skill-model glm-4-flash \
  --output-json /tmp/alfworld_moa.json \
  --checkpoint-json /tmp/alfworld_moa.json.checkpoint.json
```

For segmented Round1 rollouts, pass `--task-ids`, `--start-round 1`, and `--seed-skills-json`.
