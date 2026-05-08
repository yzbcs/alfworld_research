from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass
class ProviderConfig:
    name: str = "bigmodel"
    base_url: str = "https://open.bigmodel.cn/api/coding/paas/v4/chat/completions"
    api_key: str = ""

    def resolve_api_key(self) -> str:
        if self.api_key:
            return self.api_key
        env_map = {
            "bigmodel": "BIGMODEL_CODING_PAAS_API_KEY",
            "openai": "OPENAI_API_KEY",
            "openrouter": "OPENROUTER_API_KEY",
        }
        env_var = env_map.get(self.name, "BIGMODEL_CODING_PAAS_API_KEY")
        return os.environ.get(env_var, "")


@dataclass
class ModelConfig:
    task_model: str = "glm-4-flash"


@dataclass
class ALFWorldConfig:
    data_root: str = "~/.cache/alfworld"
    max_steps: int = 50
    stagnation_limit: int = 6
    history_window: int = 6

    def resolve_data_root(self) -> Path:
        return Path(os.path.expanduser(self.data_root)).resolve()


@dataclass
class OutputConfig:
    dir: str = "assets/output"
    save_trajectories: bool = True
    save_skills: bool = True


@dataclass
class UnifiedConfig:
    provider: ProviderConfig = field(default_factory=ProviderConfig)
    models: ModelConfig = field(default_factory=ModelConfig)
    alfworld: ALFWorldConfig = field(default_factory=ALFWorldConfig)
    method: str = "trace2skill"
    rounds: int = 2
    output: OutputConfig = field(default_factory=OutputConfig)

    def to_dict(self) -> dict[str, Any]:
        import dataclasses
        result = {}
        for f in dataclasses.fields(self):
            val = getattr(self, f.name)
            if dataclasses.is_dataclass(val):
                result[f.name] = dataclasses.asdict(val)
            else:
                result[f.name] = val
        return result


def _get(key_path: str, data: dict, default: Any = None) -> Any:
    parts = key_path.split(".")
    node = data
    for part in parts:
        if isinstance(node, dict) and part in node:
            node = node[part]
        else:
            return default
    return node


def load_config(config_path: str | Path) -> UnifiedConfig:
    path = Path(config_path)
    if not path.is_absolute():
        path = Path(__file__).resolve().parent / path
    raw: dict = {}
    if path.exists():
        with open(path, "r", encoding="utf-8") as f:
            raw = yaml.safe_load(f) or {}
    return UnifiedConfig(
        provider=ProviderConfig(
            name=str(_get("provider.name", raw, "bigmodel")),
            base_url=str(_get("provider.base_url", raw, "https://open.bigmodel.cn/api/coding/paas/v4/chat/completions")),
            api_key=str(_get("provider.api_key", raw, "")),
        ),
        models=ModelConfig(
            task_model=str(_get("models.task_model", raw, "glm-4-flash")),
        ),
        alfworld=ALFWorldConfig(
            data_root=str(_get("alfworld.data_root", raw, "~/.cache/alfworld")),
            max_steps=int(_get("alfworld.max_steps", raw, 50)),
            stagnation_limit=int(_get("alfworld.stagnation_limit", raw, 6)),
            history_window=int(_get("alfworld.history_window", raw, 6)),
        ),
        method=str(_get("method", raw, "trace2skill")),
        rounds=int(_get("rounds", raw, 2)),
        output=OutputConfig(
            dir=str(_get("output.dir", raw, "assets/output")),
            save_trajectories=bool(_get("output.save_trajectories", raw, True)),
            save_skills=bool(_get("output.save_skills", raw, True)),
        ),
    )


def apply_cli_overrides(config: UnifiedConfig, args: Any) -> UnifiedConfig:
    if getattr(args, "method", None):
        config.method = args.method
    if getattr(args, "task_model", None):
        config.models.task_model = args.task_model
    if getattr(args, "rounds", None) is not None:
        config.rounds = args.rounds
    if getattr(args, "data_root", None):
        config.alfworld.data_root = args.data_root
    return config
