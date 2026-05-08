from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List


OFFICIAL_TASK_TYPES: Dict[int, str] = {
    1: "pick_and_place_simple",
    2: "look_at_obj_in_light",
    3: "pick_clean_then_place_in_recep",
    4: "pick_heat_then_place_in_recep",
    5: "pick_cool_then_place_in_recep",
    6: "pick_two_obj_and_place",
}

OFFICIAL_SPLIT_MAP: Dict[str, str] = {
    "valid_seen": "eval_in_distribution",
    "valid_unseen": "eval_out_of_distribution",
}


def _primary_annotation(traj_data: Dict[str, Any]) -> Dict[str, Any]:
    anns = traj_data.get("turk_annotations", {}).get("anns", []) or []
    if anns:
        return anns[0]
    return {}


def _infer_operation_family(task_type: str, pddl_params: Dict[str, Any]) -> List[str]:
    ops: List[str] = ["NAVIGATE", "OBSERVE"]
    lower = task_type.lower()
    if "pick" in lower:
        ops.append("TAKE")
    if "place" in lower:
        ops.append("PUT")
    if "cool" in lower:
        ops.append("COOL")
    if "heat" in lower:
        ops.append("HEAT")
    if "clean" in lower:
        ops.append("CLEAN")
    if "light" in lower:
        ops.append("TOGGLE")
    if pddl_params.get("object_sliced"):
        ops.append("SLICE")
    return list(dict.fromkeys(ops))


def build_official_env_config(alfworld_data_root: str | Path, max_steps: int) -> Dict[str, Any]:
    data_root = Path(alfworld_data_root).expanduser()
    return {
        "env": {
            "type": "AlfredTWEnv",
            "goal_desc_human_anns_prob": 1.0,
            "task_types": sorted(OFFICIAL_TASK_TYPES.keys()),
            "domain_randomization": False,
            "expert_type": "handcoded",
        },
        "dataset": {
            "data_path": str(data_root / "json_2.1.1" / "train"),
            "eval_id_data_path": str(data_root / "json_2.1.1" / "valid_seen"),
            "eval_ood_data_path": str(data_root / "json_2.1.1" / "valid_unseen"),
            "num_train_games": -1,
            "num_eval_games": -1,
        },
        "logic": {
            "domain": str(data_root / "logic" / "alfred.pddl"),
            "grammar": str(data_root / "logic" / "alfred.twl2"),
        },
        "dagger": {"training": {"max_nb_steps_per_episode": int(max_steps)}},
        "rl": {"training": {"max_nb_steps_per_episode": int(max_steps)}},
        "general": {"training_method": "dagger"},
    }


def build_task_from_gamefile(game_path: str | Path, dataset_root: str | Path) -> Dict[str, Any]:
    game_path = Path(game_path).expanduser().resolve()
    dataset_root = Path(dataset_root).expanduser().resolve()
    traj_path = game_path.with_name("traj_data.json")
    traj_data = json.loads(traj_path.read_text(encoding="utf-8"))
    ann = _primary_annotation(traj_data)
    task_type = str(traj_data.get("task_type", "") or "")
    pddl_params = dict(traj_data.get("pddl_params", {}) or {})
    scene = dict(traj_data.get("scene", {}) or {})
    rel = game_path.relative_to(dataset_root)
    split = rel.parts[0] if rel.parts else "unknown"
    task_desc = str(ann.get("task_desc", "") or task_type).strip()
    high_descs = [str(item).strip() for item in ann.get("high_descs", []) or [] if str(item).strip()]
    return {
        "id": str(rel).replace("\\", "/"),
        "domain": "alfworld",
        "split": split,
        "official_split": OFFICIAL_SPLIT_MAP.get(split, split),
        "task_type": task_type,
        "instruction": task_desc,
        "instruction_only": task_desc,
        "task_desc": task_desc,
        "high_descs": high_descs,
        "task_family": task_type,
        "operation_family": _infer_operation_family(task_type, pddl_params),
        "state_signature": {
            "split": split,
            "scene_num": scene.get("scene_num"),
            "floor_plan": scene.get("floor_plan"),
            "object_target": pddl_params.get("object_target"),
            "parent_target": pddl_params.get("parent_target"),
            "toggle_target": pddl_params.get("toggle_target"),
            "object_sliced": pddl_params.get("object_sliced"),
        },
        "game_path": str(game_path),
        "traj_path": str(traj_path),
    }
