"""
MoA-Evo-T2S: Multi-Domain Trajectory-Driven Skill Evolution

融合 Trace2Skill 轨迹蒸馏 + MoA-Evo 多智能体进化

三阶段流程:
1. Multi-Domain Trajectory Generation: MoA 在多领域并行 rollout
2. MoA-Driven Patch Proposal: Error/Success Analyst × MoA 并行分析
3. Cross-Domain Skill Consolidation: 域内+跨域两层合并
"""

import json
import re
import os
import sys
import hashlib
import time
import base64
import ssl
import shlex
import subprocess
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass, field
from typing import Any, List, Dict, Optional, Set
from collections import defaultdict

# 添加 src 到 path 以便导入 skill_library
if __name__ == "__main__" or "." not in sys.path:
    _src_dir = os.path.dirname(os.path.abspath(__file__))
    if _src_dir not in sys.path:
        sys.path.insert(0, _src_dir)

from memory.compiler import ContextCompiler
from memory.decay import apply_decay
from memory.migration import migrate_diagnosis, migrate_skill
from memory.objects import (
    EpisodeCase,
    FailureGuard,
    FailureGuardCandidate,
    PlanTemplate,
    ProtoMemoryCandidate,
    ProceduralSkill,
    ProceduralSkillCandidate,
    RepairOperator,
    RepairOperatorCandidate,
)
from memory.promotion import cluster_support_cases, should_promote, summarize_candidate
from memory.retrieval import MemoryRetriever
from memory.schema import FAILURE_SIGNATURES, build_query_context, infer_failure_signature, normalize_failure_signature
from memory.store import MemoryStore
from prompts.planner_context import render_planner_memory
from prompts.repair_context import render_repair_memory


BIGMODEL_LOCAL_CONFIG_PATH = os.path.expanduser("~/.config/skill_moa/bigmodel_coding_paas.json")


def _load_bigmodel_local_config() -> Dict[str, str]:
    try:
        with open(BIGMODEL_LOCAL_CONFIG_PATH, "r", encoding="utf-8") as f:
            data = json.load(f)
    except (FileNotFoundError, json.JSONDecodeError, OSError):
        return {}
    if not isinstance(data, dict):
        return {}
    return {
        "url": str(data.get("url", "")).strip(),
        "api_key": str(data.get("api_key", "")).strip(),
    }


@dataclass
class Trajectory:
    """单条执行轨迹，带领域标注"""
    task_id: str
    domain: str
    task_input: str
    trajectory: List[Dict]  # [{"role": "user/assistant", "content": ...}]
    success: bool
    error: Optional[str] = None
    final_answer: Optional[str] = None
    step_types: List[str] = field(default_factory=list)  # 步骤类型标注
    task_family: str = ""
    operation_family: List[str] = field(default_factory=list)
    state_signature: Dict[str, Any] = field(default_factory=dict)
    used_memory_ids: List[str] = field(default_factory=list)
    used_memory_by_role: Dict[str, List[str]] = field(default_factory=dict)


@dataclass
class MemoryCandidateRecord:
    candidate_id: str
    candidate_type: str
    source_trajectory_id: str
    domain: str
    stage: str
    content: Dict[str, Any]
    confidence: float
    rationale: str
    support_case_ids: List[str] = field(default_factory=list)
    step_types: List[str] = field(default_factory=list)


@dataclass
class SkillGraphNode:
    """技能图节点"""
    skill_id: str
    content: str
    domains: List[str]  # 所属领域列表
    confidence: float
    usage_count: int = 0
    success_count: int = 0
    patch_ids: List[str] = field(default_factory=list)


@dataclass
class SkillGraphEdge:
    """技能图跨域边"""
    from_node: str
    to_node: str
    relation: str  # "cross_domain_pattern"
    domains: List[str]


class TypedMemoryManager:
    def __init__(self) -> None:
        self.store = MemoryStore()
        self.retriever = MemoryRetriever(self.store)
        self.compiler = ContextCompiler(self.retriever)

    def _infer_task_family(self, task_keywords: List[str], task_step_types: List[str], task_input: str = "") -> str:
        text = " ".join(task_keywords + task_step_types + [task_input]).lower()
        if "test" in text:
            return "testing"
        if any(token in text for token in ["repair", "fix", "debug"]):
            return "debugging"
        if any(token in text for token in ["plan", "strategy"]):
            return "planning"
        if any(token in text for token in ["search", "lookup", "retrieve"]):
            return "lookup"
        return "general"

    def build_query_context(
        self,
        task_id: str,
        task_domain: str,
        task_keywords: Optional[List[str]] = None,
        task_step_types: Optional[List[str]] = None,
        task_family: str = "",
        operation_family: Optional[List[str]] = None,
        sheet_signature: Optional[Dict[str, object]] = None,
        state_signature: Optional[Dict[str, object]] = None,
        stage: str = "",
    ) -> Dict[str, object]:
        keywords = task_keywords or []
        steps = task_step_types or []
        inferred_family = task_family or self._infer_task_family(keywords, steps)
        return {
            **build_query_context(
                task_id=task_id,
                task_family=inferred_family,
                operation_family=operation_family or steps or ["general"],
                sheet_signature=sheet_signature or {},
                state_signature=state_signature or {},
                user_goal_signature={
                    "task_domain": task_domain,
                    "task_keywords": keywords,
                    "task_step_types": steps,
                },
                stage=stage,
            ),
            "task_domain": task_domain,
            "task_keywords": keywords,
            "task_step_types": steps,
        }

    def ingest_legacy_skill(self, legacy_skill: Any) -> bool:
        task_family = legacy_skill.transfer_scope[0] if getattr(legacy_skill, "transfer_scope", []) else "general"
        operation_family = ["repair"] if getattr(legacy_skill, "memory_type", "") in {"repair_case", "verifier_fix"} else ["plan"]
        migrated = migrate_skill(legacy_skill, task_family=task_family, operation_family=operation_family)
        added = False
        for item in migrated:
            self.store.save_object(item)
            added = True
        return added

    def ingest_legacy_diagnosis(self, legacy_diagnosis: Any) -> None:
        query_ctx = self.build_query_context(
            task_id=getattr(legacy_diagnosis, "task_id", ""),
            task_domain=getattr(legacy_diagnosis, "domain", "general"),
            task_keywords=[],
            task_step_types=["repair"],
            task_family="general",
            operation_family=["repair"],
            stage="repair",
        )
        for item in migrate_diagnosis(legacy_diagnosis, query_ctx):
            self.store.save_object(item)

    def build_planner_context(self, query_ctx: Dict[str, object]) -> Dict[str, object]:
        return self.compiler.build_planner_context(query_ctx)

    def build_executor_context(self, query_ctx: Dict[str, object], current_subgoal: str = "") -> Dict[str, object]:
        return self.compiler.build_executor_context(query_ctx, current_subgoal=current_subgoal)

    def build_repair_context(self, query_ctx: Dict[str, object], failure_signature: str, verifier_feedback: str = "") -> Dict[str, object]:
        return self.compiler.build_repair_context(query_ctx, failure_signature=failure_signature, verifier_feedback=verifier_feedback)

    def retrieve_for_all_proposers(
        self,
        task_domain: str,
        task_keywords: Optional[List[str]] = None,
        top_k_per: int = 2,
        task_step_types: Optional[List[str]] = None,
        task_family: str = "",
        operation_family: Optional[List[str]] = None,
        state_signature: Optional[Dict[str, object]] = None,
        libraries: Optional[List[str]] = None,
        memory_types: Optional[List[str]] = None,
    ) -> Dict[str, List[object]]:
        query_ctx = self.build_query_context(
            task_id="",
            task_domain=task_domain,
            task_keywords=task_keywords,
            task_step_types=task_step_types,
            task_family=task_family,
            operation_family=operation_family,
            state_signature=state_signature,
            stage="planner",
        )
        planner_ctx = self.build_planner_context(query_ctx)
        return {
            "Proposer_A": planner_ctx["active_plan_templates"][:top_k_per],
            "Proposer_B": planner_ctx["active_procedural_skills"][:top_k_per],
            "Proposer_C": planner_ctx["active_failure_guards"][:top_k_per],
        }

    def retrieve_repair_bundle(
        self,
        task_id: str,
        task_domain: str,
        task_keywords: Optional[List[str]] = None,
        task_step_types: Optional[List[str]] = None,
        task_family: str = "",
        operation_family: Optional[List[str]] = None,
        state_signature: Optional[Dict[str, object]] = None,
        failure_signature: str = "UNKNOWN_FAILURE",
        verifier_feedback: str = "",
    ) -> Dict[str, object]:
        query_ctx = self.build_query_context(
            task_id=task_id,
            task_domain=task_domain,
            task_keywords=task_keywords,
            task_step_types=task_step_types,
            task_family=task_family,
            operation_family=operation_family,
            state_signature=state_signature,
            stage="repair",
        )
        return self.build_repair_context(query_ctx, failure_signature=failure_signature, verifier_feedback=verifier_feedback)

    def promote(self, memory_id: str, success: bool = True) -> None:
        obj = self.store.get(memory_id)
        if obj is None:
            return
        obj.usage_count = getattr(obj, "usage_count", 0) + 1
        if success:
            obj.win_count = getattr(obj, "win_count", 0) + 1
            obj.confidence = min(1.0, getattr(obj, "confidence", 0.0) + 0.02)
        else:
            obj.loss_count = getattr(obj, "loss_count", 0) + 1
            obj.confidence = max(0.0, getattr(obj, "confidence", 0.0) - 0.03)

    def decay_all(self) -> None:
        apply_decay(self.store)

    def memory_items(self) -> Dict[str, List[Dict[str, Any]]]:
        return self.store.export_items()

    def get_stats(self) -> Dict[str, int]:
        return {
            "plan_templates": len(self.store.plan_templates),
            "episode_cases": len(self.store.episode_cases),
            "failure_guards": len(self.store.failure_guards),
            "procedural_skills": len(self.store.procedural_skills),
            "repair_operators": len(self.store.repair_operators),
            "failure_guard_candidates": len(self.store.failure_guard_candidates),
            "procedural_skill_candidates": len(self.store.procedural_skill_candidates),
            "repair_operator_candidates": len(self.store.repair_operator_candidates),
            "proto_memory_candidates": len(self.store.proto_memory_candidates),
        }


class LLMClient:
    """LLM 调用客户端，支持多 key 轮换"""
    _keys: list[str] = []
    _default_coding_paas_key = ""
    _key_idx = 0
    _lock = __import__('threading').Lock()
    _serial_lock = __import__('threading').Lock()

    def __init__(self, api_key: str = None, model: str = "glm-4-flash"):
        self.model = model
        local_cfg = _load_bigmodel_local_config()
        self.coding_paas_url = os.environ.get(
            "BIGMODEL_CODING_PAAS_URL",
            local_cfg.get("url") or "https://open.bigmodel.cn/api/coding/paas/v4/chat/completions",
        ) or "https://open.bigmodel.cn/api/coding/paas/v4/chat/completions"
        if api_key:
            self._current_key = api_key
        elif os.environ.get("BIGMODEL_CODING_PAAS_API_KEY"):
            self._current_key = os.environ["BIGMODEL_CODING_PAAS_API_KEY"]
        elif local_cfg.get("api_key"):
            self._current_key = local_cfg["api_key"]
        elif os.environ.get("ZHIPUAI_API_KEY"):
            self._current_key = os.environ["ZHIPUAI_API_KEY"]
        else:
            self._current_key = self._default_coding_paas_key
        if not self._current_key and not self._should_use_remote_qwen(self.model):
            raise RuntimeError(
                "No API key configured. Set BIGMODEL_CODING_PAAS_API_KEY or ZHIPUAI_API_KEY, "
                "or pass --api-key."
            )
        if self._should_use_remote_qwen(self.model):
            self.provider = "remote_qwen"
            self.client = None
            self.remote_ssh_target = os.environ.get("REMOTE_QWEN_SSH_TARGET", "qiwei@172.28.30.181")
            self.remote_conda_env = os.environ.get("REMOTE_QWEN_CONDA_ENV", "py311")
            self.remote_script = os.environ.get("REMOTE_QWEN_SCRIPT", "/home/qiwei/skill_moa_remote/qwen_single.py")
            self.remote_endpoint = os.environ.get("REMOTE_QWEN_ENDPOINT", "http://172.28.30.181:18080/chat")
        elif self._should_use_openrouter(self._current_key, self.model):
            self.provider = "openrouter"
            self.client = None
        else:
            self.provider = "coding_paas"
            self.client = None

    @staticmethod
    def _should_use_openrouter(api_key: str, model: str) -> bool:
        key = str(api_key or "")
        mid = str(model or "")
        return key.startswith("sk-or-v1-") or "/" in mid

    @staticmethod
    def _should_use_remote_qwen(model: str) -> bool:
        mid = str(model or "").strip().lower()
        return mid in {"qwen3-8b-remote", "remote/qwen3-8b", "remote-qwen3-8b"}

    def _call_openrouter(self, system: str, user: str, max_tokens: int, temperature: float) -> tuple[str, int]:
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "max_tokens": max_tokens,
            "temperature": temperature,
        }
        req = urllib.request.Request(
            "https://openrouter.ai/api/v1/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            method="POST",
        )
        req.add_header("Authorization", f"Bearer {self._current_key}")
        req.add_header("Content-Type", "application/json")
        req.add_header("HTTP-Referer", "https://localhost")
        req.add_header("X-Title", "skill-moa")
        with urllib.request.urlopen(req, timeout=60, context=ssl.create_default_context()) as response:
            data = json.loads(response.read().decode("utf-8", "ignore"))
        choices = data.get("choices") or []
        if not choices:
            raise RuntimeError(f"OpenRouter returned no choices for model={self.model}")
        message = choices[0].get("message") or {}
        content = message.get("content") or ""
        usage = data.get("usage") or {}
        total_tokens = int(usage.get("total_tokens") or 0)
        return content, total_tokens

    def _call_remote_qwen(self, system: str, user: str, max_tokens: int, temperature: float) -> tuple[str, int]:
        payload = {
            "system": system,
            "user": user,
            "max_new_tokens": max_tokens,
            "temperature": temperature,
        }
        if self.remote_endpoint:
            req = urllib.request.Request(
                self.remote_endpoint,
                data=json.dumps(payload).encode("utf-8"),
                method="POST",
            )
            req.add_header("Content-Type", "application/json")
            with urllib.request.urlopen(req, timeout=180, context=ssl.create_default_context()) as response:
                data = json.loads(response.read().decode("utf-8", "ignore"))
            return str(data.get("content", "")), int(data.get("total_tokens") or 0)

        payload_b64 = base64.b64encode(json.dumps(payload).encode("utf-8")).decode("ascii")
        remote_cmd = " ".join(
            [
                shlex.quote("/home/qiwei/miniconda/bin/conda"),
                "run",
                "-n",
                shlex.quote(self.remote_conda_env),
                "python",
                shlex.quote(self.remote_script),
                "--payload-b64",
                shlex.quote(payload_b64),
            ]
        )
        result = subprocess.run(
            ["ssh", self.remote_ssh_target, remote_cmd],
            capture_output=True,
            text=True,
            timeout=180,
            check=False,
        )
        if result.returncode != 0:
            stderr = (result.stderr or "").strip()
            stdout = (result.stdout or "").strip()
            detail = stderr or stdout or f"ssh returncode={result.returncode}"
            raise RuntimeError(f"remote qwen call failed: {detail[:500]}")
        raw = (result.stdout or "").strip()
        json_match = re.search(r"\{[\s\S]*\}\s*$", raw)
        if not json_match:
            raise RuntimeError(f"remote qwen returned no JSON payload: {raw[-500:]}")
        data = json.loads(json_match.group())
        return str(data.get("content", "")), int(data.get("total_tokens") or 0)

    def _call_coding_paas(self, system: str, user: str, max_tokens: int, temperature: float) -> tuple[str, int]:
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "max_tokens": max_tokens,
            "temperature": temperature,
        }
        if self.model.startswith("glm-4.7"):
            payload["thinking"] = {"type": "disabled"}
        req = urllib.request.Request(
            self.coding_paas_url,
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Authorization": f"Bearer {self._current_key}",
                "Content-Type": "application/json",
            },
            method="POST",
        )
        last_error = None
        for attempt in range(3):
            try:
                with urllib.request.urlopen(req, timeout=120) as response:
                    data = json.loads(response.read().decode("utf-8", "ignore"))
                choices = data.get("choices") or []
                if not choices:
                    raise RuntimeError(f"coding paas returned no choices for model={self.model}")
                message = choices[0].get("message") or {}
                content = str(message.get("content") or "")
                usage = data.get("usage") or {}
                return content, int(usage.get("total_tokens") or 0)
            except urllib.error.HTTPError as exc:
                error_body = exc.read().decode("utf-8", errors="replace")
                retryable = exc.code in {429, 500, 502, 503, 504}
                last_error = RuntimeError(f"coding paas http {exc.code}: {error_body[:500]}")
                if not retryable or attempt == 2:
                    raise last_error
            except Exception as exc:  # noqa: BLE001
                text = str(exc).lower()
                retryable = any(token in text for token in ["timed out", "connection reset", "remote end closed", "temporary failure"])
                last_error = exc
                if not retryable or attempt == 2:
                    raise
            time.sleep(5 * (attempt + 1))
        raise last_error or RuntimeError("coding paas request failed")

    def call(self, system: str, user: str, max_tokens: int = 512, temperature: float = 0.3) -> tuple[str, int]:
        if self.provider == "remote_qwen":
            return self._call_remote_qwen(system, user, max_tokens, temperature)
        if self.provider == "openrouter":
            return self._call_openrouter(system, user, max_tokens, temperature)
        return self._call_coding_paas(system, user, max_tokens, temperature)


class MoAProposer:
    """MoA Proposer 角色"""
    def __init__(self, name: str, system_prompt: str, client: LLMClient):
        self.name = name
        self.system_prompt = system_prompt
        self.client = client

    def propose(self, query: str, max_tokens: int = 256, temperature: float = 0.6) -> tuple[str, int]:
        response, tokens = self.client.call(self.system_prompt, query, max_tokens, temperature)
        return response.strip(), tokens


class MoAAggregator:
    """MoA Aggregator 角色"""
    def __init__(self, system_prompt: str, client: LLMClient):
        self.system_prompt = system_prompt
        self.client = client

    def aggregate(self, query: str, proposals: List[str], max_tokens: int = 256) -> tuple[str, int]:
        proposal_block = "\n\n".join(
            f"[Proposal {idx}]:\n{p}" for idx, p in enumerate(proposals, start=1)
        )
        user = f"{query}\n\nCandidate proposals:\n{proposal_block}"
        response, tokens = self.client.call(self.system_prompt, user, max_tokens, temperature=0.2)
        return response.strip(), tokens


class MoAEvoT2S:
    """
    MoA-Evo-T2S 框架主类

    融合 Trace2Skill + MoA-Evo 的多领域技能进化框架
    """

    # Proposer 系统提示词
    PROPOSER_SYSTEMS = [
        "You are Proposer A. Focus on extracting the most relevant evidence and propose a concise answer.",
        "You are Proposer B. Decompose the problem into steps, then propose a concise answer.",
        "You are Proposer C. Be conservative, check for ambiguity, and propose a concise answer only if supported.",
    ]

    AGGREGATOR_SYSTEM = (
        "You are the final aggregator. You will see several candidate answers to the same question. "
        "Pick or synthesize the best final answer."
    )

    PATCH_ONLY_AGGREGATOR_SYSTEM = (
        "You are the final aggregator for a repository patching task. "
        "You will see several candidate patches for the same issue. "
        "Return ONLY the best unified diff patch. "
        "Do not explain. Do not summarize. Do not ask for more context. "
        "If one candidate already contains a valid patch, prefer selecting and minimally cleaning that patch."
    )

    REPAIR_SYSTEM = (
        "You are a repair pass. You will be given a task, a draft final answer, targeted repair memories, and prior diagnoses. "
        "Revise the draft only if the memories clearly apply. Preserve correct parts, fix missing structure, and obey the output contract exactly. "
        "When a repair template is present, follow its ordered structure instead of improvising. "
        "Do not ignore hard constraints from self-checks or diagnoses."
    )

    FILE_OUTPUT_CONTRACT = """# Output Contract
This task expects a concrete file deliverable.
Return ONLY one complete fenced content block for the target file.
Do not add explanation, bullets, notes, or prose before or after the block.
Do not describe what to save; output the exact final file contents only.
If the task says to overwrite an existing file, return the full replacement file.
"""

    # Skill Merge Agent - 将多个 Analyst 输出合并为结构化 Skill
    SKILL_MERGE_SYSTEM = """You are a Skill Architect. Synthesize multiple analyst outputs into one reusable skill.

Your job is not to restate the task. Your job is to extract the operational rule that would transfer to similar tasks.

CRITICAL:
- Prefer pattern-level or policy-level skills only.
- Do NOT output task-specific recipes such as "implement palindrome checker", "edit workspace/utils.py", or any advice tied to a single filename, function name, or benchmark task.
- Do NOT output vague advice such as "be careful", "check thoroughly", "write more tests", or "debug carefully".
- action_rule must describe what the agent should concretely do.
- verification must describe a concrete check the agent can run mentally or operationally.

Output this EXACT JSON structure:
{
    "trigger": "When does this skill apply? (When X situation occurs...)",
    "failure_pattern": "What is the common failure mode?",
    "action_rule": "What should you do? (Concrete, operational rule)",
    "verification": "How to verify you did it right? (Concrete check)",
    "abstraction_level": "policy-level OR pattern-level OR task-level",
    "transfer_scope": ["generalized task types only"],
    "confidence": 0.0-1.0
}

GOOD EXAMPLES:
- trigger: "When writing pytest tests for class methods with a reusable object"
- action_rule: "If a test function takes an object parameter, define it as a pytest fixture; otherwise instantiate it locally and do not leave an undeclared fixture-style parameter."
- verification: "Run pytest and confirm there is no fixture binding error before checking assertions."

BAD EXAMPLES:
- action_rule: "Implement the palindrome checker"
- action_rule: "Write better tests"
- transfer_scope: ["palindrome checker", "calculator tests"]

REMEMBER:
- transfer_scope must contain generalized categories, not task names.
- If you cannot abstract beyond the specific task, output task-level and it will be filtered.
- Output ONLY the JSON, with no explanation."""

    # Error Analyst × MoA 的多个分析视角
    ERROR_ANALYST_SYSTEMS = [
        "You are Error Analyst (A⁻_pattern). Focus on identifying failure patterns in the trajectory.",
        "You are Error Analyst (A⁻_rootcause). Focus on tracing the root cause of failures.",
        "You are Error Analyst (A⁻_prevention). Focus on suggesting how to prevent future failures.",
    ]

    # Success Analyst × MoA 的多个分析视角
    SUCCESS_ANALYST_SYSTEMS = [
        "You are Success Analyst (A⁺_step). Focus on the key steps that led to success.",
        "You are Success Analyst (A⁺_principle). Focus on the underlying principles of success.",
        "You are Success Analyst (A⁺_pattern). Focus on identifying recurring success patterns.",
    ]

    SKILL_SECTIONS = [
        "Step-by-Step Guide",
        "Best Practices",
        "Error Prevention",
        "Tool Usage",
        "Common Pitfalls",
    ]

    ANALYST_FEWSHOT = """Few-shot examples:

Example 1
Task sketch: Python pytest tests for a class reuse an object named `calc` across tests.
Observed issue: The test file looks complete, but the object is used as a fixture-style parameter without a matching fixture definition.
Good analyst JSON:
{
  "is_reusable": true,
  "task_specific_risk": 0.15,
  "label_noise_risk": 0.1,
  "missed_step": "The test structure did not define a matching fixture for the reused object parameter.",
  "wrong_assumption": "A pytest test can safely declare an object parameter without creating the fixture that provides it.",
  "concrete_fix": "Define the reused object with @pytest.fixture, or remove the parameter and instantiate it locally instead of mixing both patterns.",
  "verification_check": "Run pytest and confirm there is no fixture-not-found or argument binding error.",
  "transfer_scope": ["pytest test authoring", "python fixture setup", "class method unit tests"],
  "confidence": 0.96,
  "skill_location": "Error Prevention"
}

Example 2
Task sketch: Implement a palindrome checker that should ignore case and punctuation.
Observed issue: The successful solution first normalizes the input before comparing it to the reverse.
Good analyst JSON:
{
  "is_reusable": true,
  "task_specific_risk": 0.1,
  "label_noise_risk": 0.05,
  "missed_step": "Direct string comparison would skip the normalization step required by the task constraints.",
  "wrong_assumption": "Raw text can be compared directly even when spaces, punctuation, and capitalization should be ignored.",
  "concrete_fix": "Normalize the string first by lowercasing it and filtering to alphanumeric characters before running the symmetry check.",
  "verification_check": "Test mixed-case, punctuation-heavy, empty, and single-character inputs.",
  "transfer_scope": ["string normalization", "case-insensitive text processing", "symmetry checks"],
  "confidence": 0.9,
  "skill_location": "Best Practices"
}

Example 3
Task sketch: Python code runs but produces wrong numeric results because of boundary and operator mistakes.
Observed issue: The decisive repair checks loop bounds, comparison operators, and division semantics against boundary examples.
Good analyst JSON:
{
  "is_reusable": true,
  "task_specific_risk": 0.2,
  "label_noise_risk": 0.1,
  "missed_step": "The debugging process did not explicitly validate boundary values and operator semantics against the expected examples.",
  "wrong_assumption": "If the program runs, the arithmetic and comparison logic is probably already correct.",
  "concrete_fix": "Inspect loop bounds, comparison operators, and arithmetic operators against the exact boundary examples before changing function signatures.",
  "verification_check": "Re-run the boundary examples, including threshold equality, base cases, and non-integer division cases.",
  "transfer_scope": ["logic bug debugging", "boundary condition repair", "numeric helper validation"],
  "confidence": 0.93,
  "skill_location": "Error Prevention"
}"""

    WRITER_FEWSHOT = """Few-shot examples:

Example A
Analyst summary:
- missed_step: no matching fixture for reused test object parameter
- wrong_assumption: pytest parameter can exist without fixture provider
- concrete_fix: define @pytest.fixture or instantiate locally, but do not mix both patterns
- verification_check: run pytest and confirm no fixture binding error
Good final skill JSON:
{
  "trigger": "When writing pytest tests for class methods in Python and reusing an object across multiple test cases",
  "failure_pattern": "The generated tests declare a fixture-style object parameter without defining the fixture that provides it, or they mix a global instance with an undeclared fixture argument.",
  "action_rule": "If a test function takes an object parameter, define it explicitly with @pytest.fixture. Otherwise, remove the parameter and instantiate the object locally. Do not mix a global instance with an undeclared fixture parameter of the same name.",
  "verification": "Run pytest and confirm there is no fixture-not-found or argument binding error before checking assertions.",
  "abstraction_level": "pattern-level",
  "transfer_scope": ["pytest test authoring", "python fixture setup", "class method unit tests"],
  "confidence": 0.96
}

Example B
Analyst summary:
- missed_step: no normalization before comparison
- wrong_assumption: raw text can be compared directly
- concrete_fix: lowercase and filter to alphanumeric content before symmetry check
- verification_check: test mixed-case, punctuation-heavy, empty, and single-character inputs
Good final skill JSON:
{
  "trigger": "When implementing string checks whose correctness depends on case-insensitive or punctuation-insensitive comparison",
  "failure_pattern": "The implementation compares raw strings directly and mishandles capitalization, spaces, punctuation, or other non-alphanumeric characters.",
  "action_rule": "Normalize the input first: convert characters to lowercase, filter to alphanumeric content only, then perform the symmetry or equality check on the cleaned string.",
  "verification": "Test at least one mixed-case input, one punctuation-heavy input, an empty string, and a single-character input.",
  "abstraction_level": "pattern-level",
  "transfer_scope": ["string normalization", "case-insensitive text processing", "symmetry checks"],
  "confidence": 0.9
}"""

    TASK_KEYWORD_STOPWORDS = {
        "that", "with", "from", "into", "this", "when", "then", "than",
        "write", "given", "using", "should", "would", "could", "their",
        "there", "about", "after", "before", "while", "where", "which",
        "task", "workspace", "module", "python", "file", "function",
        "need", "required", "create", "implement", "make",
    }

    TASK_STEP_HINTS = {
        "SEARCH": {"search", "find", "lookup", "inspect", "read", "locate", "identify"},
        "DERIVE": {"calculate", "compute", "derive", "trace", "debug", "analyze"},
        "CHECK": {"check", "verify", "validate", "test", "assert", "confirm"},
        "PLAN": {"plan", "decompose", "break down", "steps", "strategy"},
        "WRITE": {"write", "create", "edit", "update", "fix", "implement"},
    }

    def __init__(
        self,
        client: LLMClient,
        config: Optional[Dict] = None,
        skill_client: Optional[LLMClient] = None,
        writer_client: Optional[LLMClient] = None,
    ):
        self.client = client
        self.skill_client = skill_client or client
        self.writer_client = writer_client or self.skill_client
        default_config = self._default_config()
        if config:
            default_config.update(config)
        self.config = default_config

        # 初始化 MoA Proposers
        self.proposers = [
            MoAProposer(f"Proposer_{i}", sys, client)
            for i, sys in enumerate(self.PROPOSER_SYSTEMS)
        ]
        aggregator_system = default_config.get("aggregator_system", self.AGGREGATOR_SYSTEM)
        self.aggregator = MoAAggregator(aggregator_system, client)

        # Error/Success Analysts
        self.error_analysts = [
            MoAProposer(f"A⁻_{i}", sys, self.skill_client)
            for i, sys in enumerate(self.ERROR_ANALYST_SYSTEMS)
        ]
        self.success_analysts = [
            MoAProposer(f"A⁺_{i}", sys, self.skill_client)
            for i, sys in enumerate(self.SUCCESS_ANALYST_SYSTEMS)
        ]

        # Gatekeeper / Writer
        self.gatekeeper_agent = MoAProposer("SkillGate", self.SKILL_MERGE_SYSTEM, self.skill_client)
        self.skill_merge_agent = MoAProposer("SkillMerge", self.SKILL_MERGE_SYSTEM, self.writer_client)

        # Skill Graph
        self.skill_graph_nodes: Dict[str, SkillGraphNode] = {}
        self.skill_graph_edges: List[SkillGraphEdge] = []
        self.node_counter = 0

        # Typed memory manager; keep the attribute name for call-site compatibility.
        self.skill_library = TypedMemoryManager()

    def _default_config(self) -> Dict:
        return {
            "batch_size": 10,
            "max_patches_per_trajectory": 3,
            "merge_rounds": 2,
            "min_confidence": 0.5,
            "moa_proposer_count": 3,
            "analyst_count": 3,
            "proposer_max_tokens": 768,
            "aggregator_max_tokens": 1024,
            "repair_max_tokens": 1024,
        }

    def run(
        self,
        tasks: List[Dict],
        domain: Optional[str] = None,
        initial_skill: Optional[str] = None
    ) -> Dict:
        """
        执行 MoA-Evo-T2S 三阶段流程
        """
        print(f"[MoA-Evo-T2S] Starting...")
        print(f"[MoA-Evo-T2S] Tasks: {len(tasks)}, Domain: {domain or 'multi-domain'}")

        # ========== Stage 1: Multi-Domain Trajectory Generation ==========
        print("\n[Stage 1] Generating trajectories via MoA...")
        trajectories = self._generate_trajectories_moa(tasks, domain, initial_skill)
        print(f"[Stage 1] Generated {len(trajectories)} trajectories")
        print(f"  - Success: {sum(1 for t in trajectories if t.success)}")
        print(f"  - Failed: {sum(1 for t in trajectories if not t.success)}")

        # 按领域分组统计
        domain_stats = defaultdict(lambda: {"success": 0, "failed": 0})
        for t in trajectories:
            if t.success:
                domain_stats[t.domain]["success"] += 1
            else:
                domain_stats[t.domain]["failed"] += 1
        print(f"  Domain stats: {dict(domain_stats)}")

        # ========== Stage 2: MoA-Driven Patch Proposal ==========
        print("\n[Stage 2] Generating patches via MoA-driven analysts...")
        patches = self._generate_patches_moa(trajectories)
        print(f"[Stage 2] Generated {len(patches)} patches")

        # 按领域统计 patches
        patch_domain_stats = defaultdict(int)
        for p in patches:
            patch_domain_stats[p.domain] += 1
        print(f"  Patch domain stats: {dict(patch_domain_stats)}")

        # ========== Stage 3: Cross-Domain Skill Consolidation ==========
        print("\n[Stage 3] Consolidating patches into Skill Graph...")
        skill_result = self._consolidate_patches(patches)
        print(f"[Stage 3] Skill consolidation complete")
        print(f"  - Skill Graph Nodes: {len(self.skill_graph_nodes)}")
        print(f"  - Skill Graph Edges: {len(self.skill_graph_edges)}")

        return {
            "trajectories": trajectories,
            "patches": patches,
            "skill_graph_nodes": self.skill_graph_nodes,
            "skill_graph_edges": self.skill_graph_edges,
            "skill_markdown": skill_result,
            "typed_memory": self.skill_library.memory_items(),
            "domain_stats": dict(domain_stats),
            "patch_domain_stats": dict(patch_domain_stats),
        }

    def _generate_trajectories_moa(
        self,
        tasks: List[Dict],
        domain: Optional[str],
        initial_skill: Optional[str],
        skill_libraries: Optional[List[str]] = None,
    ) -> List[Trajectory]:
        """Stage 1: MoA 驱动的轨迹生成（带 Skill 差异化解码）"""
        trajectories = []

        for idx, task in enumerate(tasks, start=1):
            try:
                task_domain = domain or task.get("domain", "unknown")
                task_input = task.get("instruction") or task.get("input") or ""
                task_query_text = task.get("instruction_only") or task.get("input") or task_input
                task_id = task.get("id", f"task_{idx}")
                print(f"  [Task {idx}/{len(tasks)}] START {task_id} ({task_domain})")
                output_contract = self._build_output_contract(task_input)

                # 提取任务关键词用于 skill 检索
                task_keywords = self._extract_task_keywords(task_query_text)
                task_step_types = self._infer_task_step_types(task_query_text)
                task_family = str(task.get("task_family", "") or "")
                operation_family = list(task.get("operation_family", []) or task_step_types or ["general"])
                state_signature = dict(task.get("state_signature", {}) or {})
                print(
                    f"    keywords={task_keywords[:5]} "
                    f"step_hints={task_step_types}"
                )

                # 为每个 Proposer 检索差异化的 skills
                forced_skill_ids = task.get("forced_skill_ids") or []
                if forced_skill_ids:
                    forced_skills = [
                        self.skill_library.store.get(sid)
                        for sid in forced_skill_ids
                        if self.skill_library.store.get(sid) is not None
                    ]
                    proposer_skills = {
                        "Proposer_A": list(forced_skills),
                        "Proposer_B": list(forced_skills),
                        "Proposer_C": list(forced_skills),
                    }
                else:
                    proposer_skills = self.skill_library.retrieve_for_all_proposers(
                        task_domain=task_domain,
                        task_keywords=task_keywords,
                        top_k_per=2,
                        task_step_types=task_step_types,
                        task_family=task_family,
                        operation_family=operation_family,
                        state_signature=state_signature,
                        libraries=skill_libraries,
                    )

                # MoA 生成 - 每个 Proposer 使用不同的 skill
                proposals = []
                used_skill_ids = []
                used_memory_by_role: Dict[str, List[str]] = {}

                for i, proposer in enumerate(self.proposers):
                    role = f"Proposer_{['A', 'B', 'C'][i]}"

                    # 构建带有差异化 skill 的 prompt
                    skills_for_proposer = proposer_skills.get(role, [])
                    print(
                        f"    [{task_id}] {role} start "
                        f"skills={[self._memory_debug_id(s) for s in skills_for_proposer]}"
                    )
                    skill_fragment = self._build_skill_fragment_for_proposer(skills_for_proposer)

                    full_prompt = skill_fragment + "\n\n" + output_contract + "\n\n# Task\n" + task_input

                    prop, _ = proposer.propose(
                        full_prompt,
                        max_tokens=self.config["proposer_max_tokens"],
                        temperature=0.6,
                    )
                    proposals.append(prop)
                    print(f"    [{task_id}] {role} done chars={len(prop)}")
                    used_memory_by_role[role] = []

                    # 记录被使用的 skill
                    for s in skills_for_proposer:
                        memory_ref = getattr(s, "memory_id", "") or getattr(s, "skill_id", "")
                        if memory_ref:
                            used_skill_ids.append(memory_ref)
                            used_memory_by_role[role].append(memory_ref)

                # Aggregator 综合（不带 skill，保持客观）
                agg_prompt = output_contract + "\n\n# Task\n" + task_input
                print(f"    [{task_id}] Aggregator start proposals={len(proposals)}")
                agg_response, _ = self.aggregator.aggregate(
                    agg_prompt,
                    proposals,
                    max_tokens=self.config["aggregator_max_tokens"],
                )
                agg_response = self._fallback_to_patch_candidate(task_input, agg_response, proposals)
                print(f"    [{task_id}] Aggregator done chars={len(agg_response)}")

                repair_skill_ids = task.get("repair_skill_ids") or forced_skill_ids
                if repair_skill_ids:
                    repair_skills = [
                        self.skill_library.store.get(sid)
                        for sid in repair_skill_ids
                        if self.skill_library.store.get(sid) is not None
                    ]
                else:
                    repair_bundle = self.skill_library.retrieve_repair_bundle(
                        task_id=task_id,
                        task_domain=task_domain,
                        task_keywords=task_keywords,
                        task_step_types=task_step_types,
                        task_family=task_family,
                        operation_family=operation_family,
                        state_signature=state_signature,
                        failure_signature="UNKNOWN_FAILURE",
                    )
                    repair_skills = (
                        ([repair_bundle.get("primary_operator")] if repair_bundle.get("primary_operator") is not None else [])
                        + repair_bundle.get("supporting_operators", [])
                        + repair_bundle.get("repair_guards", [])
                    )
                repair_diagnoses = []
                if repair_skills:
                    print(f"    [{task_id}] Repair start skills={[self._memory_debug_id(s) for s in repair_skills]}")
                    used_memory_by_role["repair"] = []
                    for s in repair_skills:
                        memory_ref = getattr(s, "memory_id", "") or getattr(s, "skill_id", "")
                        if memory_ref:
                            used_skill_ids.append(memory_ref)
                            used_memory_by_role["repair"].append(memory_ref)
                if repair_diagnoses:
                    print(f"    [{task_id}] Repair diagnoses={[d.task_id for d in repair_diagnoses]}")
                if repair_skills or repair_diagnoses:
                    agg_response = self._repair_answer_with_skills(
                        task_input=task_input,
                        draft_answer=agg_response,
                        output_contract=output_contract,
                        skills=repair_skills,
                        diagnoses=repair_diagnoses,
                    )
                    print(f"    [{task_id}] Repair done chars={len(agg_response)}")

                trajectory = [{"role": "assistant", "content": agg_response}]
                success = self._check_success(trajectory, task)

                # Do not promote from generator output unless an explicit verifier/evaluator
                # has set a trustworthy task-level success signal.
                if success:
                    for skill_id in used_skill_ids:
                        self.skill_library.promote(skill_id, success=success)

                traj = Trajectory(
                    task_id=task_id,
                    domain=task_domain,
                    task_input=task_input,
                    trajectory=trajectory,
                    success=success,
                    error=None if success else self._extract_error(trajectory),
                    final_answer=self._extract_final_answer(trajectory),
                    step_types=self._infer_step_types(agg_response),
                    task_family=task_family,
                    operation_family=operation_family,
                    state_signature=state_signature,
                    used_memory_ids=list(dict.fromkeys(used_skill_ids)),
                    used_memory_by_role=used_memory_by_role,
                )
                trajectories.append(traj)
                print(
                    f"  [Task {idx}/{len(tasks)}] END {task_id} "
                    f"success={success} step_types={traj.step_types}"
                )

            except Exception as e:
                print(f"  [Task {idx}/{len(tasks)}] ERROR {task.get('id', f'task_{idx}')}: {e}")
                trajectories.append(Trajectory(
                    task_id=task.get("id", f"task_{len(trajectories)}"),
                    domain=domain or "unknown",
                    task_input=task.get("instruction") or task.get("input") or "",
                    trajectory=[],
                    success=False,
                    error=str(e),
                    task_family=str(task.get("task_family", "") or ""),
                    operation_family=list(task.get("operation_family", []) or []),
                    state_signature=dict(task.get("state_signature", {}) or {}),
                    used_memory_ids=[],
                    used_memory_by_role={},
                ))

        return trajectories

    def _fallback_to_patch_candidate(
        self,
        task_input: str,
        aggregated_response: str,
        proposals: List[str],
    ) -> str:
        """If the aggregator failed to preserve a patch, fall back to the best proposer patch."""
        if not task_input:
            return aggregated_response

        task_lower = task_input.lower()
        expects_patch = (
            "git apply" in task_lower
            or "<patch>" in task_lower
            or "patch file" in task_lower
            or "--- a/" in task_lower
        )
        if not expects_patch:
            return aggregated_response

        patch_pattern = re.compile(r"(<patch>[\s\S]*?</patch>)|(```(?:diff|patch)?[\s\S]*?```)|(^--- a/[\s\S]*)", re.MULTILINE)

        if aggregated_response and patch_pattern.search(aggregated_response):
            return aggregated_response

        for proposal in proposals:
            if proposal and patch_pattern.search(proposal):
                print("    [AggregatorFallback] Using proposer patch because aggregator returned non-patch output.")
                return proposal

        return aggregated_response

    def _extract_task_keywords(self, task_input: str) -> List[str]:
        """从任务输入提取关键词"""
        keywords = set()
        words = re.findall(r"\b[a-zA-Z][\w-]{3,}\b", task_input.lower())
        for word in words:
            if word in self.TASK_KEYWORD_STOPWORDS:
                continue
            if word.isdigit():
                continue
            keywords.add(word)
            if len(keywords) >= 8:
                break
        return sorted(keywords)

    def _infer_task_step_types(self, task_input: str) -> List[str]:
        task_lower = task_input.lower()
        matched = []
        for step_type, hints in self.TASK_STEP_HINTS.items():
            if any(hint in task_lower for hint in hints):
                matched.append(step_type)
        return matched or ["GENERAL"]

    def _build_skill_fragment_for_proposer(self, skills: List[object]) -> str:
        if not skills:
            return ""
        templates = [item for item in skills if isinstance(item, PlanTemplate)]
        procedures = [item for item in skills if isinstance(item, ProceduralSkill)]
        guards = [item for item in skills if isinstance(item, FailureGuard)]
        return render_planner_memory(
            {
                "active_plan_templates": templates,
                "active_procedural_skills": procedures,
                "active_failure_guards": guards,
                "episodic_exemplars": [],
            }
        )

    def _build_skill_fragment_for_repair(self, skills: List[object]) -> str:
        operators = [item for item in skills if isinstance(item, RepairOperator)]
        guards = [item for item in skills if isinstance(item, FailureGuard)]
        return render_repair_memory(
            {
                "failure_signature": "UNKNOWN_FAILURE",
                "repair_operators": operators,
                "repair_guards": guards,
                "verifier_feedback": "",
                "repair_exemplar": None,
            }
        )

    def _build_diagnosis_fragment_for_repair(self, diagnoses: List[EpisodeCase]) -> str:
        if not diagnoses:
            return ""

        lines = [
            "# Prior Failure Diagnoses",
            "Use these as cautionary constraints, not as direct solution templates.",
            "Avoid repeating the same wrong assumption unless the current evidence disproves it.",
            "",
        ]
        for idx, record in enumerate(diagnoses, start=1):
            lines.append(f"[Diagnosis {idx}] task={record.task_id}")
            if record.failure_signature:
                lines.append(f"- Failure signal: {record.failure_signature}")
            if record.postmortem:
                lines.append(f"- Notes: {record.postmortem}")
            lines.append("")
        return "\n".join(lines)

    def _memory_debug_id(self, item: object) -> str:
        for attr in ("memory_id", "skill_id", "candidate_id", "task_id", "name"):
            value = getattr(item, attr, "")
            if value:
                return str(value)
        return type(item).__name__

    def _repair_answer_with_skills(
        self,
        task_input: str,
        draft_answer: str,
        output_contract: str,
        skills: List[object],
        diagnoses: Optional[List[EpisodeCase]] = None,
    ) -> str:
        skill_fragment = self._build_skill_fragment_for_repair(skills)
        diagnosis_fragment = self._build_diagnosis_fragment_for_repair(diagnoses or [])
        prompt = (
            skill_fragment
            + "\n\n"
            + diagnosis_fragment
            + ("\n\n" if diagnosis_fragment else "")
            + "# Repair Instructions\n"
            + "1. Respect repair templates as ordered structural constraints.\n"
            + "2. Respect self-checks as hard requirements.\n"
            + "3. Use diagnoses to avoid repeating known wrong assumptions.\n"
            + "4. Make the smallest change that satisfies the failure signal.\n\n"
            + output_contract
            + "\n\n# Task\n"
            + task_input
            + "\n\n# Current Draft Answer\n"
            + draft_answer
        )
        repaired, _ = self.client.call(
            self.REPAIR_SYSTEM,
            prompt,
            max_tokens=self.config["repair_max_tokens"],
            temperature=0.2,
        )
        return (repaired or draft_answer).strip()

    def _build_output_contract(self, task_input: str) -> str:
        save_matches = re.findall(r"Save[^\n`]*`(workspace/[^`]+)`", task_input, flags=re.IGNORECASE)
        unique_matches = sorted(set(save_matches))
        if len(unique_matches) == 1:
            target = unique_matches[0]
            fence = self._preferred_fence_for_target(target)
            return (
                self.FILE_OUTPUT_CONTRACT
                + f"Target file: `{target}`\n"
                + f"Use a single fenced block with language tag `{fence}`."
            )
        return ""

    def _preferred_fence_for_target(self, target_path: str) -> str:
        suffix = os.path.splitext(target_path)[1].lower()
        mapping = {
            ".py": "python",
            ".json": "json",
            ".md": "markdown",
            ".txt": "text",
            ".csv": "csv",
            ".tsv": "tsv",
            ".html": "html",
            ".xml": "xml",
            ".yaml": "yaml",
            ".yml": "yaml",
        }
        return mapping.get(suffix, "text")

    def _extract_avoidance_hint(self, failure_pattern: str) -> str:
        if not failure_pattern:
            return ""

        for marker in ["Avoid:", "avoid:"]:
            if marker in failure_pattern:
                return failure_pattern.split(marker, 1)[1].strip()

        if "|" in failure_pattern:
            return failure_pattern.split("|", 1)[0].strip()

        return failure_pattern.strip()

    def _generate_patches_moa(self, trajectories: List[Trajectory]) -> List[MemoryCandidateRecord]:
        """Stage 2: MoA 驱动的 typed candidate 生成"""
        all_patches = []

        success_trajs = [t for t in trajectories if t.success]
        failed_trajs = [t for t in trajectories if not t.success]

        print(f"  Processing {len(failed_trajs)} failed trajectories with Error Analyst × MoA...")
        print(f"  Processing {len(success_trajs)} success trajectories with Success Analyst × MoA...")

        # 处理失败轨迹 - Error Analyst (A⁻) × MoA
        for traj in failed_trajs:
            patches = self._extract_patches_from_trajectory_moa(traj, "error")
            all_patches.extend(patches)

        # 处理成功轨迹 - Success Analyst (A⁺) × MoA
        for traj in success_trajs:
            patches = self._extract_patches_from_trajectory_moa(traj, "success")
            all_patches.extend(patches)

        # 过滤低置信度
        filtered_patches = [
            p for p in all_patches
            if p.confidence >= self.config["min_confidence"]
        ]

        return filtered_patches

    def _extract_patches_from_trajectory_moa(
        self,
        trajectory: Trajectory,
        analyst_type: str
    ) -> List[MemoryCandidateRecord]:
        """MoA 驱动的 typed candidate 提取 - 多个分析师并行后聚合"""
        patches = []

        # 选择分析师
        analysts = self.error_analysts if analyst_type == "error" else self.success_analysts
        print(
            f"  [Patch] {trajectory.task_id} analyst_type={analyst_type} "
            f"analysts={len(analysts)} success={trajectory.success}"
        )

        # 并行生成多个分析
        raw_analyses = []
        for idx, analyst in enumerate(analysts, start=1):
            prompt = self._build_analyst_prompt(analyst, trajectory, analyst_type)
            try:
                print(f"    [Patch:{trajectory.task_id}] analyst_{idx} start")
                analysis, _ = analyst.propose(prompt, max_tokens=4096, temperature=0.3)
                raw_analyses.append(analysis)
                print(f"    [Patch:{trajectory.task_id}] analyst_{idx} done chars={len(analysis)}")
            except Exception as e:
                print(f"    [Patch:{trajectory.task_id}] analyst_{idx} error: {e}")

        # Skill Merge Agent 聚合多个分析 → 结构化 Skill
        if raw_analyses:
            print(f"    [Patch:{trajectory.task_id}] merge start analyses={len(raw_analyses)}")
            merged = self._merge_analyses_to_skill(raw_analyses, trajectory, analyst_type)
            patches.extend(merged)
            print(f"    [Patch:{trajectory.task_id}] merge done patches={len(merged)}")
        else:
            print(f"    [Patch:{trajectory.task_id}] no analyses collected")

        return patches[:self.config["max_patches_per_trajectory"]]

    def _aggregate_analyses(
        self,
        analyses: List[str],
        trajectory: Trajectory,
        analyst_type: str
    ) -> List[MemoryCandidateRecord]:
        """MoA 聚合多个分析师的输出"""
        # 简单实现：解析每个分析，提取 patch
        all_items = []

        for analysis in analyses:
            items = self._parse_analyst_response(analysis, trajectory.task_id, analyst_type)
            all_items.extend(items)

        # 按 location 分组，取最高置信度
        location_groups = defaultdict(list)
        for item in all_items:
            location_groups[item["location"]].append(item)

        # 每组取最佳
        patches: List[MemoryCandidateRecord] = []
        for location, items in location_groups.items():
            best = max(items, key=lambda x: x["confidence"])
            patch = MemoryCandidateRecord(
                candidate_id=f"{trajectory.task_id}_{analyst_type}_{len(patches)}",
                candidate_type="procedural_skill" if analyst_type == "success" else "failure_guard",
                source_trajectory_id=trajectory.task_id,
                domain=trajectory.domain,
                stage="planner" if analyst_type == "success" else "repair",
                content={"raw_content": best["content"], "location": location},
                confidence=best["confidence"],
                rationale=best.get("rationale", ""),
                support_case_ids=[trajectory.task_id],
                step_types=trajectory.step_types
            )
            patches.append(patch)

        return patches

    def _merge_analyses_to_skill(
        self,
        analyses: List[str],
        trajectory: Trajectory,
        analyst_type: str
    ) -> List[MemoryCandidateRecord]:
        """使用 Skill Merge Agent 将多个 Analyst 输出合并为 typed candidate。"""
        patches: List[MemoryCandidateRecord] = []

        analyses_text = "\n\n".join([
            f"=== Analysis {i+1} ===\n{a}" for i, a in enumerate(analyses)
        ])
        diagnosis_context = ""

        gate_prompt = f"""You are a skill gatekeeper. Decide whether the analyst outputs justify writing any reusable lesson artifact.

Task domain: {trajectory.domain}
Task result: {'SUCCESS' if trajectory.success else 'FAILED'}
Task summary: {trajectory.task_input[:220]}
Recovered after repair: {bool(getattr(trajectory, 'repaired_from_failure', False))}

Analyst outputs:
{analyses_text}
{diagnosis_context}

Return JSON only:
{{
  "decision": "accept|reject",
  "reason": "short reason",
  "is_label_noise": true,
  "task_specific_risk": 0.0,
  "generic_risk": 0.0,
  "reusability": 0.0,
  "should_enter_main_library": true
}}

Rules:
- Reject only if the lesson is generic, incoherent, or likely caused by noisy success/failure labels.
- If the task is still failed, do NOT approve a reusable repair skill. Failed attempts may support episode cases and promotion candidates, but they do not provide enough evidence for the correct fix.
- Accept if there is a concrete missed step, wrong assumption, operational fix, or useful weak abstraction worth storing as a proto-skill.
- For alfworld state-transition families (`pick_clean_then_place_in_recep`, `pick_heat_then_place_in_recep`, `pick_cool_then_place_in_recep`), accept lessons that encode a reusable completion check, object reacquisition step, or "do not finalize before transition completes" constraint.
- For alfworld `pick_two_obj_and_place`, accept lessons that encode reusable object-identity separation or finishing-one-object-before-switching constraints.
- Reject vague advice such as "be careful with state" unless it includes an explicit trigger plus a concrete postcheck or constraint.
- Output JSON only."""

        candidate_type = "repair_operator" if bool(getattr(trajectory, "repaired_from_failure", False)) else ("procedural_skill" if analyst_type == "success" else "failure_guard")
        writer_prompt = f"""You are an abstraction-first memory writer. Do not jump straight to a formal skill unless the lesson truly survives abstraction.

Few-shot examples:

Example 1:
Input lesson: The successful solution first identified the governing constraint in a multiple-choice reasoning problem, then eliminated options that violated that constraint before selecting the answer.
Output:
{{
  "abstraction_tier": "formal_reusable",
  "recommended_memory_type": "procedural_skill",
  "abstraction_survives_without_terms": true,
  "can_rewrite_with_abstract_operations": true,
  "cross_prompt_transfer_likely": true,
  "specificity_signals": [],
  "abstracted_rule": "For constraint-driven multiple-choice problems, isolate the governing constraint first and eliminate options that violate it before choosing among the remainder.",
  "reason": "This is a transferable reasoning procedure across many question phrasings.",
  "candidate_type": "procedural_skill",
  "stage": "planner",
  "name": "Constraint-First Multiple-Choice Elimination",
  "trigger_signature": {{"task_family": "reasoning_qa", "operation_family": ["multiple_choice", "constraint_check"]}},
  "procedure_steps": ["Identify the main constraint or invariant.", "Eliminate options that violate the constraint.", "Compare the remaining options only after filtering."],
  "invariants": ["Do not choose an option before explicit elimination."],
  "postchecks": ["Confirm the selected option satisfies the governing constraint."],
  "confidence": 0.85
}}

Example 2:
Input lesson: The failed attempt used a named theorem from a narrow math topic incorrectly.
Output:
{{
  "abstraction_tier": "weak_generalizable",
  "recommended_memory_type": "topic_specific_heuristic",
  "abstraction_survives_without_terms": false,
  "can_rewrite_with_abstract_operations": false,
  "cross_prompt_transfer_likely": false,
  "specificity_signals": ["depends on a named theorem", "topic-specific mathematical object"],
  "abstracted_rule": "Verify the applicability conditions before applying a domain-specific theorem.",
  "reason": "The lesson is tied to a narrow theorem and should not be promoted as a formal reusable skill.",
  "candidate_type": "failure_guard",
  "stage": "executor",
  "name": "Domain-Specific Theorem Applicability Check",
  "trigger_signature": {{"task_family": "specialized_math", "operation_family": ["theorem_application"]}},
  "anti_pattern": "Applying a topic-specific theorem without checking prerequisites.",
  "constraint": "Check theorem assumptions before relying on its conclusion.",
  "confidence": 0.70
}}

Example 3:
Input lesson: A failed trajectory guessed a final answer without verifying units, which caused a numeric mismatch.
Output:
{{
  "abstraction_tier": "formal_reusable",
  "recommended_memory_type": "failure_guard",
  "abstraction_survives_without_terms": true,
  "can_rewrite_with_abstract_operations": true,
  "cross_prompt_transfer_likely": true,
  "specificity_signals": [],
  "abstracted_rule": "Do not finalize a numeric answer before checking unit consistency.",
  "reason": "This is a cross-domain negative constraint for quantitative questions.",
  "candidate_type": "failure_guard",
  "stage": "executor",
  "name": "Unit Consistency Before Final Numeric Answer",
  "trigger_signature": {{"task_family": "quantitative_reasoning", "operation_family": ["calculation", "answer_verification"]}},
  "anti_pattern": "Finalizing a numeric answer before aligning units.",
  "constraint": "Check unit consistency before finalizing the answer.",
  "confidence": 0.85
}}

Example 4:
Input lesson: A failed attempt on one specific problem found a useful local trick, but the trick depends on the exact entity names and does not transfer.
Output:
{{
  "abstraction_tier": "episode_only",
  "recommended_memory_type": "episode_only_lesson",
  "abstraction_survives_without_terms": false,
  "can_rewrite_with_abstract_operations": false,
  "cross_prompt_transfer_likely": false,
  "specificity_signals": ["exact entity names", "one-off local trick"],
  "abstracted_rule": "",
  "reason": "Keep this as an episode-level lesson only; it should not become a formal skill or proto-skill.",
  "candidate_type": "failure_guard",
  "stage": "planner",
  "name": "Local One-Off Lesson",
  "trigger_signature": {{"task_family": "episode_only", "operation_family": ["local_case"]}},
  "confidence": 0.50
}}

Example 5:
Input lesson: In a successful alfworld cool-then-place task, the agent first moved the target object into the cooling appliance, then retrieved the same cooled object, and only then performed the final placement.
Output:
{{
  "abstraction_tier": "formal_reusable",
  "recommended_memory_type": "procedural_skill",
  "abstraction_survives_without_terms": true,
  "can_rewrite_with_abstract_operations": true,
  "cross_prompt_transfer_likely": true,
  "specificity_signals": [],
  "abstracted_rule": "For state-transition placement tasks, finish the state transition, retrieve the transitioned object, and only then do the final placement.",
  "reason": "This is a reusable action pattern across clean/heat/cool placement tasks.",
  "candidate_type": "procedural_skill",
  "stage": "executor",
  "name": "Transition Then Retrieve Then Final Place",
  "trigger_signature": {{"task_family": "pick_transition_then_place", "operation_family": ["state_transition", "object_retrieval", "final_place"]}},
  "procedure_steps": ["Move the target object into the transition location or appliance.", "Perform the required state-changing action.", "Retrieve the transitioned object again before final placement.", "Place the transitioned object into the target receptacle only after retrieval."],
  "invariants": ["Do not treat entering the appliance or sink as task completion.", "The final placement step uses the transitioned target object, not an assumed state."],
  "postchecks": ["Confirm the object's required state transition is complete.", "Confirm the target object has been retrieved again before final placement."],
  "confidence": 0.88
}}

Example 6:
Input lesson: In a failed alfworld clean/heat/cool placement attempt, the agent reached the appliance or sink and then tried to finalize the task without confirming the transition completed or that the target object was back in hand.
Output:
{{
  "abstraction_tier": "formal_reusable",
  "recommended_memory_type": "failure_guard",
  "abstraction_survives_without_terms": true,
  "can_rewrite_with_abstract_operations": true,
  "cross_prompt_transfer_likely": true,
  "specificity_signals": [],
  "abstracted_rule": "Do not finalize a transition-then-place task before the transition completes and the target object is retrieved again.",
  "reason": "This is a reusable negative constraint across multiple state-transition tasks.",
  "candidate_type": "failure_guard",
  "stage": "executor",
  "name": "No Final Placement Before Verified Transition",
  "trigger_signature": {{"task_family": "pick_transition_then_place", "operation_family": ["state_transition", "final_place"]}},
  "anti_pattern": "Treating appliance arrival or sink arrival as if the task were already complete.",
  "constraint": "Before final placement, verify the required transition finished and the same target object has been retrieved again.",
  "confidence": 0.90
}}

Example 7:
Input lesson: In a successful alfworld two-object placement task, the agent fully completed the first object, then explicitly reset attention to the second object and did not reuse the first object's identity or destination.
Output:
{{
  "abstraction_tier": "formal_reusable",
  "recommended_memory_type": "procedural_skill",
  "abstraction_survives_without_terms": true,
  "can_rewrite_with_abstract_operations": true,
  "cross_prompt_transfer_likely": true,
  "specificity_signals": [],
  "abstracted_rule": "For two-object placement tasks, finish the first object completely before switching, then explicitly bind the second object's identity and destination again.",
  "reason": "This is a reusable control pattern for multi-object tasks.",
  "candidate_type": "procedural_skill",
  "stage": "executor",
  "name": "Finish First Object Then Rebind Second",
  "trigger_signature": {{"task_family": "pick_two_obj_and_place", "operation_family": ["multi_object", "final_place"]}},
  "procedure_steps": ["Complete the full placement workflow for the first object.", "Before starting the second object, restate or rebind the second object's identity and target receptacle.", "Execute the second object's workflow independently from the first."],
  "invariants": ["Do not carry the first object's identity or destination into the second object's plan."],
  "postchecks": ["Confirm the first object is already in its destination before switching.", "Confirm the current object identity and destination match the second object before final placement."],
  "confidence": 0.86
}}

Task domain: {trajectory.domain}
Task result: {'SUCCESS' if trajectory.success else 'FAILED'}
Task summary: {trajectory.task_input[:220]}
Recovered after repair: {bool(getattr(trajectory, 'repaired_from_failure', False))}
Required candidate_type: {candidate_type}

Analyst outputs:
{analyses_text}
{diagnosis_context}

Return compact JSON only:
{{
  "abstraction_tier": "formal_reusable|weak_generalizable|episode_only",
  "recommended_memory_type": "procedural_skill|failure_guard|repair_operator|topic_specific_heuristic|episode_only_lesson",
  "abstraction_survives_without_terms": true,
  "can_rewrite_with_abstract_operations": true,
  "cross_prompt_transfer_likely": true,
  "specificity_signals": ["..."],
  "abstracted_rule": "...",
  "reason": "...",
  "candidate_type": "procedural_skill|failure_guard|repair_operator",
  "stage": "planner|executor|repair",
  "name": "...",
  "trigger_signature": {{"task_family": "...", "operation_family": ["..."]}},
  "execution_mode": "guideline|template",
  "applicability_checks": ["..."],
  "anti_pattern": "...",
  "constraint": "...",
  "procedure_steps": ["..."],
  "required_lookup_order": ["..."],
  "required_variables": ["..."],
  "invariants": ["..."],
  "forbidden_patterns": ["..."],
  "postchecks": ["..."],
  "failure_signature": "...",
  "applicable_scope": "...",
  "trigger_conditions": ["..."],
  "repair_actions": ["..."],
  "patch_rules": ["..."],
  "must_preserve": ["..."],
  "verification_steps": ["..."],
  "confidence": 0.0
}}

Rules:
- First decide the abstraction tier.
- Use formal_reusable only if the rule still makes sense after removing topic-specific named entities, theorems, lexical items, or one-off facts.
- Use weak_generalizable when there is some transferable structure but it is still too tied to a topic to be a formal skill. In that case still provide abstracted_rule, recommended_memory_type, and trigger_signature.
- Use episode_only when the lesson is mainly a local case lesson.
- topic_specific_heuristic and episode_only_lesson should not be rewritten as formal skills.
- For success trajectories without repair, strongly prefer procedural_skill when formal_reusable is justified.
- For success trajectories, use failure_guard only when the reusable lesson is explicitly avoidant and more natural as a negative constraint than as a positive procedure.
- For failed trajectories, prefer failure_guard when formal_reusable is justified. Do not emit procedural_skill for a failed trajectory unless the abstracted procedure clearly transfers across multiple problem phrasings and is not just a local fix.
- For repaired successes, strongly prefer repair_operator when formal_reusable is justified.
- If the trajectory succeeded and the reusable lesson is a sequence of positive steps, do not collapse it into failure_guard.
- Keep trigger_signature compact and generalized.
- If task domain is spreadsheet and candidate_type is procedural_skill, treat it as a reusable execution template, not a prose tip.
- For spreadsheet procedural_skill, fill applicability_checks, required_lookup_order, forbidden_patterns, and postchecks with concrete structural constraints.
- For spreadsheet repair_operator, failure_signature must be one of: {", ".join(FAILURE_SIGNATURES)}.
- For spreadsheet repair_operator, fill patch_rules and must_preserve with local repair constraints instead of broad advice.
- If task domain is alfworld and the core lesson is "do not finalize before clean/heat/cool completes" or "do not confuse the two target objects", prefer failure_guard even for success trajectories.
- If task domain is alfworld and candidate_type is procedural_skill, include explicit postchecks that confirm the required state transition or object handoff before final placement.
- For alfworld pick_clean_then_place_in_recep, pick_heat_then_place_in_recep, and pick_cool_then_place_in_recep tasks, postchecks should confirm the object completed the state transition and is ready for the final placement step.
- For alfworld pick_two_obj_and_place tasks, invariants or postchecks should keep object identity separate and require finishing the first object before switching to the second.
- For alfworld state-transition tasks, prefer reusable trigger names and checks such as "transition completed", "object retrieved again", and "final placement only after verification" over one-off environment details.
- For alfworld two-object tasks, the useful reusable lesson is usually about control flow and identity separation, not about a specific receptacle or room.
- Do not emit broad advice like "be careful with the environment"; write either an explicit ordered procedure or an explicit blocking constraint.
- Do not mention benchmark ids, exact file paths, or exact task names.
- Output JSON only."""

        try:
            print(f"      [Gate:{trajectory.task_id}] gatekeeper start")
            gate_response, _ = self.gatekeeper_agent.propose(gate_prompt, max_tokens=2048, temperature=0.2)
            print(f"      [Gate:{trajectory.task_id}] gatekeeper done chars={len(gate_response)}")

            gate_match = re.search(r'\{[\s\S]*\}', gate_response)
            if not gate_match:
                print(f"      [Gate:{trajectory.task_id}] no JSON decision")
                return patches

            gate_data = self._parse_llm_json_block(gate_match.group())
            decision = str(gate_data.get("decision", "reject")).strip().lower()
            print(
                f"      [Gate:{trajectory.task_id}] decision={decision} "
                f"reusability={gate_data.get('reusability', 0.0)} "
                f"label_noise={gate_data.get('is_label_noise', False)}"
            )
            if analyst_type == "error":
                episode = self._build_episode_case(trajectory, analyses, gate_data)
                self.skill_library.store.save_object(episode)
            if decision != "accept":
                return patches

            print(f"      [Writer:{trajectory.task_id}] skill_writer start")
            response, _ = self.skill_merge_agent.propose(writer_prompt, max_tokens=2048, temperature=0.2)
            print(f"      [Writer:{trajectory.task_id}] skill_writer done chars={len(response)}")

            # 解析 JSON
            json_match = re.search(r'\{[\s\S]*\}', response)
            if json_match:
                data = self._parse_llm_json_block(json_match.group())
                abstraction_tier = str(data.get("abstraction_tier", "formal_reusable")).strip().lower()
                recommended_memory_type = str(data.get("recommended_memory_type", candidate_type)).strip()
                candidate_type_name = str(data.get("candidate_type", candidate_type)).strip() or candidate_type
                trigger_signature = dict(data.get("trigger_signature", {}) or {})
                if trajectory.task_family:
                    raw_family = str(trigger_signature.get("task_family", "")).strip().lower()
                    if not raw_family or raw_family in {
                        "general",
                        "reasoning_qa",
                        "quantitative_reasoning",
                        "specialized_math",
                        "episode_only",
                        "hle",
                    }:
                        trigger_signature["task_family"] = trajectory.task_family
                if trajectory.operation_family and not trigger_signature.get("operation_family"):
                    trigger_signature["operation_family"] = list(trajectory.operation_family)
                if trajectory.state_signature and not trigger_signature.get("sheet_signature"):
                    trigger_signature["sheet_signature"] = dict(trajectory.state_signature)
                data["trigger_signature"] = trigger_signature
                data["recommended_memory_type"] = recommended_memory_type
                data["abstraction_tier"] = abstraction_tier
                data = self._coerce_structured_candidate_payload(
                    trajectory,
                    data,
                    candidate_type=candidate_type_name,
                    analyst_type=analyst_type,
                )

                if abstraction_tier == "episode_only" or recommended_memory_type == "episode_only_lesson":
                    return patches

                if abstraction_tier == "weak_generalizable" or recommended_memory_type == "topic_specific_heuristic":
                    proto = ProtoMemoryCandidate(
                        candidate_id=f"{trajectory.task_id}_{analyst_type}_proto",
                        candidate_type=str(data.get("candidate_type", candidate_type)).strip(),
                        stage=str(data.get("stage", "repair" if analyst_type == "error" else "planner")).strip(),
                        recommended_memory_type=recommended_memory_type,
                        abstraction_tier=abstraction_tier,
                        abstracted_rule=str(data.get("abstracted_rule", "")).strip(),
                        rationale=str(data.get("reason", "")).strip(),
                        trigger_signature=trigger_signature,
                        support_case_ids=[trajectory.task_id],
                        confidence=float(data.get("confidence", 0.7)),
                    )
                    self.skill_library.store.save_object(proto)
                    print(
                        f"      [Writer:{trajectory.task_id}] routed proto-memory "
                        f"type={proto.candidate_type} tier={proto.abstraction_tier} recommended={proto.recommended_memory_type}"
                    )
                    return patches

                patch = MemoryCandidateRecord(
                    candidate_id=f"{trajectory.task_id}_{analyst_type}_merged",
                    candidate_type=candidate_type_name,
                    source_trajectory_id=trajectory.task_id,
                    domain=trajectory.domain,
                    stage=str(data.get("stage", "repair" if analyst_type == "error" else "planner")).strip(),
                    content=data,
                    confidence=float(data.get("confidence", 0.7)),
                    rationale=str(data.get("constraint") or " ".join(data.get("procedure_steps", [])) or " ".join(data.get("repair_actions", []))).strip(),
                    support_case_ids=[trajectory.task_id],
                    step_types=trajectory.step_types
                )
                candidate_has_content = True
                if patch.candidate_type == "procedural_skill":
                    candidate_has_content = any(str(step).strip() for step in data.get("procedure_steps", []) or [])
                elif patch.candidate_type == "failure_guard":
                    candidate_has_content = bool(
                        str(data.get("anti_pattern", "")).strip() or str(data.get("constraint", "")).strip()
                    )
                elif patch.candidate_type == "repair_operator":
                    candidate_has_content = any(
                        str(step).strip() for step in data.get("repair_actions", []) or []
                    ) or any(
                        str(step).strip() for step in data.get("verification_steps", []) or []
                    )
                if candidate_has_content:
                    candidate_has_content = self._structured_candidate_is_strong_enough(
                        trajectory=trajectory,
                        candidate_type=patch.candidate_type,
                        payload=data,
                    )
                if not candidate_has_content:
                    proto = ProtoMemoryCandidate(
                        candidate_id=f"{trajectory.task_id}_{analyst_type}_proto",
                        candidate_type=patch.candidate_type,
                        stage=patch.stage,
                        recommended_memory_type=str(data.get("recommended_memory_type", patch.candidate_type)).strip(),
                        abstraction_tier="weak_generalizable",
                        abstracted_rule=str(data.get("abstracted_rule", "")).strip(),
                        rationale=str(data.get("reason", "")).strip() or "Downgraded because formal candidate fields were empty.",
                        trigger_signature=trigger_signature,
                        support_case_ids=[trajectory.task_id],
                        confidence=patch.confidence,
                    )
                    self.skill_library.store.save_object(proto)
                    print(
                        f"      [Writer:{trajectory.task_id}] downgraded empty formal candidate "
                        f"to proto type={proto.candidate_type}"
                    )
                    return patches
                patches.append(patch)
                print(
                    f"      [Writer:{trajectory.task_id}] parsed candidate "
                    f"type={patch.candidate_type} stage={patch.stage} confidence={patch.confidence:.2f}"
                )

        except Exception as e:
            print(f"      [Merge:{trajectory.task_id}] fallback aggregate due to error: {e}")
            # Fallback: 使用旧的聚合方法
            return self._aggregate_analyses(analyses, trajectory, analyst_type)

        return patches

    def _build_episode_case(self, trajectory: Trajectory, analyses: List[str], gate_data: Dict) -> EpisodeCase:
        failure_signal = trajectory.error or self._extract_error(trajectory.trajectory) or ""
        verifier_meta = getattr(trajectory, "verifier_meta", {}) or {}
        failure_trace = []
        if trajectory.trajectory:
            first = trajectory.trajectory[0]
            if isinstance(first, dict):
                failure_trace.append(
                    {
                        "error": failure_signal,
                        "script_excerpt": "\n".join(str(first.get("content", "")).splitlines()[:20]),
                    }
                )
        return EpisodeCase(
            memory_id=f"episode:{trajectory.task_id}",
            task_id=trajectory.task_id,
            split="unknown",
            task_family=trajectory.task_family or self.skill_library._infer_task_family(self._extract_task_keywords(trajectory.task_input), trajectory.step_types, trajectory.task_input),
            operation_family=trajectory.operation_family or trajectory.step_types or ["GENERAL"],
            sheet_signature=dict(trajectory.state_signature),
            state_signature={"domain": trajectory.domain, **dict(trajectory.state_signature)},
            plan_text="",
            execution_trace=trajectory.trajectory[:3],
            failure_stage="repair",
            failure_signature=infer_failure_signature(
                failure_trace,
                verifier_meta or failure_signal,
                {},
                llm_client=self.skill_client,
            ),
            postmortem=" | ".join([str(gate_data.get("reason", "")).strip()] + analyses[:1]).strip(),
            outcome="failure",
            verifier_summary=failure_signal[:300],
            confidence=max(0.2, 1.0 - float(gate_data.get("task_specific_risk", 0.5))),
        )

    def _parse_analyst_response(
        self,
        response: str,
        trajectory_id: str,
        analyst_type: str
    ) -> List[Dict]:
        """解析分析师响应"""
        items = []

        try:
            # 移除代码 fences
            clean = re.sub(r'```json\s*', '', response)
            clean = re.sub(r'```\s*', '', clean)

            # 尝试 JSON
            json_match = re.search(r'\{[\s\S]*\}|\[[\s\S]*\]', clean)
            if json_match:
                try:
                    data = self._parse_llm_json_block(json_match.group())
                except json.JSONDecodeError:
                    return items

                if analyst_type == "error":
                    for key in ["failure_cause_items", "failure_memory_items", "error_patterns"]:
                        if key in data:
                            for item in data[key]:
                                if isinstance(item, dict):
                                    items.append({
                                        "location": self._map_location(item.get("location", "Error Prevention")),
                                        "content": item.get("cause") or item.get("memory") or item.get("pattern", ""),
                                        "confidence": float(item.get("confidence", 0.7)),
                                        "rationale": item.get("cause", ""),
                                    })
                else:  # success
                    for key in ["effective_strategies", "success_patterns", "key_steps"]:
                        if key in data:
                            for item in data[key]:
                                if isinstance(item, dict):
                                    items.append({
                                        "location": self._map_location(item.get("location", "Step-by-Step Guide")),
                                        "content": item.get("strategy") or item.get("pattern", ""),
                                        "confidence": float(item.get("confidence", 0.7)),
                                        "rationale": item.get("strategy", ""),
                                    })
        except Exception:
            pass

        return items

    def _parse_llm_json_block(self, text: str) -> Dict[str, Any] | List[Any]:
        import ast

        stripped = text.strip()
        try:
            return json.loads(stripped)
        except json.JSONDecodeError:
            pass

        # LLM outputs often contain invalid backslash escapes such as \d, \(, \_
        # inside otherwise valid JSON strings. Escape only unknown backslashes.
        repaired = re.sub(r'\\(?!["\\/bfnrtu])', r"\\\\", stripped)
        try:
            return json.loads(repaired)
        except json.JSONDecodeError:
            pass

        # Last resort: try Python-style literal parsing.
        try:
            data = ast.literal_eval(stripped)
            if isinstance(data, (dict, list)):
                return data
        except Exception:  # noqa: BLE001
            pass

        data = ast.literal_eval(repaired)
        if isinstance(data, (dict, list)):
            return data
        raise json.JSONDecodeError("Unable to parse LLM JSON block", stripped, 0)

    @staticmethod
    def _normalize_string_list(value: Any) -> List[str]:
        if isinstance(value, list):
            return [str(item).strip() for item in value if str(item).strip()]
        if isinstance(value, str):
            return [value.strip()] if value.strip() else []
        return []

    def _coerce_structured_candidate_payload(
        self,
        trajectory: Trajectory,
        payload: Dict[str, Any],
        *,
        candidate_type: str,
        analyst_type: str,
    ) -> Dict[str, Any]:
        data = dict(payload or {})
        data["stage"] = str(data.get("stage", "repair" if analyst_type == "error" else "planner")).strip()
        trigger_signature = dict(data.get("trigger_signature", {}) or {})
        if trajectory.task_family:
            trigger_signature.setdefault("task_family", trajectory.task_family)
        if trajectory.operation_family:
            trigger_signature.setdefault("operation_family", list(trajectory.operation_family))
        if trajectory.state_signature:
            trigger_signature.setdefault("sheet_signature", dict(trajectory.state_signature))
        data["trigger_signature"] = trigger_signature

        if candidate_type == "procedural_skill":
            data["execution_mode"] = str(data.get("execution_mode", "")).strip().lower() or (
                "template" if trajectory.domain == "spreadsheet" else "guideline"
            )
            if data["execution_mode"] not in {"template", "guideline"}:
                data["execution_mode"] = "template" if trajectory.domain == "spreadsheet" else "guideline"
            data["preconditions"] = self._normalize_string_list(data.get("preconditions", []))
            data["applicability_checks"] = self._normalize_string_list(data.get("applicability_checks", []))
            data["procedure_steps"] = self._normalize_string_list(data.get("procedure_steps", []))
            data["required_lookup_order"] = self._normalize_string_list(data.get("required_lookup_order", []))
            data["required_variables"] = self._normalize_string_list(data.get("required_variables", []))
            data["invariants"] = self._normalize_string_list(data.get("invariants", []))
            data["forbidden_patterns"] = self._normalize_string_list(data.get("forbidden_patterns", []))
            data["postchecks"] = self._normalize_string_list(data.get("postchecks", []))
            if trajectory.domain == "spreadsheet":
                if not data["applicability_checks"] and trajectory.task_family:
                    data["applicability_checks"] = [f"Only apply to task_family={trajectory.task_family}."]
                if not data["required_lookup_order"]:
                    data["required_lookup_order"] = data["procedure_steps"][:3]
                if not data["postchecks"]:
                    data["postchecks"] = data["invariants"][:2]
        elif candidate_type == "repair_operator":
            data["failure_signature"] = normalize_failure_signature(str(data.get("failure_signature", "UNKNOWN_FAILURE")))
            data["trigger_conditions"] = self._normalize_string_list(data.get("trigger_conditions", []))
            data["repair_actions"] = self._normalize_string_list(data.get("repair_actions", []))
            data["patch_rules"] = self._normalize_string_list(data.get("patch_rules", []))
            data["must_preserve"] = self._normalize_string_list(data.get("must_preserve", []))
            data["forbidden_patterns"] = self._normalize_string_list(data.get("forbidden_patterns", []))
            data["verification_steps"] = self._normalize_string_list(data.get("verification_steps", []))
            if trajectory.domain == "spreadsheet":
                if not data["patch_rules"]:
                    data["patch_rules"] = data["repair_actions"][:3]
                if not data["must_preserve"]:
                    data["must_preserve"] = data["verification_steps"][:3]
                if not str(data.get("applicable_scope", "")).strip() and trajectory.task_family:
                    data["applicable_scope"] = trajectory.task_family
        elif candidate_type == "failure_guard":
            data["anti_pattern"] = str(data.get("anti_pattern", "")).strip()
            data["constraint"] = str(data.get("constraint", "")).strip()
        return data

    def _structured_candidate_is_strong_enough(
        self,
        *,
        trajectory: Trajectory,
        candidate_type: str,
        payload: Dict[str, Any],
    ) -> bool:
        if trajectory.domain != "spreadsheet":
            return True
        if candidate_type == "procedural_skill":
            control_fields = [
                payload.get("applicability_checks", []),
                payload.get("required_lookup_order", []),
                payload.get("required_variables", []),
                payload.get("invariants", []),
                payload.get("forbidden_patterns", []),
                payload.get("postchecks", []),
            ]
            control_count = sum(1 for field in control_fields if any(str(item).strip() for item in field))
            return any(str(step).strip() for step in payload.get("procedure_steps", [])) and control_count >= 2
        if candidate_type == "repair_operator":
            return (
                payload.get("failure_signature") in FAILURE_SIGNATURES
                and any(str(step).strip() for step in payload.get("repair_actions", []))
                and any(
                    str(step).strip()
                    for step in (
                        payload.get("patch_rules", [])
                        + payload.get("must_preserve", [])
                        + payload.get("verification_steps", [])
                    )
                )
            )
        return True

    def _consolidate_patches(self, patches: List[MemoryCandidateRecord]) -> str:
        """Stage 3: 跨域 typed candidate 合并与晋升。"""
        if not patches:
            return self._create_draft_skill_markdown()

        # 按领域分组 - 域内合并
        domain_groups = defaultdict(list)
        for p in patches:
            domain_groups[p.domain].append(p)

        print(f"  Domain groups: {list(domain_groups.keys())}")

        # 域内合并 → 创建 Skill Graph 节点并晋升 typed memory
        for domain, domain_patches in domain_groups.items():
            self._intra_domain_merge(domain, domain_patches)

        # 跨域泛化
        self._cross_domain_generalization()

        # 生成技能文档
        return self._generate_skill_markdown()

    def _intra_domain_merge(self, domain: str, patches: List[MemoryCandidateRecord]):
        """域内合并：同领域 typed candidates 合并到 memory store + graph"""
        location_groups = defaultdict(list)
        for p in patches:
            location_groups[f"{p.candidate_type}:{p.stage}"].append(p)

        for location, loc_patches in location_groups.items():
            unique_contents = []
            seen = set()

            for p in sorted(loc_patches, key=lambda x: -x.confidence):
                content_key = json.dumps(p.content, ensure_ascii=False, sort_keys=True)[:120].lower()
                if content_key not in seen and len(unique_contents) < 3:
                    seen.add(content_key)
                    unique_contents.append({
                        "content": p.content,
                        "confidence": p.confidence,
                        "patch_id": p.candidate_id,
                        "patch_type": p.candidate_type,
                        "stage": p.stage,
                        "support_case_ids": p.support_case_ids,
                    })

            if unique_contents:
                primary_patch = max(loc_patches, key=lambda x: x.confidence)
                avg_confidence = sum(u["confidence"] for u in unique_contents) / len(unique_contents)
                node_id = self._stable_skill_id(domain, location, json.dumps(primary_patch.content, ensure_ascii=False, sort_keys=True))
                promoted = self._promote_candidate(node_id, primary_patch, unique_contents, avg_confidence)
                if promoted is None:
                    continue
                node = SkillGraphNode(
                    skill_id=node_id,
                    content=self._render_graph_content(promoted),
                    domains=[domain],
                    confidence=avg_confidence,
                    usage_count=len(loc_patches),
                    success_count=sum(1 for u in unique_contents if u["patch_type"] == "procedural_skill"),
                    patch_ids=[u["patch_id"] for u in unique_contents],
                )
                self.skill_graph_nodes[node_id] = node

    def _stable_skill_id(self, domain: str, location: str, content: str) -> str:
        identity_text = " | ".join([domain.strip().lower(), location.strip().lower(), str(content).strip().lower()])
        digest = hashlib.sha1(identity_text.encode("utf-8")).hexdigest()[:10]
        location_slug = re.sub(r"[^a-z0-9]+", "-", location.strip().lower()).strip("-") or "skill"
        return f"{domain}_{location_slug}_{digest}"

    def _promote_candidate(self, node_id: str, candidate: MemoryCandidateRecord, unique_contents: List[Dict[str, Any]], avg_confidence: float) -> object | None:
        support_case_ids = cluster_support_cases(
            case_id
            for item in unique_contents
            for case_id in item.get("support_case_ids", [])
        )
        if not should_promote(
            support_count=max(len(support_case_ids), 1),
            holdout_gain=0.0 if candidate.candidate_type in {"procedural_skill", "repair_operator"} else 0.03,
            harm_rate=0.0,
            min_support=1 if candidate.candidate_type in {"procedural_skill", "repair_operator"} else 3,
        ):
            return None
        payload = candidate.content
        if candidate.candidate_type == "procedural_skill":
            procedure_steps = list(payload.get("procedure_steps", []))
            if not any(str(step).strip() for step in procedure_steps):
                return None
            promoted = ProceduralSkill(
                memory_id=node_id,
                name=str(payload.get("name", node_id)),
                stage=str(payload.get("stage", candidate.stage or "planner")),
                trigger_signature=payload.get("trigger_signature", {}),
                execution_mode=str(payload.get("execution_mode", "guideline")),
                preconditions=list(payload.get("preconditions", [])),
                applicability_checks=list(payload.get("applicability_checks", [])),
                procedure_steps=procedure_steps,
                required_lookup_order=list(payload.get("required_lookup_order", [])),
                required_variables=list(payload.get("required_variables", [])),
                invariants=list(payload.get("invariants", [])),
                forbidden_patterns=list(payload.get("forbidden_patterns", [])),
                postchecks=list(payload.get("postchecks", [])),
                scope=str(payload.get("trigger_signature", {}).get("task_family", "general")),
                support_case_ids=support_case_ids,
                support_count=max(len(support_case_ids), 1),
                success_rate=1.0,
                confidence=avg_confidence,
            )
            self.skill_library.store.save_object(promoted)
            return promoted
        if candidate.candidate_type == "failure_guard":
            anti_pattern = str(payload.get("anti_pattern", ""))
            constraint = str(payload.get("constraint", ""))
            if not (anti_pattern.strip() or constraint.strip()):
                return None
            promoted = FailureGuard(
                memory_id=node_id,
                name=str(payload.get("name", node_id)),
                stage=str(payload.get("stage", candidate.stage or "repair")),
                trigger_signature=payload.get("trigger_signature", {}),
                anti_pattern=anti_pattern,
                constraint=constraint,
                rationale=candidate.rationale,
                scope=str(payload.get("trigger_signature", {}).get("task_family", "general")),
                support_case_ids=support_case_ids,
                support_count=max(len(support_case_ids), 1),
                confidence=avg_confidence,
            )
            self.skill_library.store.save_object(promoted)
            return promoted
        if candidate.candidate_type == "repair_operator":
            repair_actions = list(payload.get("repair_actions", []))
            verification_steps = list(payload.get("verification_steps", []))
            if not any(str(step).strip() for step in repair_actions) and not any(
                str(step).strip() for step in verification_steps
            ):
                return None
            promoted = RepairOperator(
                memory_id=node_id,
                name=str(payload.get("name", node_id)),
                failure_signature=normalize_failure_signature(str(payload.get("failure_signature", "UNKNOWN_FAILURE"))),
                applicable_scope=str(payload.get("applicable_scope", "general")),
                trigger_conditions=list(payload.get("trigger_conditions", [])),
                repair_actions=repair_actions,
                patch_rules=list(payload.get("patch_rules", [])),
                must_preserve=list(payload.get("must_preserve", [])),
                forbidden_patterns=list(payload.get("forbidden_patterns", [])),
                verification_steps=verification_steps,
                support_case_ids=support_case_ids,
                success_rate=1.0,
                confidence=avg_confidence,
            )
            self.skill_library.store.save_object(promoted)
            return promoted
        return None

    def _render_graph_content(self, obj: object) -> str:
        if isinstance(obj, ProceduralSkill):
            structured = obj.required_lookup_order or obj.postchecks or obj.forbidden_patterns
            tail = structured[:2] if structured else obj.procedure_steps[:4]
            return f"{obj.name}: {' | '.join(tail)}"
        if isinstance(obj, FailureGuard):
            return f"{obj.name}: avoid {obj.anti_pattern}; enforce {obj.constraint}"
        if isinstance(obj, RepairOperator):
            structured = obj.patch_rules or obj.must_preserve or obj.repair_actions
            return f"{obj.name}: {' | '.join(structured[:4])}"
        return str(obj)

    def _normalize_action_rule_text(self, action_rule: str) -> str:
        if not action_rule:
            return ""

        stripped = action_rule.strip()
        if not (stripped.startswith("{") and stripped.endswith("}")):
            return stripped

        try:
            data = json.loads(stripped)
        except json.JSONDecodeError:
            try:
                import ast

                data = ast.literal_eval(stripped)
            except Exception:  # noqa: BLE001
                return stripped

        if not isinstance(data, dict):
            return stripped

        lines = []
        for idx, (key, value) in enumerate(data.items(), start=1):
            label = str(key).replace("_", " ").strip().capitalize()
            text = str(value).strip()
            if not text:
                continue
            lines.append(f"{idx}. {label}: {text}")
        return "\n".join(lines) if lines else stripped

    def _cross_domain_generalization(self):
        """跨域泛化：识别跨领域模式并建立边"""
        # 跨域模式识别 - 基于关键词相似性
        cross_domain_patterns = [
            ("file-operations", "document-editing", ["检查文件", "validate", "verify", "确认"]),
            ("email", "communication", ["理解上下文", "context", "reply", "回复"]),
            ("calendar", "workflow-automation", ["检查冲突", "conflict", "schedule", "预约"]),
            ("data-analysis", "code-assistance", ["验证输入", "validate input", "check format", "格式"]),
            ("debugging", "security", ["错误信息", "error message", "sensitive", "敏感"]),
            ("planning", "workflow-automation", ["任务分解", "decompose", "parallel", "并行"]),
        ]

        # 简单实现：检查是否有节点包含相关关键词
        for domain_a, domain_b, keywords in cross_domain_patterns:
            nodes_a = [n for n in self.skill_graph_nodes.values() if domain_a in n.domains]
            nodes_b = [n for n in self.skill_graph_nodes.values() if domain_b in n.domains]

            for node_a in nodes_a:
                for node_b in nodes_b:
                    # 检查关键词匹配
                    combined_content = (node_a.content + " " + node_b.content).lower()
                    for kw in keywords:
                        if kw.lower() in combined_content:
                            edge = SkillGraphEdge(
                                from_node=node_a.skill_id,
                                to_node=node_b.skill_id,
                                relation="cross_domain_pattern",
                                domains=[domain_a, domain_b]
                            )
                            self.skill_graph_edges.append(edge)
                            break

    def _generate_skill_markdown(self) -> str:
        """生成技能文档"""
        lines = ["# Skill Draft (MoA-Evo-T2S)\n"]

        # 按领域组织
        domains_in_graph = set()
        for node in self.skill_graph_nodes.values():
            for d in node.domains:
                domains_in_graph.add(d)

        lines.append("## Domain-Specific Skills\n")
        for domain in sorted(domains_in_graph):
            domain_nodes = [n for n in self.skill_graph_nodes.values() if domain in n.domains]
            if not domain_nodes:
                continue

            lines.append(f"### {domain}\n")
            for node in domain_nodes:
                lines.append(f"**{node.skill_id}** (confidence: {node.confidence:.2f})")
                lines.append(f"{node.content}\n")

        # 跨域模式
        if self.skill_graph_edges:
            lines.append("\n## Cross-Domain Patterns\n")
            for edge in self.skill_graph_edges[:5]:  # 只显示前5个
                lines.append(f"- {edge.from_node} ↔ {edge.to_node}: {edge.relation} (domains: {', '.join(edge.domains)})")

        return "\n".join(lines)

    # ========== Helper Methods ==========

    def _build_skill_context(self, skill: Optional[str]) -> str:
        if not skill:
            return ""
        return f"\n\n# Available Skill\n\n{skill}"

    def _build_analyst_prompt(
        self,
        analyst: MoAProposer,
        trajectory: Trajectory,
        analyst_type: str
    ) -> str:
        """构建 Analyst prompt - 直接输出结构化 Skill"""
        if analyst_type == "error":
            prompt = """You are an Error Analyst. Analyze the trajectory like an evaluator, not a copywriter.

Task:
"""

        else:
            prompt = """You are a Success Analyst. Analyze the trajectory like an evaluator, not a copywriter.

Task:
"""
        prompt += f"{trajectory.task_input}\n\n"
        prompt += f"Domain: {trajectory.domain}\n"
        prompt += f"Result: {'SUCCESS' if trajectory.success else 'FAILED'}\n\n"

        if trajectory.error:
            prompt += f"Error: {trajectory.error}\n\n"

        prompt += self.ANALYST_FEWSHOT + "\n\n"

        prompt += """Required JSON:
{
  "is_reusable": true,
  "task_specific_risk": 0.0,
  "label_noise_risk": 0.0,
  "missed_step": "...",
  "wrong_assumption": "...",
  "concrete_fix": "...",
  "verification_check": "...",
  "transfer_scope": ["..."],
  "confidence": 0.85,
  "skill_location": "Error Prevention|Tool Usage|Step-by-Step Guide|Best Practices"
}

Rules:
- Output JSON only. No prose. No markdown.
- First decide whether this is reusable at all.
- missed_step should name the concrete step that was missing or decisive.
- wrong_assumption should name the false belief or misleading move.
- concrete_fix must start with an imperative verb and describe a concrete action.
- verification_check must name a concrete check.
- Use generalized transfer_scope categories, not task names.
- Set is_reusable=false if this is mostly task-specific or label-noise.
- Keep fields short and specific.
- Do not output generic advice like be careful, debug thoroughly, or write more tests."""

        return prompt

    def _map_location(self, location: str) -> str:
        """映射 location 到预定义的 section"""
        location_lower = location.lower()

        if any(kw in location_lower for kw in ['error', 'failure', 'wrong', 'mistake', 'avoid', 'prevent', 'issue', 'problem', 'fail']):
            return "Error Prevention"
        if any(kw in location_lower for kw in ['step', 'guide', 'instruction', 'process', 'workflow', 'procedure']):
            return "Step-by-Step Guide"
        if any(kw in location_lower for kw in ['best', 'practice', 'recommend', 'suggest', 'good']):
            return "Best Practices"
        if any(kw in location_lower for kw in ['tool', 'function', 'method', 'api', 'command', 'pandas', 'library']):
            return "Tool Usage"

        return "Error Prevention"  # 默认

    def _check_success(self, trajectory: List[Dict], task: Dict) -> bool:
        del trajectory
        explicit = task.get("success")
        if isinstance(explicit, bool):
            return explicit
        verifier_passed = task.get("verifier_passed")
        if isinstance(verifier_passed, bool):
            return verifier_passed
        return False

    def _extract_error(self, trajectory: List[Dict]) -> str:
        if not trajectory:
            return "Unknown error"
        content = trajectory[0].get("content", "")
        error_match = re.search(r'Error:\s*(.+?)(?:\n|$)', content, re.IGNORECASE)
        if error_match:
            return error_match.group(1).strip()
        return "Task execution failed"

    def _extract_final_answer(self, trajectory: List[Dict]) -> Optional[str]:
        if not trajectory:
            return None
        return trajectory[0].get("content", "") if trajectory else None

    def _infer_step_types(self, content: str) -> List[str]:
        """推断步骤类型"""
        content_lower = content.lower()
        step_types = []

        if any(kw in content_lower for kw in ["search", "find", "lookup", "retrieve"]):
            step_types.append("SEARCH")
        if any(kw in content_lower for kw in ["calculate", "compute", "derive", "infer"]):
            step_types.append("DERIVE")
        if any(kw in content_lower for kw in ["check", "verify", "validate", "confirm"]):
            step_types.append("CHECK")
        if any(kw in content_lower for kw in ["plan", "decompose", "break down"]):
            step_types.append("PLAN")
        if any(kw in content_lower for kw in ["write", "output", "result", "final"]):
            step_types.append("WRITE")

        return step_types if step_types else ["GENERAL"]

    def _create_draft_skill_markdown(self) -> str:
        return """# Skill Draft (MoA-Evo-T2S)

## Overview
[To be filled based on trajectory analysis]

## Domain-Specific Skills
[Skills organized by domain]

## Cross-Domain Patterns
[Patterns that apply across multiple domains]
"""


def save_result(result: Dict, output_dir: str):
    """保存运行结果"""
    os.makedirs(output_dir, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    # 保存轨迹
    trajectories_data = [
        {
            "task_id": t.task_id,
            "domain": t.domain,
            "success": t.success,
            "error": t.error,
            "step_types": t.step_types,
        }
        for t in result["trajectories"]
    ]
    with open(f"{output_dir}/trajectories_{timestamp}.json", "w") as f:
        json.dump(trajectories_data, f, indent=2, ensure_ascii=False)

    # 保存 typed candidates
    patches_data = [
        {
            "candidate_id": p.candidate_id,
            "candidate_type": p.candidate_type,
            "domain": p.domain,
            "stage": p.stage,
            "content": p.content,
            "confidence": p.confidence,
        }
        for p in result["patches"]
    ]
    with open(f"{output_dir}/patches_{timestamp}.json", "w") as f:
        json.dump(patches_data, f, indent=2, ensure_ascii=False)

    # 保存 Skill Graph
    graph_data = {
        "nodes": [
            {
                "skill_id": n.skill_id,
                "content": n.content[:200],
                "domains": n.domains,
                "confidence": n.confidence,
                "usage_count": n.usage_count,
            }
            for n in result["skill_graph_nodes"].values()
        ],
        "edges": [
            {
                "from": e.from_node,
                "to": e.to_node,
                "relation": e.relation,
                "domains": e.domains,
            }
            for e in result["skill_graph_edges"]
        ]
    }
    with open(f"{output_dir}/skill_graph_{timestamp}.json", "w") as f:
        json.dump(graph_data, f, indent=2, ensure_ascii=False)

    # 保存技能文档
    with open(f"{output_dir}/skill_{timestamp}.md", "w") as f:
        f.write(result["skill_markdown"])

    print(f"\nResults saved to {output_dir}/")
    return timestamp


if __name__ == "__main__":
    import sys
    sys.path.insert(0, os.path.join(os.path.dirname(__file__)))

    from multidomain_benchmark import MultiDomainBenchmark

    # 生成 benchmark
    benchmark = MultiDomainBenchmark(tasks_per_domain=3, seed=42)
    tasks = benchmark.generate()

    # 使用 GLM
    api_key = os.environ.get("BIGMODEL_CODING_PAAS_API_KEY") or os.environ.get("ZHIPUAI_API_KEY")
    client = LLMClient(api_key)

    # 运行框架
    framework = MoAEvoT2S(client, config={
        "max_patches_per_trajectory": 2,
        "merge_rounds": 2,
    })

    # 只取前 9 个任务快速测试
    result = framework.run(tasks[:9])

    # 保存结果
    timestamp = save_result(result, "assets/output")
