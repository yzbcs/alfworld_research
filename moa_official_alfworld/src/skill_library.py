"""
MoA-Evo-T2S Skill Library

结构化 Skill 卡片系统:
- Skill: 带完整结构的技能卡片
- SkillLibrary: 技能库，支持检索、晋升、筛选
- SkillExtractor: AI 驱动的技能提取器
"""

import json
import re
from dataclasses import dataclass, field, asdict
from typing import List, Dict, Optional, Set
from collections import defaultdict

from memory.compiler import ContextCompiler
from memory.decay import apply_decay
from memory.migration import migrate_diagnosis, migrate_skill
from memory.retrieval import MemoryRetriever
from memory.schema import build_query_context as build_memory_query_context
from memory.store import MemoryStore


@dataclass
class Skill:
    skill_id: str
    name: str = ""
    trigger: str = ""
    failure_pattern: str = ""
    action_rule: str = ""
    verification: str = ""
    memory_type: str = "plan_seed"
    localization_hint: List[str] = field(default_factory=list)
    edit_intent: str = ""
    verifier_symptom: str = ""
    repair_action: str = ""
    repair_template: List[str] = field(default_factory=list)
    self_check: List[str] = field(default_factory=list)
    negative_signal: List[str] = field(default_factory=list)
    abstraction_level: str = "task-level"
    transfer_scope: List[str] = field(default_factory=list)
    domain: str = ""
    confidence: float = 0.0
    usage_count: int = 0
    success_count: int = 0
    memory_score: float = 0.0
    failure_streak: int = 0
    frozen: bool = False
    frozen_reason: str = ""
    last_outcome: str = ""
    source_patches: List[str] = field(default_factory=list)

    def to_prompt_fragment(self, max_length: int = 300, stage: str = "plan") -> str:
        lines = []
        if self.trigger:
            lines.append(f"**Trigger:** {self.trigger}")
        if stage == "plan":
            if self.localization_hint:
                lines.append(f"**Localization:** {', '.join(self.localization_hint[:4])}")
            if self.edit_intent or self.action_rule:
                lines.append(f"**Edit Intent:** {self.edit_intent or self.action_rule}")
        else:
            if self.verifier_symptom or self.failure_pattern:
                lines.append(f"**Failure Signal:** {self.verifier_symptom or self.failure_pattern}")
            if self.repair_action or self.action_rule:
                lines.append(f"**Repair:** {self.repair_action or self.action_rule}")
            if self.repair_template:
                lines.append(f"**Template:** {' -> '.join(self.repair_template[:4])}")
        checks = self.self_check or ([self.verification] if self.verification else [])
        if checks:
            lines.append(f"**Self-Check:** {'; '.join(checks[:3])}")
        if self.negative_signal:
            lines.append(f"**Do Not Use When:** {'; '.join(self.negative_signal[:2])}")
        return "\n".join(lines[:5])[:max_length].strip()

    def to_markdown(self) -> str:
        lines = [
            f"### {self.name or 'Unnamed Skill'}",
            f"**Domain:** {self.domain}",
            f"**Level:** {self.abstraction_level}",
            f"**Confidence:** {self.confidence:.2f} | **Usage:** {self.usage_count}/{self.success_count}",
            f"**Memory Score:** {self.memory_score:.2f} | **Frozen:** {self.frozen}",
            "",
        ]
        if self.trigger:
            lines.append(f"**Trigger:** {self.trigger}")
        if self.failure_pattern:
            lines.append(f"**Failure Pattern:** {self.failure_pattern}")
        if self.action_rule:
            lines.append(f"**Action Rule:** {self.action_rule}")
        if self.repair_template:
            lines.append(f"**Repair Template:** {' -> '.join(self.repair_template)}")
        if self.verification:
            lines.append(f"**Verification:** {self.verification}")
        if self.memory_type:
            lines.append(f"**Memory Type:** {self.memory_type}")
        return "\n".join(lines)

    @classmethod
    def from_patch(
        cls,
        patch_id: str,
        patch_type: str,
        content: str,
        domain: str,
        location: str,
        confidence: float,
        task_input: str = "",
        error: str = "",
        extractor: Optional['SkillExtractor'] = None,
    ) -> 'Skill':
        if extractor is not None:
            return extractor.extract(patch_id, patch_type, content, domain, location, confidence, task_input, error)
        return cls._from_patch_rule_based(patch_id, patch_type, content, domain, location, confidence, task_input, error)

    @classmethod
    def _from_patch_rule_based(cls, patch_id: str, patch_type: str, content: str,
                               domain: str, location: str, confidence: float,
                               task_input: str = "", error: str = "") -> 'Skill':
        """基于规则的 fallback 提取（不推荐，只用于异常情况）"""
        parsed = cls._parse_structured_content(content)
        trigger = parsed.get("trigger") or cls._build_generic_trigger(task_input, domain, location)
        failure_pattern = parsed.get("failure_pattern") or (error[:100] if error else "未知错误")
        action_rule = parsed.get("action_rule") or content[:150].strip()
        verification = parsed.get("verification") or "验证结果是否正确"
        abstraction_level = parsed.get("abstraction_level") or "task-level"
        transfer_scope = parsed.get("transfer_scope") or [domain]
        memory_type = parsed.get("memory_type") or ("repair_case" if patch_type == "error" else "plan_seed")
        self_check = parsed.get("self_check") or ([verification] if verification else [])
        repair_action = parsed.get("repair_action") or action_rule
        edit_intent = parsed.get("edit_intent") or action_rule
        verifier_symptom = parsed.get("verifier_symptom") or failure_pattern

        # fallback 时默认标记为 task-level，会被过滤进临时缓存
        return cls(
            skill_id=patch_id,
            name=cls._generate_name(location, content),
            trigger=trigger,
            failure_pattern=failure_pattern,
            action_rule=action_rule,
            verification=verification,
            abstraction_level=abstraction_level,
            transfer_scope=transfer_scope,
            memory_type=memory_type,
            edit_intent=edit_intent,
            verifier_symptom=verifier_symptom,
            repair_action=repair_action,
            repair_template=parsed.get("repair_template", []),
            self_check=self_check if isinstance(self_check, list) else [str(self_check)],
            domain=domain,
            confidence=confidence,
            source_patches=[patch_id],
        )

    @staticmethod
    def _generate_name(location: str, content: str) -> str:
        """生成技能名称"""
        location_map = {
            "Error Prevention": "防错指南",
            "Tool Usage": "工具使用",
            "Step-by-Step Guide": "操作步骤",
            "Best Practices": "最佳实践",
            "Common Pitfalls": "常见陷阱",
        }
        prefix = location_map.get(location, location)
        key_phrase = content[:30].strip()
        return f"{prefix}: {key_phrase}"

    @staticmethod
    def _extract_examples_rule_based(content: str, patch_type: str, error: str) -> Dict[str, str]:
        """提取示例（规则方法）"""
        examples = {}
        if patch_type == "error" and error:
            examples["wrong"] = f"未处理错误: {error[:80]}"
            examples["correct"] = "在执行前检查错误状态，确保异常被正确捕获处理"
        return examples

    @staticmethod
    def _build_generic_trigger(task_input: str, domain: str, location: str) -> str:
        if task_input:
            return f"When handling a {domain} task similar to: {task_input[:80].strip()}"
        return f"When handling a {domain} task that needs {location.lower()}"

    @staticmethod
    def _parse_structured_content(content: str) -> Dict:
        if not content:
            return {}

        try:
            data = json.loads(content)
            if isinstance(data, dict):
                return Skill._normalize_structured_payload(data)
        except json.JSONDecodeError:
            pass

        parsed: Dict[str, object] = {}
        for raw_line in content.splitlines():
            line = raw_line.strip()
            if not line or ":" not in line:
                continue
            key, value = line.split(":", 1)
            key = key.strip().lower()
            value = value.strip()
            if key == "trigger":
                parsed["trigger"] = value
            elif key in {"failure", "failure_pattern"}:
                parsed["failure_pattern"] = value
            elif key in {"action", "action_rule"}:
                parsed["action_rule"] = value
            elif key in {"verify", "verification"}:
                parsed["verification"] = value
            elif key in {"level", "abstraction_level"}:
                parsed["abstraction_level"] = value
            elif key in {"scope", "transfer_scope"}:
                parsed["transfer_scope"] = [item.strip() for item in value.split(",") if item.strip()]
        return Skill._normalize_structured_payload(parsed)

    @staticmethod
    def _normalize_structured_payload(data: Dict) -> Dict:
        abstraction_level = str(data.get("abstraction_level", "task-level")).strip().lower()
        if "policy" in abstraction_level:
            normalized_level = "policy-level"
        elif "pattern" in abstraction_level:
            normalized_level = "pattern-level"
        else:
            normalized_level = "task-level"

        transfer_scope = data.get("transfer_scope", [])
        if isinstance(transfer_scope, str):
            transfer_scope = [item.strip() for item in transfer_scope.split(",") if item.strip()]

        localization_hint = data.get("localization_hint", [])
        if isinstance(localization_hint, str):
            localization_hint = [item.strip() for item in localization_hint.split(",") if item.strip()]

        self_check = data.get("self_check", [])
        if isinstance(self_check, str):
            self_check = [item.strip() for item in self_check.split(";") if item.strip()]

        repair_template = data.get("repair_template", [])
        if isinstance(repair_template, str):
            repair_template = [item.strip() for item in repair_template.split(";") if item.strip()]

        negative_signal = data.get("negative_signal", [])
        if isinstance(negative_signal, str):
            negative_signal = [item.strip() for item in negative_signal.split(";") if item.strip()]

        memory_type = str(data.get("memory_type", "")).strip().lower() or ""
        if memory_type not in {"plan_seed", "repair_case", "verifier_fix"}:
            memory_type = ""

        return {
            "trigger": data.get("trigger", ""),
            "failure_pattern": data.get("failure_pattern", ""),
            "action_rule": data.get("action_rule", ""),
            "verification": data.get("verification", ""),
            "abstraction_level": normalized_level,
            "transfer_scope": transfer_scope,
            "memory_type": memory_type,
            "localization_hint": localization_hint,
            "edit_intent": data.get("edit_intent", ""),
            "verifier_symptom": data.get("verifier_symptom", ""),
            "repair_action": data.get("repair_action", ""),
            "repair_template": repair_template,
            "self_check": self_check,
            "negative_signal": negative_signal,
        }


@dataclass
class DiagnosisRecord:
    task_id: str
    domain: str
    analyst_type: str
    task_input: str = ""
    gate_decision: str = ""
    gate_reason: str = ""
    reusability: float = 0.0
    label_noise: bool = False
    analyses: List[str] = field(default_factory=list)
    failure_signal: str = ""
    wrong_assumption: str = ""
    missing_fix: str = ""
    notes: str = ""
    generalized_pattern: str = ""
    generalized_constraints: List[str] = field(default_factory=list)


@dataclass
class PlanTemplate:
    memory_id: str
    name: str
    task_family: str
    trigger_signature: Dict[str, object]
    plan_outline: List[str]
    required_checks: List[str]
    anti_goals: List[str]
    support_count: int = 0
    success_rate: float = 0.0
    confidence: float = 0.0
    source_case_ids: List[str] = field(default_factory=list)
    tags: List[str] = field(default_factory=list)


@dataclass
class EpisodeCase:
    memory_id: str
    task_id: str
    split: str
    task_family: str
    operation_family: List[str]
    sheet_signature: Dict[str, object]
    state_signature: Dict[str, object]
    plan_text: str
    execution_trace: List[Dict[str, object]]
    failure_stage: str = ""
    failure_signature: str = ""
    postmortem: str = ""
    repair_trace: List[Dict[str, object]] = field(default_factory=list)
    outcome: str = ""
    verifier_summary: str = ""
    created_at: str = ""


@dataclass
class FailureGuard:
    memory_id: str
    name: str
    stage: str
    trigger_signature: Dict[str, object]
    anti_pattern: str
    constraint: str
    rationale: str
    scope: str
    support_case_ids: List[str]
    support_count: int
    conflict_keys: List[str] = field(default_factory=list)
    harmful_count: int = 0
    harm_rate: float = 0.0
    confidence: float = 0.0
    active: bool = True


@dataclass
class ProceduralSkill:
    memory_id: str
    name: str
    stage: str
    trigger_signature: Dict[str, object]
    preconditions: List[str]
    procedure_steps: List[str]
    invariants: List[str]
    postchecks: List[str]
    scope: str
    support_case_ids: List[str]
    support_count: int
    success_rate: float
    confidence: float
    active: bool = True


@dataclass
class RepairOperator:
    memory_id: str
    name: str
    failure_signature: str
    applicable_scope: str
    trigger_conditions: List[str]
    repair_actions: List[str]
    verification_steps: List[str]
    rollback_advice: str = ""
    support_case_ids: List[str] = field(default_factory=list)
    success_rate: float = 0.0
    confidence: float = 0.0
    verifier_specific: bool = False
    active: bool = True


class SkillExtractor:
    """
    AI 驱动的 Skill 提取器

    使用 LLM 从 patch 内容中智能提取结构化 Skill
    """

    EXTRACT_SYSTEM = """You are a Skill Analyst.

Convert a task-result analysis into a reusable skill card.
You must extract an operational rule, not a task paraphrase.

Output ONLY valid JSON with this schema:
{
  "name": "Concise skill name",
  "memory_type": "plan_seed or repair_case or verifier_fix",
  "trigger": "When does this skill apply?",
  "failure_pattern": "What commonly goes wrong?",
  "action_rule": "What should the agent do? (Concrete operational rule)",
  "verification": "How to verify the result? (Concrete check)",
  "localization_hint": ["likely files, symbols, or target areas"],
  "edit_intent": "What code or artifact behavior should be changed?",
  "verifier_symptom": "What verifier/test symptom should trigger this memory?",
  "repair_action": "What targeted repair should be attempted after failure?",
  "repair_template": ["ordered repair steps or structural skeleton"],
  "self_check": ["concrete checks before finalizing"],
  "negative_signal": ["when this memory should NOT be used"],
  "abstraction_level": "pattern-level or policy-level or task-level",
  "transfer_scope": ["generalized task types"],
  "confidence": 0.0
}

Rules:
- Prefer pattern-level or policy-level only when the content is genuinely reusable.
- Use memory_type=plan_seed for planning/localization guidance.
- Use memory_type=repair_case or verifier_fix for failure-driven repair guidance.
- If it is still task-specific, mark it as task-level.
- Do NOT output task names, file paths, or benchmark-specific recipes as if they were reusable skills.
- action_rule must be concrete and actionable, not vague advice.
- repair_template should encode an ordered structural repair skeleton when one exists.
- verification must describe a specific check, not generic correctness language.
- transfer_scope must contain generalized categories, not exact tasks."""

    EXTRACT_USER_TEMPLATE = """## Task Context
Domain: {domain}
Task Type: {patch_type}
Task Input: {task_input}

## Patch Content (from Analyst)
{content}

## Error (if any)
{error}

## Location: {location}
Confidence: {confidence}

Extract the skill information above.
Return an operational, generalizable skill if possible; otherwise mark it task-level."""

    def __init__(self, llm_client):
        self.client = llm_client

    def extract(self, patch_id: str, patch_type: str, content: str,
                domain: str, location: str, confidence: float,
                task_input: str = "", error: str = "") -> Skill:
        """使用 AI 提取结构化 Skill"""
        user_prompt = self.EXTRACT_USER_TEMPLATE.format(
            domain=domain,
            patch_type=patch_type,
            task_input=task_input[:300] if task_input else "",
            content=content[:500],
            error=error[:200] if error else "None",
            location=location,
            confidence=confidence,
        )

        response, _ = self.client.call(self.EXTRACT_SYSTEM, user_prompt, max_tokens=512, temperature=0.3)

        # 解析 JSON 响应
        try:
            # 尝试提取 JSON
            json_match = re.search(r'\{[\s\S]*\}', response)
            if json_match:
                data = json.loads(json_match.group())
                return Skill(
                    skill_id=patch_id,
                    name=data.get("name", f"{location}: {content[:30]}"),
                    trigger=data.get("trigger", ""),
                    failure_pattern=data.get("failure_pattern", error[:100] if error else ""),
                    action_rule=data.get("action_rule", content[:150]),
                    verification=data.get("verification", "验证结果是否正确"),
                    abstraction_level=Skill._normalize_structured_payload(data)["abstraction_level"],
                    transfer_scope=Skill._normalize_structured_payload(data)["transfer_scope"],
                    memory_type=Skill._normalize_structured_payload(data)["memory_type"] or ("repair_case" if patch_type == "error" else "plan_seed"),
                    localization_hint=Skill._normalize_structured_payload(data)["localization_hint"],
                    edit_intent=Skill._normalize_structured_payload(data)["edit_intent"] or data.get("action_rule", ""),
                    verifier_symptom=Skill._normalize_structured_payload(data)["verifier_symptom"] or data.get("failure_pattern", ""),
                    repair_action=Skill._normalize_structured_payload(data)["repair_action"] or data.get("action_rule", ""),
                    repair_template=Skill._normalize_structured_payload(data)["repair_template"],
                    self_check=Skill._normalize_structured_payload(data)["self_check"] or [data.get("verification", "验证结果是否正确")],
                    negative_signal=Skill._normalize_structured_payload(data)["negative_signal"],
                    domain=domain,
                    confidence=float(data.get("confidence", confidence)),
                    source_patches=[patch_id],
                )
        except (json.JSONDecodeError, KeyError) as e:
            pass

        # Fallback: 用规则方法
        return Skill._from_patch_rule_based(
            patch_id, patch_type, content, domain, location, confidence, task_input, error
        )


class SkillLibrary:
    """
    Skill 库管理器

    支持:
    - 添加 skill
    - 检索相关 skill（按领域、类型、质量）
    - 晋升/剪枝
    - 差异化解码（不同 Proposer 获得不同 skill 子集）
    """

    # Proposer 角色 → 优先的 skill 类型
    PROPOSER_SKILL_PREFERENCES = {
        "Proposer_A": {
            "primary": ["Error Prevention", "Best Practices"],
            "min_confidence": 0.7,
        },
        "Proposer_B": {
            "primary": ["Step-by-Step Guide", "Tool Usage", "Best Practices"],
            "min_confidence": 0.65,
        },
        "Proposer_C": {
            "primary": ["Error Prevention", "Step-by-Step Guide", "Tool Usage", "Best Practices"],
            "min_confidence": 0.8,
        },
    }

    GENERIC_SCOPE_TERMS = {
        "task",
        "tasks",
        "python",
        "coding",
        "code",
        "debugging",
        "string processing",
        "function implementation",
        "data validation",
        "general",
        "all coding tasks",
    }

    STEP_TYPE_HINTS = {
        "SEARCH": {"search", "lookup", "retrieve", "inspect", "read"},
        "DERIVE": {"derive", "compute", "calculate", "infer", "trace"},
        "CHECK": {"check", "verify", "validate", "confirm", "test", "assert"},
        "PLAN": {"plan", "decompose", "break down", "outline"},
        "WRITE": {"write", "create", "edit", "update", "implement", "fix", "run tests"},
    }

    def __init__(self, min_confidence: float = 0.6):
        self.skills: Dict[str, Skill] = {}  # 兼容视图: general + contrast
        self.general_skills: Dict[str, Skill] = {}
        self.contrast_skills: Dict[str, Skill] = {}
        self._temp_cache: Dict[str, Skill] = {}  # 临时缓存: task level
        self.diagnosis_store: Dict[str, DiagnosisRecord] = {}
        self.memory_store = MemoryStore()
        self.memory_retriever = MemoryRetriever(self.memory_store)
        self.context_compiler = ContextCompiler(self.memory_retriever)
        self.domain_index: Dict[str, Set[str]] = defaultdict(set)
        self.location_index: Dict[str, Set[str]] = defaultdict(set)
        self.min_confidence = min_confidence

    def add_skill(self, skill: Skill, library: str = "general") -> bool:
        """
        添加 skill 到库

        Phase 1: 只允许 pattern-level / policy-level 进入主库
        task-level 只进临时缓存

        Returns:
            True if added to main library, False if added to temporary cache
        """
        if skill.abstraction_level in ["pattern-level", "policy-level"]:
            if skill.memory_score == 0.0:
                skill.memory_score = round(skill.confidence, 3)
            target_library = self._select_library(library)
            target_library[skill.skill_id] = skill
            self._refresh_merged_view()
            self.domain_index[skill.domain].add(skill.skill_id)
            task_family = skill.transfer_scope[0] if skill.transfer_scope else "general"
            operation_family = self._infer_skill_step_types(skill)
            for migrated in migrate_skill(skill, task_family=task_family, operation_family=operation_family):
                self.memory_store.save_object(migrated)
            return True
        else:
            # task-level 只进临时缓存
            self._temp_cache[skill.skill_id] = skill
            return False

    def retrieve(
        self,
        task_domain: str,
        proposer_role: str,
        top_k: int = 3,
        task_keywords: Optional[List[str]] = None,
        task_step_types: Optional[List[str]] = None,
        libraries: Optional[List[str]] = None,
        memory_types: Optional[List[str]] = None,
    ) -> List[Skill]:
        """
        检索相关 skills
        """
        pref = self.PROPOSER_SKILL_PREFERENCES.get(proposer_role, {})
        primary_types = pref.get("primary", [])
        min_conf = pref.get("min_confidence", self.min_confidence)

        candidates = []
        task_keywords = [kw.lower().strip() for kw in (task_keywords or []) if kw and len(kw.strip()) >= 4]
        task_step_types = task_step_types or []

        memory_type_set = set(memory_types or [])

        for skill_id, skill in self._iter_skills(libraries):
            if skill.frozen:
                continue
            if skill.confidence < min_conf:
                continue

            if skill.domain != task_domain:
                continue

            if memory_type_set and skill.memory_type not in memory_type_set:
                continue

            score = 0.0
            score += 0.35

            searchable_text = " ".join([
                skill.trigger,
                skill.action_rule,
                skill.failure_pattern,
                " ".join(skill.transfer_scope),
            ]).lower()
            matched_keywords = sorted({kw for kw in task_keywords if kw in searchable_text})
            if task_keywords and len(matched_keywords) < 2:
                continue
            if matched_keywords:
                score += min(len(matched_keywords) * 0.18, 0.54)

            if task_step_types:
                compatible_steps = self._infer_skill_step_types(skill)
                if compatible_steps and not (set(compatible_steps) & set(task_step_types)):
                    continue
                if compatible_steps and (set(compatible_steps) & set(task_step_types)):
                    score += 0.12

            if skill.transfer_scope:
                specificity_bonus = 0.0
                for scope in skill.transfer_scope:
                    scope_lower = scope.lower().strip()
                    if scope_lower and scope_lower not in self.GENERIC_SCOPE_TERMS:
                        specificity_bonus = 0.08
                        if any(kw in scope_lower for kw in matched_keywords):
                            specificity_bonus = 0.16
                            break
                score += specificity_bonus

            score += skill.confidence * 0.15
            score += max(min(skill.memory_score, 1.5), -1.5) * 0.08

            if skill.usage_count > 0:
                success_rate = skill.success_count / skill.usage_count
                score += success_rate * 0.1

            min_threshold = 0.75 if matched_keywords else 0.9
            if score >= min_threshold:
                candidates.append((score, skill))

        candidates.sort(key=lambda x: -x[0])
        return [skill for _, skill in candidates[:top_k]]

    def retrieve_plan_memories(
        self,
        task_domain: str,
        proposer_role: str,
        top_k: int = 2,
        task_keywords: Optional[List[str]] = None,
        task_step_types: Optional[List[str]] = None,
    ) -> List[Skill]:
        return self.retrieve(
            task_domain=task_domain,
            proposer_role=proposer_role,
            top_k=top_k,
            task_keywords=task_keywords,
            task_step_types=task_step_types,
            memory_types=["plan_seed"],
        )

    def retrieve_repair_memories(
        self,
        task_domain: str,
        proposer_role: str,
        top_k: int = 2,
        task_keywords: Optional[List[str]] = None,
        task_step_types: Optional[List[str]] = None,
    ) -> List[Skill]:
        return self.retrieve(
            task_domain=task_domain,
            proposer_role=proposer_role,
            top_k=top_k,
            task_keywords=task_keywords,
            task_step_types=task_step_types,
            memory_types=["repair_case", "verifier_fix"],
        )

    def retrieve_for_all_proposers(
        self,
        task_domain: str,
        task_keywords: Optional[List[str]] = None,
        top_k_per: int = 2,
        task_step_types: Optional[List[str]] = None,
        libraries: Optional[List[str]] = None,
        memory_types: Optional[List[str]] = None,
    ) -> Dict[str, List[Skill]]:
        """为所有 Proposer 检索差异化的 skills"""
        results = {}
        for role in ["Proposer_A", "Proposer_B", "Proposer_C"]:
            skills = self.retrieve(
                task_domain,
                role,
                top_k=top_k_per,
                task_keywords=task_keywords,
                task_step_types=task_step_types,
                libraries=libraries,
                memory_types=memory_types,
            )

            # 确保多样性
            existing_ids = set(s.skill_id for s in results.get("Proposer_A", []) + results.get("Proposer_B", []))
            unique_skills = [s for s in skills if s.skill_id not in existing_ids]
            if len(unique_skills) < top_k_per:
                extras = self.retrieve(
                    task_domain,
                    role,
                    top_k=top_k_per * 2,
                    task_keywords=task_keywords,
                    task_step_types=task_step_types,
                    libraries=libraries,
                    memory_types=memory_types,
                )
                for s in extras:
                    if s.skill_id not in existing_ids and s not in unique_skills:
                        unique_skills.append(s)
                        if len(unique_skills) >= top_k_per:
                            break
            if not unique_skills:
                unique_skills = skills[:top_k_per]
            results[role] = unique_skills[:top_k_per]

        return results

    def promote(self, skill_id: str, success: bool = True) -> None:
        """晋升 skill - 记录使用情况"""
        skill = self.skills.get(skill_id)
        if skill:
            skill.usage_count += 1
            if success:
                skill.success_count += 1
                skill.confidence = min(1.0, skill.confidence + 0.02)
                skill.memory_score = min(2.0, skill.memory_score + 0.25)
                skill.failure_streak = 0
                skill.frozen = False
                skill.frozen_reason = ""
                skill.last_outcome = "success"
            else:
                skill.confidence = max(0.05, skill.confidence - 0.03)
                skill.memory_score = max(-2.0, skill.memory_score - 0.35)
                skill.failure_streak += 1
                skill.last_outcome = "failure"
                if skill.failure_streak >= 2 and skill.usage_count >= 2:
                    skill.frozen = True
                    skill.frozen_reason = "repeated_negative_outcomes"

    def decay_all(self, factor: float = 0.97) -> None:
        """轮次结束后对所有 memory score 轻微衰减，避免历史噪声长期占权重。"""
        for _, skill in self._iter_skills(["general", "contrast"]):
            skill.memory_score *= factor
            if skill.frozen and skill.memory_score > 0.35 and skill.failure_streak == 0:
                skill.frozen = False
                skill.frozen_reason = ""
        apply_decay(self.memory_store)

    def prune(self, skill_id: str) -> bool:
        """剪枝低质量 skill"""
        skill = self.skills.get(skill_id)
        if skill:
            if (
                skill.confidence < 0.4
                or skill.memory_score < -1.2
                or (skill.usage_count > 5 and skill.success_count / skill.usage_count < 0.3)
            ):
                self.domain_index[skill.domain].discard(skill_id)
                self.general_skills.pop(skill_id, None)
                self.contrast_skills.pop(skill_id, None)
                self.skills.pop(skill_id, None)
                return True
        return False

    def get_stats(self) -> Dict:
        """获取库统计信息"""
        return {
            "total_skills": len(self.skills),
            "general_skills": len(self.general_skills),
            "contrast_skills": len(self.contrast_skills),
            "temp_cache_size": len(self._temp_cache),
            "diagnosis_records": len(self.diagnosis_store),
            "plan_templates": len(self.memory_store.plan_templates),
            "episode_cases": len(self.memory_store.episode_cases),
            "failure_guards": len(self.memory_store.failure_guards),
            "procedural_skills": len(self.memory_store.procedural_skills),
            "repair_operators": len(self.memory_store.repair_operators),
            "failure_guard_candidates": len(self.memory_store.failure_guard_candidates),
            "procedural_skill_candidates": len(self.memory_store.procedural_skill_candidates),
            "repair_operator_candidates": len(self.memory_store.repair_operator_candidates),
            "domains": list(self.domain_index.keys()),
            "avg_confidence": sum(s.confidence for s in self.skills.values()) / len(self.skills) if self.skills else 0,
            "avg_memory_score": sum(s.memory_score for s in self.skills.values()) / len(self.skills) if self.skills else 0,
            "total_usage": sum(s.usage_count for s in self.skills.values()),
            "frozen_skills": sum(1 for s in self.skills.values() if s.frozen),
        }

    def clear(self) -> None:
        """清空库"""
        self.skills.clear()
        self.general_skills.clear()
        self.contrast_skills.clear()
        self._temp_cache.clear()
        self.diagnosis_store.clear()
        self.memory_store = MemoryStore()
        self.memory_retriever = MemoryRetriever(self.memory_store)
        self.context_compiler = ContextCompiler(self.memory_retriever)
        self.domain_index.clear()
        self.location_index.clear()

    def add_diagnosis(self, record: DiagnosisRecord) -> None:
        self.diagnosis_store[record.task_id] = record
        query_ctx = self.build_query_context(
            task_id=record.task_id,
            task_domain=record.domain,
            task_keywords=[],
            task_step_types=[],
            task_family="general",
            operation_family=[],
            sheet_signature={},
            state_signature={},
            stage="repair",
        )
        for migrated in migrate_diagnosis(record, query_ctx):
            self.memory_store.save_object(migrated)

    def get_diagnosis(self, task_id: str) -> Optional[DiagnosisRecord]:
        return self.diagnosis_store.get(task_id)

    def retrieve_diagnoses(
        self,
        task_domain: str,
        task_keywords: Optional[List[str]] = None,
        top_k: int = 2,
        exact_task_id: Optional[str] = None,
        exclude_task_id: Optional[str] = None,
        generalized_only: bool = False,
    ) -> List[DiagnosisRecord]:
        keywords = [kw.lower().strip() for kw in (task_keywords or []) if kw and len(kw.strip()) >= 4]
        scored: List[tuple[float, DiagnosisRecord]] = []
        for record in self.diagnosis_store.values():
            if record.domain != task_domain:
                continue
            if exact_task_id and record.task_id != exact_task_id:
                continue
            if exclude_task_id and record.task_id == exclude_task_id:
                continue
            text = " ".join(
                [
                    record.task_input if not generalized_only else "",
                    record.failure_signal if not generalized_only else "",
                    record.wrong_assumption if not generalized_only else "",
                    record.missing_fix if not generalized_only else "",
                    record.notes if not generalized_only else "",
                    record.generalized_pattern,
                    " ".join(record.generalized_constraints or []),
                ]
            ).lower()
            matched = sorted({kw for kw in keywords if kw in text})
            if keywords and len(matched) < 1 and not exact_task_id:
                continue
            score = 0.35 + min(len(matched) * 0.2, 0.6)
            score -= record.reusability * 0.1
            if record.label_noise:
                score -= 0.15
            if exact_task_id and record.task_id == exact_task_id:
                score += 1.0
            if generalized_only:
                if not (record.generalized_pattern or record.generalized_constraints):
                    continue
                score += 0.15
            scored.append((score, record))
        scored.sort(key=lambda x: -x[0])
        return [record for _, record in scored[:top_k]]

    def diagnosis_items(self) -> List[Dict]:
        return [asdict(item) for item in self.diagnosis_store.values()]

    def memory_items(self) -> Dict[str, List[Dict]]:
        return self.memory_store.export_items()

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
        return {
            **build_memory_query_context(
                task_id=task_id,
                task_family=task_family,
                operation_family=operation_family or task_step_types or [],
                sheet_signature=sheet_signature or {},
                state_signature=state_signature or {},
                user_goal_signature={
                    "task_domain": task_domain,
                    "task_keywords": task_keywords or [],
                    "task_step_types": task_step_types or [],
                },
                stage=stage,
            ),
            "task_domain": task_domain,
            "task_keywords": task_keywords or [],
            "task_step_types": task_step_types or [],
        }

    def as_plan_templates(self, skills: List[Skill], query_ctx: Optional[Dict[str, object]] = None) -> List[PlanTemplate]:
        task_family = str((query_ctx or {}).get("task_family", "general"))
        templates: List[PlanTemplate] = []
        for skill in skills:
            templates.append(
                PlanTemplate(
                    memory_id=skill.skill_id,
                    name=skill.name or skill.trigger[:60],
                    task_family=task_family,
                    trigger_signature={
                        "domain": skill.domain,
                        "memory_type": skill.memory_type,
                        "transfer_scope": skill.transfer_scope,
                    },
                    plan_outline=[step for step in [skill.edit_intent, skill.action_rule] if step],
                    required_checks=list(dict.fromkeys(skill.self_check or ([skill.verification] if skill.verification else []))),
                    anti_goals=list(dict.fromkeys(skill.negative_signal)),
                    support_count=max(skill.usage_count, len(skill.source_patches)),
                    success_rate=(skill.success_count / skill.usage_count) if skill.usage_count else 0.0,
                    confidence=skill.confidence,
                    source_case_ids=skill.source_patches[:],
                    tags=skill.transfer_scope[:],
                )
            )
        return templates

    def as_failure_guards(self, diagnoses: List[DiagnosisRecord], stage: str = "planner") -> List[FailureGuard]:
        guards: List[FailureGuard] = []
        for diag in diagnoses:
            for idx, constraint in enumerate(diag.generalized_constraints or []):
                guards.append(
                    FailureGuard(
                        memory_id=f"{diag.task_id}:{stage}:guard:{idx}",
                        name=diag.generalized_pattern or f"{stage} failure guard",
                        stage=stage,
                        trigger_signature={
                            "domain": diag.domain,
                            "pattern": diag.generalized_pattern,
                        },
                        anti_pattern=diag.generalized_pattern or diag.wrong_assumption,
                        constraint=constraint,
                        rationale=diag.wrong_assumption or diag.failure_signal or diag.notes,
                        scope=diag.generalized_pattern or "general",
                        support_case_ids=[diag.task_id],
                        support_count=1,
                        confidence=max(0.35, 1.0 - min(diag.reusability, 0.9) * 0.2),
                        active=True,
                    )
                )
        return guards

    def as_episode_cases(self, diagnoses: List[DiagnosisRecord], query_ctx: Optional[Dict[str, object]] = None) -> List[EpisodeCase]:
        query_ctx = query_ctx or {}
        task_family = str(query_ctx.get("task_family", "general"))
        operation_family = list(query_ctx.get("operation_family", []))
        sheet_signature = dict(query_ctx.get("sheet_signature", {}))
        state_signature = dict(query_ctx.get("state_signature", {}))
        cases: List[EpisodeCase] = []
        for diag in diagnoses:
            cases.append(
                EpisodeCase(
                    memory_id=f"episode:{diag.task_id}",
                    task_id=diag.task_id,
                    split="unknown",
                    task_family=task_family,
                    operation_family=operation_family[:],
                    sheet_signature=sheet_signature.copy(),
                    state_signature=state_signature.copy(),
                    plan_text="",
                    execution_trace=[],
                    failure_stage="planner_or_execution",
                    failure_signature=diag.failure_signal,
                    postmortem=diag.wrong_assumption or diag.missing_fix,
                    outcome="failure",
                    verifier_summary=diag.failure_signal,
                )
            )
        return cases

    def as_procedural_skills(self, skills: List[Skill], stage: str = "planner") -> List[ProceduralSkill]:
        procedures: List[ProceduralSkill] = []
        for skill in skills:
            procedure_steps = [step for step in [skill.action_rule, *skill.repair_template] if step]
            procedures.append(
                ProceduralSkill(
                    memory_id=skill.skill_id,
                    name=skill.name or skill.trigger[:60],
                    stage=stage,
                    trigger_signature={
                        "domain": skill.domain,
                        "memory_type": skill.memory_type,
                    },
                    preconditions=[skill.trigger] if skill.trigger else [],
                    procedure_steps=procedure_steps,
                    invariants=list(dict.fromkeys(skill.self_check)),
                    postchecks=list(dict.fromkeys(skill.self_check or ([skill.verification] if skill.verification else []))),
                    scope=(skill.transfer_scope[0] if skill.transfer_scope else "general"),
                    support_case_ids=skill.source_patches[:],
                    support_count=max(skill.usage_count, len(skill.source_patches)),
                    success_rate=(skill.success_count / skill.usage_count) if skill.usage_count else 0.0,
                    confidence=skill.confidence,
                    active=not skill.frozen,
                )
            )
        return procedures

    def as_repair_operators(self, skills: List[Skill]) -> List[RepairOperator]:
        operators: List[RepairOperator] = []
        for skill in skills:
            operators.append(
                RepairOperator(
                    memory_id=skill.skill_id,
                    name=skill.name or skill.trigger[:60],
                    failure_signature=skill.verifier_symptom or skill.failure_pattern,
                    applicable_scope=(skill.transfer_scope[0] if skill.transfer_scope else "general"),
                    trigger_conditions=[item for item in [skill.trigger, skill.failure_pattern] if item],
                    repair_actions=[item for item in [skill.repair_action, skill.action_rule, *skill.repair_template] if item],
                    verification_steps=list(dict.fromkeys(skill.self_check or ([skill.verification] if skill.verification else []))),
                    support_case_ids=skill.source_patches[:],
                    success_rate=(skill.success_count / skill.usage_count) if skill.usage_count else 0.0,
                    confidence=skill.confidence,
                    verifier_specific=(skill.memory_type == "verifier_fix"),
                    active=not skill.frozen,
                )
            )
        return operators

    def build_planner_context(self, query_ctx: Dict[str, object]) -> Dict[str, object]:
        return self.context_compiler.build_planner_context(query_ctx)

    def build_executor_context(self, query_ctx: Dict[str, object], current_subgoal: str = "") -> Dict[str, object]:
        return self.context_compiler.build_executor_context(query_ctx, current_subgoal=current_subgoal)

    def build_repair_context(self, query_ctx: Dict[str, object], failure_signature: str, verifier_feedback: str = "") -> Dict[str, object]:
        return self.context_compiler.build_repair_context(query_ctx, failure_signature=failure_signature, verifier_feedback=verifier_feedback)

    def _infer_skill_step_types(self, skill: Skill) -> List[str]:
        text = " ".join(
            [
                skill.trigger,
                skill.action_rule,
                skill.failure_pattern,
                skill.verification,
            ]
        ).lower()
        matched = []
        for step_type, hints in self.STEP_TYPE_HINTS.items():
            if any(hint in text for hint in hints):
                matched.append(step_type)
        return matched

    def _iter_skills(self, libraries: Optional[List[str]] = None):
        selected = libraries or ["general", "contrast"]
        seen = set()
        for library_name in selected:
            source = self._select_library(library_name)
            for skill_id, skill in source.items():
                if skill_id in seen:
                    continue
                seen.add(skill_id)
                yield skill_id, skill

    def _select_library(self, library: str) -> Dict[str, Skill]:
        if library == "contrast":
            return self.contrast_skills
        return self.general_skills

    def _refresh_merged_view(self) -> None:
        self.skills = {**self.general_skills, **self.contrast_skills}
