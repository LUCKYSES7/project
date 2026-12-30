"""Tri-Core asynchronous orchestrator: Eco/Deep routing, intent-gated memory, and stream filtering."""

from __future__ import annotations

import asyncio
import copy
import json
import re
import time
from dataclasses import dataclass, field
from typing import Any, AsyncIterator, Dict, List, Literal, Optional, Set

from llm_client import CURRENT_CORE_VAR, LLMClient, TokenUsage, estimate_tokens, get_model_pricing
from storage import DEFAULT_MEMORY_TEMPLATE, SQLiteStorage
from weight_engine import WeightEngine, normalize_scenario

EVAL_DELIMITER = "===EVAL_JSON==="

RunMode = Literal["eco", "deep"]
MemoryPolicy = Literal["auto", "force", "off"]
EcoProfile = Literal["extreme_save", "balanced", "safe"]

DEFAULT_MEMORY: Dict[str, Any] = copy.deepcopy(DEFAULT_MEMORY_TEMPLATE)
MEMORY_REQUIRED_KEYS = (
    "meta",
    "profile",
    "decisions",
    "exact_entities",
    "open_loops",
    "timeline_index",
)

LOW_CONFIDENCE_PHRASES = (
    "我不确定",
    "无法确认",
    "抱歉我不太清楚",
    "可能存在错误",
    "需要进一步核实",
    "不太确定",
)

CODE_QUERY_SIGNALS = (
    "代码",
    "报错",
    "c++",
    "python",
    "def ",
    "class ",
    "bug",
    "段错误",
    "指针",
    "编译",
    "函数",
)

EXTREME_SAVE_ALGO_SIGNALS = (
    "算法",
    "架构",
    "推导",
    "证明",
    "动态规划",
    "复杂度",
    "红黑树",
    "系统设计",
    "architecture",
    "algorithm",
    "proof",
    "derive",
)

SAFE_COMPLEX_SIGNALS = (
    "代码",
    "报错",
    "c++",
    "python",
    "def ",
    "class ",
    "算法",
    "推导",
    "证明",
    "公式",
    "矩阵",
    "微分",
    "积分",
    "概率",
    "链表",
    "数据结构",
)


def check_low_confidence(user_message: str, answer: str) -> tuple[bool, str]:
    """Lightweight post-generation self-check on sub_a fast-path output."""
    text = (answer or "").strip()
    if not text:
        return True, "副核输出为空"

    for phrase in LOW_CONFIDENCE_PHRASES:
        if phrase in text:
            return True, f"检测到不确定表述：{phrase}"

    user_lower = (user_message or "").lower()
    is_code_query = any(sig in user_lower for sig in CODE_QUERY_SIGNALS)
    if is_code_query:
        fence_count = text.count("```")
        if fence_count % 2 == 1:
            return True, "代码回答中 Markdown 代码围栏未闭合"
        if text.endswith(("...", "……", "pass #", "# todo", "// ...")):
            return True, "代码回答疑似被截断"

    return False, ""


@dataclass
class PreprocessResult:
    refined_prompt: str
    scenario: str = "general"
    high_complexity: bool = False
    negative_feedback: bool = False
    recall_turns: List[int] = field(default_factory=list)
    record_memory: bool = True
    was_refined: bool = False
    refinement_type: str = "none"


class DelimiterStreamFilter:
    """Sliding tail-window filter that never leaks EVAL_DELIMITER or trailing eval JSON across chunks."""

    def __init__(self, delimiter: str = EVAL_DELIMITER) -> None:
        self.delimiter = delimiter
        self._buffer: str = ""
        self._triggered: bool = False
        self.hidden_tail: str = ""

    @property
    def triggered(self) -> bool:
        return self._triggered

    def feed(self, chunk: str) -> str:
        if not chunk:
            return ""
        if self._triggered:
            self.hidden_tail += chunk
            return ""

        self._buffer += chunk
        idx = self._buffer.find(self.delimiter)
        if idx != -1:
            visible = self._buffer[:idx]
            self.hidden_tail = self._buffer[idx + len(self.delimiter) :]
            self._buffer = ""
            self._triggered = True
            return visible

        keep = max(0, len(self.delimiter) - 1)
        if len(self._buffer) > keep:
            emit_len = len(self._buffer) - keep
            visible = self._buffer[:emit_len]
            self._buffer = self._buffer[emit_len:]
            return visible
        return ""

    def flush(self) -> str:
        if self._triggered:
            return ""
        remaining = self._buffer
        self._buffer = ""
        return remaining


def _extract_json_object(raw_text: str) -> Optional[Dict[str, Any]]:
    if not raw_text:
        return None
    text = raw_text.strip()
    # Strip markdown code fences if present
    fence_match = re.search(r"```(?:json)?\s*([\s\S]*?)```", text)
    if fence_match:
        text = fence_match.group(1).strip()

    try:
        obj = json.loads(text)
        return obj if isinstance(obj, dict) else None
    except json.JSONDecodeError:
        pass

    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end != -1 and end > start:
        try:
            obj = json.loads(text[start : end + 1])
            return obj if isinstance(obj, dict) else None
        except json.JSONDecodeError:
            return None
    return None


def _validate_hot_memory(candidate: Dict[str, Any]) -> bool:
    if not isinstance(candidate, dict):
        return False
    for key in MEMORY_REQUIRED_KEYS:
        if key not in candidate:
            return False
    if not isinstance(candidate["meta"], dict):
        return False
    if not isinstance(candidate["profile"], dict):
        return False
    if not isinstance(candidate["decisions"], list):
        return False
    if not isinstance(candidate["exact_entities"], dict):
        return False
    if not isinstance(candidate["open_loops"], list):
        return False
    if not isinstance(candidate["timeline_index"], list):
        return False
    return True


def _estimate_call_cost_usd(model: str, prompt_text: str, est_completion_tokens: int = 350) -> float:
    in_price, out_price = get_model_pricing(model)
    p_tok = estimate_tokens(prompt_text)
    cost = (p_tok / 1_000_000.0) * in_price + (est_completion_tokens / 1_000_000.0) * out_price
    return round(cost, 8)


class TriCoreOrchestrator:
    """Async tri-core orchestrator managing routing, streaming, weights, and tiered memory."""

    def __init__(
        self,
        session_id: str,
        llm: LLMClient,
        storage: SQLiteStorage,
        model_map: Optional[Dict[str, str]] = None,
        sub_core_timeout: float = 25.0,
    ) -> None:
        self.session_id = session_id
        self.llm = llm
        self.storage = storage
        self.sub_core_timeout = sub_core_timeout

        self._initial_model_map = dict(model_map) if model_map else None
        self.model_map: Dict[str, Any] = {}
        self.eco_profile: EcoProfile = "balanced"
        self.budget_limit_cny: Optional[float] = None
        self.locked_memory_keys: List[str] = []
        self.weight_engine: WeightEngine = WeightEngine()
        self.hot_memory: Dict[str, Any] = copy.deepcopy(DEFAULT_MEMORY)

        self._initialized: bool = False
        self._memory_lock = asyncio.Lock()
        self._bg_tasks: Set[asyncio.Task[Any]] = set()

    async def initialize(self) -> None:
        state = await self.storage.ensure_session(self.session_id, self._initial_model_map)
        self.weight_engine = WeightEngine.from_dict(state["weight_matrix"])
        loaded_mem = state["hot_memory"]
        self.hot_memory = (
            loaded_mem if _validate_hot_memory(loaded_mem) else copy.deepcopy(DEFAULT_MEMORY)
        )
        self.model_map = dict(state["model_map"])
        ep = self.model_map.get("eco_profile", "balanced")
        self.eco_profile = ep if ep in ("extreme_save", "balanced", "safe") else "balanced"
        bl = self.model_map.get("budget_limit_cny")
        self.budget_limit_cny = float(bl) if bl is not None else None
        locks = self.model_map.get("locked_memory_keys")
        self.locked_memory_keys = [k for k in (locks or []) if k in MEMORY_REQUIRED_KEYS]
        self._initialized = True

    async def _ensure_initialized(self) -> None:
        if not self._initialized:
            await self.initialize()

    async def reload_from_storage(self) -> None:
        self._initialized = False
        await self.initialize()

    def _usage_callback(self, role: str):
        async def _on_usage(usage: TokenUsage) -> None:
            await self.storage.log_usage(
                session_id=self.session_id,
                role=role,
                model=usage.model,
                prompt_tokens=usage.prompt_tokens,
                completion_tokens=usage.completion_tokens,
                cost_usd=usage.cost_usd,
            )

        return _on_usage

    def _build_memory_context(
        self,
        recalled_turns: List[Dict[str, Any]],
        plugin_prompt: Optional[str] = None,
    ) -> str:
        parts: List[str] = [
            "【当前热记忆状态】\n" + json.dumps(self.hot_memory, ensure_ascii=False)
        ]
        if recalled_turns:
            recall_lines = ["【回溯的早期原档】"]
            for t in recalled_turns:
                recall_lines.append(
                    f"[第 {t['turn_id']} 轮 | 场景: {t['scenario']}]\n"
                    f"用户: {t['user_message']}\n"
                    f"助手: {t['main_answer']}"
                )
            parts.append("\n".join(recall_lines))
        if plugin_prompt:
            parts.append("【激活插件指令】\n" + plugin_prompt.strip())
        return "\n\n".join(parts)

    async def _run_preprocess(
        self,
        user_message: str,
        user_feedback: Optional[str] = None,
    ) -> PreprocessResult:
        sys_prompt = (
            "你是 Tri-Core AI 的前置路由与意图门控模块（兼口语提纯）。"
            "你的核心目标不是把话改得文绉绉，而是把模糊的口语化表达转化为利于后续模型精准理解的专业化任务指令，为主核节省猜测上下文和追问的 Token。\n\n"
            "【必须转换的 5 类口语化表达】\n"
            "1. pronoun_resolution（指代模糊/缺主语，如“这个还是不对，按刚才那个改一下”）：结合热记忆完成代词消解，补全具体对象、轮次结论与上下文。\n"
            "2. error_clarification（笼统报错/情绪化描述，如“代码跑起来炸了，一直报错”）：提炼具体技术问题与排查重点，精准归类为 logic_code。\n"
            "3. term_standardization（非标准土话术语，如“绕来绕去的队列怎么算有多少个”）：转化为标准学科术语与边界条件。\n"
            "4. constraint_completion（缺约束的宽泛提问，如“帮我写得像样点”）：补全学术体裁、保留指标、结构或字数约束。\n"
            "5. turn_recall（跨轮次模糊回溯，如“最开始说的那个办法叫啥”）：转化为明确检索指令并同步填写 recall_turns 轮次号。\n\n"
            "【严禁改写、必须原样放行的 2 类表达】\n"
            "- 寒暄与无关闲聊（如“今天好累”“谢谢”“晚上吃啥”）：直接原样保留到 refined_prompt，设 was_refined=false, refinement_type=\"none\", record_memory=false。\n"
            "- 关键实体与原代码（变量名、报错码、公式符号、文件路径、原代码片段）：只能做结构化补全，绝不可改写或缩写这些逐字敏感信息。\n\n"
            "请输出严格 JSON 对象，包含以下字段：\n"
            '- "refined_prompt": 提纯后的专业化指令（若原样放行则与用户原话一致）\n'
            '- "was_refined": 布尔值，是否进行了口语提纯改写\n'
            '- "refinement_type": "pronoun_resolution" | "error_clarification" | "term_standardization" | "constraint_completion" | "turn_recall" | "none"\n'
            '- "scenario": 必须是 "logic_code" | "fact_analysis" | "creative_copy" | "general" 之一\n'
            '- "high_complexity": 布尔值，简单问答/寒暄为 false，深度推理/复杂编程/长文为 true\n'
            '- "negative_feedback": 布尔值，用户是否表达了前序回答错误、不满意或要求重答\n'
            '- "recall_turns": 整数数组，需要从冷记忆回溯的历史轮次编号，无则 []\n'
            '- "record_memory": 布尔值，本轮是否包含值得写入长期热记忆的事实/偏好/决策；纯闲聊或寒暄请设为 false\n'
            "严禁输出除 JSON 以外的任何文字。"
        )
        user_payload = (
            f"热记忆摘要：\n{json.dumps(self.hot_memory, ensure_ascii=False)}\n\n"
            f"用户输入：\n{user_message}"
        )
        if user_feedback:
            user_payload += f"\n\n用户显式反馈：{user_feedback}"

        token = CURRENT_CORE_VAR.set("sub_b")
        try:
            raw = await self.llm.complete(
                model=self.model_map["sub_b"],
                system_prompt=sys_prompt,
                user_prompt=user_payload,
                max_tokens=500,
                json_mode=True,
                temperature=0.1,
                on_usage=self._usage_callback("preprocess"),
            )
        finally:
            CURRENT_CORE_VAR.reset(token)
        parsed = _extract_json_object(raw) or {}

        raw_recall = parsed.get("recall_turns", [])
        recall_turns: List[int] = []
        if isinstance(raw_recall, list):
            for item in raw_recall:
                try:
                    tid = int(item)
                    if tid > 0 and tid not in recall_turns:
                        recall_turns.append(tid)
                except (TypeError, ValueError):
                    continue

        neg_fb = bool(parsed.get("negative_feedback", False))
        if user_feedback and any(
            k in user_feedback.lower()
            for k in ("wrong", "bad", "error", "不对", "错了", "不满意", "重来", "降级")
        ):
            neg_fb = True

        refined_text = str(parsed.get("refined_prompt") or user_message).strip()
        if "was_refined" in parsed:
            was_refined = bool(parsed["was_refined"])
        else:
            was_refined = refined_text != user_message.strip()
        refinement_type = str(parsed.get("refinement_type") or ("none" if not was_refined else "term_standardization"))

        return PreprocessResult(
            refined_prompt=refined_text,
            scenario=normalize_scenario(str(parsed.get("scenario", "general"))),
            high_complexity=bool(parsed.get("high_complexity", False)),
            negative_feedback=neg_fb,
            recall_turns=recall_turns,
            record_memory=bool(parsed.get("record_memory", True)),
            was_refined=was_refined,
            refinement_type=refinement_type,
        )

    async def refine_only(self, user_message: str) -> PreprocessResult:
        """Public helper for live pre-send prompt refinement preview."""
        await self._ensure_initialized()
        return await self._run_preprocess(user_message)

    async def _run_sub_core_consultation(
        self,
        core_name: str,
        scenario: str,
        refined_prompt: str,
        context_block: str,
    ) -> str:
        role_hint = (
            "副核 A（结构化推导与实现视角）"
            if core_name == "sub_a"
            else "副核 B（事实核验、边界条件与盲点挑刺视角）"
        )
        sys_prompt = (
            f"你是 Tri-Core AI 异构协同系统中的 {role_hint}，当前场景为 {scenario}。"
            "请提供精炼、独立、有信息增量的分析意见，重点指出关键步骤、潜在陷阱或被忽略的边界条件。"
        )
        user_prompt = f"{context_block}\n\n【待会诊问题】\n{refined_prompt}"
        token = CURRENT_CORE_VAR.set(core_name)
        try:
            return await asyncio.wait_for(
                self.llm.complete(
                    model=self.model_map[core_name],
                    system_prompt=sys_prompt,
                    user_prompt=user_prompt,
                    max_tokens=900,
                    json_mode=False,
                    temperature=0.35,
                    on_usage=self._usage_callback(core_name),
                ),
                timeout=self.sub_core_timeout,
            )
        finally:
            CURRENT_CORE_VAR.reset(token)

    async def _update_memory_async(
        self,
        turn_id: int,
        scenario: str,
        user_message: str,
        final_answer: str,
    ) -> None:
        async with self._memory_lock:
            old_memory = copy.deepcopy(self.hot_memory)
            try:
                sys_prompt = (
                    "你是 Tri-Core AI 的热记忆状态整理模块。请基于旧热记忆与本轮对话，"
                    "输出更新后的严格 6 栏 JSON（meta, profile, decisions, exact_entities, open_loops, timeline_index）。"
                    "保持精炼，不要丢失重要实体与关键决策，严禁输出 JSON 以外的字符。"
                )
                user_prompt = (
                    f"【旧热记忆】\n{json.dumps(old_memory, ensure_ascii=False)}\n\n"
                    f"【本轮信息】turn_id={turn_id}, scenario={scenario}\n"
                    f"用户：{user_message}\n"
                    f"助手：{final_answer}"
                )
                token = CURRENT_CORE_VAR.set("sub_b")
                try:
                    raw = await self.llm.complete(
                        model=self.model_map["sub_b"],
                        system_prompt=sys_prompt,
                        user_prompt=user_prompt,
                        max_tokens=900,
                        json_mode=True,
                        temperature=0.1,
                        on_usage=self._usage_callback("historian"),
                    )
                finally:
                    CURRENT_CORE_VAR.reset(token)
                parsed = _extract_json_object(raw)
                if parsed is None or not _validate_hot_memory(parsed):
                    # Atomic rollback on invalid JSON
                    self.hot_memory = old_memory
                    return

                # Refresh latest locked keys from storage so live toggles always apply
                latest_sess = await self.storage.ensure_session(self.session_id)
                active_locks = [
                    k
                    for k in (latest_sess["model_map"].get("locked_memory_keys") or self.locked_memory_keys)
                    if k in MEMORY_REQUIRED_KEYS
                ]
                self.locked_memory_keys = active_locks

                if "meta" not in active_locks:
                    parsed["meta"]["current_turn"] = max(
                        int(parsed["meta"].get("current_turn", 0)),
                        turn_id,
                    )
                    parsed["meta"]["current_scenario"] = scenario

                # Enforce read-only locks: overwrite locked fields with old_memory values
                for locked_key in active_locks:
                    parsed[locked_key] = copy.deepcopy(old_memory[locked_key])

                self.hot_memory = parsed
                await self.storage.save_session_state(
                    session_id=self.session_id,
                    hot_memory_json=json.dumps(self.hot_memory, ensure_ascii=False),
                )
            except Exception:
                # Atomic rollback on unexpected error
                self.hot_memory = old_memory

    async def wait_background_tasks(self) -> None:
        if not self._bg_tasks:
            return
        tasks = list(self._bg_tasks)
        await asyncio.gather(*tasks, return_exceptions=True)

    @staticmethod
    def _should_use_skeleton(
        prep: PreprocessResult,
        user_message: str,
        eco_profile: EcoProfile,
    ) -> bool:
        combined = f"{user_message} {prep.refined_prompt}".lower()
        if eco_profile == "extreme_save":
            # Only escalate to main skeleton when high complexity AND explicit algorithm/architecture derivation
            if not prep.high_complexity:
                return False
            is_algo_arch = prep.scenario == "logic_code" and any(
                sig in combined for sig in EXTREME_SAVE_ALGO_SIGNALS
            )
            return is_algo_arch
        if eco_profile == "safe":
            if prep.high_complexity:
                return True
            if prep.scenario == "logic_code":
                return True
            if any(sig in combined for sig in SAFE_COMPLEX_SIGNALS):
                return True
            return len(user_message.strip()) >= 80
        # balanced (default)
        return prep.high_complexity

    async def handle_message_stream(
        self,
        user_message: str,
        mode: RunMode = "eco",
        memory_policy: MemoryPolicy = "auto",
        user_feedback: Optional[str] = None,
        plugin_prompt: Optional[str] = None,
        eco_profile: Optional[EcoProfile] = None,
        enable_refine: bool = True,
    ) -> AsyncIterator[Dict[str, Any]]:
        await self._ensure_initialized()

        t_start = time.perf_counter()
        t_first_token: Optional[float] = None

        active_eco_profile: EcoProfile = (
            eco_profile
            if eco_profile in ("extreme_save", "balanced", "safe")
            else self.eco_profile
        )

        # Budget guard check before executing turn
        billing_pre = await self.storage.get_session_billing(self.session_id)
        budget_exceeded = bool(billing_pre.get("budget_exceeded", False))
        budget_warning = bool(billing_pre.get("budget_warning", False))
        budget_downgraded = False
        effective_mode: RunMode = mode

        if budget_exceeded and mode == "deep":
            effective_mode = "eco"
            budget_downgraded = True
            yield {
                "type": "status",
                "stage": "budget_downgrade",
                "message": "已达到会话预算上限，自动锁定 Eco 模式",
                "detail": "已达到会话预算上限，自动锁定 Eco 模式",
            }

        max_cold_turn = await self.storage.get_max_turn_id(self.session_id)
        mem_turn = int(self.hot_memory.get("meta", {}).get("current_turn", 0))
        next_turn = max(max_cold_turn, mem_turn) + 1

        weight_logs: List[Dict[str, Any]] = []
        sub_core_errors: Dict[str, str] = {}

        # --------------------------------------------------------------
        # Stage 1: Preprocess & intent gating (sub_b)
        # --------------------------------------------------------------
        yield {
            "type": "status",
            "stage": "preprocess",
            "detail": "正在进行口语提纯与意图路由..." if enable_refine else "正在分析任务意图与路由策略...",
        }
        prep = await self._run_preprocess(user_message, user_feedback=user_feedback)
        self.weight_engine.on_scenario_switch(prep.scenario)
        if not enable_refine:
            prep.refined_prompt = user_message
            prep.was_refined = False
            prep.refinement_type = "none"
        else:
            yield {
                "type": "refined_prompt",
                "original": user_message,
                "refined": prep.refined_prompt,
                "was_refined": prep.was_refined,
                "refinement_type": prep.refinement_type,
                "scenario": prep.scenario,
                "recall_turns": prep.recall_turns,
            }

        # --------------------------------------------------------------
        # Stage 2: On-demand cold memory recall
        # --------------------------------------------------------------
        recalled_turns: List[Dict[str, Any]] = []
        if prep.recall_turns:
            yield {
                "type": "status",
                "stage": "recalling",
                "turns": prep.recall_turns,
                "detail": f"正在回溯历史原档（第 {', '.join(map(str, prep.recall_turns))} 轮）...",
            }
            recalled_turns = await self.storage.get_cold_turns(
                self.session_id,
                turn_ids=prep.recall_turns,
            )

        context_block = self._build_memory_context(recalled_turns, plugin_prompt=plugin_prompt)
        answer_chunks: List[str] = []
        route_label = "fast_path_sub_a"

        # --------------------------------------------------------------
        # Stage 3: Mode branching execution
        # --------------------------------------------------------------
        use_skeleton = self._should_use_skeleton(prep, user_message, active_eco_profile)

        if effective_mode == "eco" and prep.negative_feedback:
            route_label = "main_fallback"
            penalty_log = self.weight_engine.penalize(prep.scenario, "sub_a", delta=10.0)
            weight_logs.append(penalty_log)
            yield {
                "type": "status",
                "stage": "main_fallback",
                "detail": "检测到负反馈，已扣减副核 A 权重并切换主核保底作答...",
            }
            sys_prompt = (
                "你是 Tri-Core AI 主核。用户对前序回答提出异议，请严谨审视上下文并给出准确、完整的修正回答。"
            )
            if plugin_prompt:
                sys_prompt += f"\n\n{plugin_prompt}"
            user_prompt = f"{context_block}\n\n【用户原话】\n{user_message}\n\n【精炼意图】\n{prep.refined_prompt}"
            token = CURRENT_CORE_VAR.set("main")
            try:
                async for chunk in self.llm.stream_complete(
                    model=self.model_map["main"],
                    system_prompt=sys_prompt,
                    user_prompt=user_prompt,
                    max_tokens=2000,
                    temperature=0.25,
                    on_usage=self._usage_callback("main"),
                ):
                    if t_first_token is None:
                        t_first_token = time.perf_counter()
                    answer_chunks.append(chunk)
                    yield {"type": "token", "content": chunk}
            finally:
                CURRENT_CORE_VAR.reset(token)

        elif effective_mode == "eco" and not use_skeleton:
            route_label = "fast_path_sub_a"
            yield {
                "type": "status",
                "stage": "eco_fast_path",
                "detail": "Eco 快车道：由副核 A 直接响应（主核零消耗）",
            }
            sys_prompt = (
                "你是 Tri-Core AI 高效助学副核 A。请直接、准确、简洁地回答用户问题。"
            )
            if plugin_prompt:
                sys_prompt += f"\n\n{plugin_prompt}"
            user_prompt = f"{context_block}\n\n【用户问题】\n{prep.refined_prompt}"
            token = CURRENT_CORE_VAR.set("sub_a")
            try:
                async for chunk in self.llm.stream_complete(
                    model=self.model_map["sub_a"],
                    system_prompt=sys_prompt,
                    user_prompt=user_prompt,
                    max_tokens=1600,
                    temperature=0.3,
                    on_usage=self._usage_callback("sub_a"),
                ):
                    if t_first_token is None:
                        t_first_token = time.perf_counter()
                    answer_chunks.append(chunk)
                    yield {"type": "token", "content": chunk}
            finally:
                CURRENT_CORE_VAR.reset(token)

            sub_a_answer = "".join(answer_chunks)
            low_conf, low_conf_reason = check_low_confidence(user_message, sub_a_answer)
            if low_conf:
                route_label = "auto_upgrade_main"
                penalty_log = self.weight_engine.penalize(prep.scenario, "sub_a", delta=3.0)
                weight_logs.append(penalty_log)
                yield {
                    "type": "status",
                    "stage": "auto_upgrade_main",
                    "message": "副核回答存在不确定性，自动升级主核重答",
                    "detail": "副核回答存在不确定性，自动升级主核重答",
                    "reason": low_conf_reason,
                }
                answer_chunks = []
                upgrade_sys = (
                    "你是 Tri-Core AI 主核。副核 A 的初答触发了低置信度自检告警，请直接给出准确、完整、结构严谨的正式回答。"
                )
                if plugin_prompt:
                    upgrade_sys += f"\n\n{plugin_prompt}"
                upgrade_user = (
                    f"{context_block}\n\n【用户原话】\n{user_message}\n\n"
                    f"【精炼意图】\n{prep.refined_prompt}\n\n"
                    f"【自检触发原因】\n{low_conf_reason}"
                )
                token_up = CURRENT_CORE_VAR.set("main")
                try:
                    async for chunk in self.llm.stream_complete(
                        model=self.model_map["main"],
                        system_prompt=upgrade_sys,
                        user_prompt=upgrade_user,
                        max_tokens=2000,
                        temperature=0.25,
                        on_usage=self._usage_callback("main"),
                    ):
                        answer_chunks.append(chunk)
                        yield {"type": "token", "content": chunk}
                finally:
                    CURRENT_CORE_VAR.reset(token_up)
            else:
                saved_usd = _estimate_call_cost_usd(
                    self.model_map["main"],
                    sys_prompt + user_prompt,
                    est_completion_tokens=max(120, estimate_tokens(sub_a_answer)),
                )
                await self.storage.log_sleep_saving(
                    session_id=self.session_id,
                    core_name="main",
                    reason="eco_fast_path",
                    estimated_saved_usd=saved_usd,
                )

        elif effective_mode == "eco" and use_skeleton:
            route_label = "skeleton_fill"
            yield {
                "type": "status",
                "stage": "main_skeleton",
                "detail": "复杂任务分流：主核正在生成高密度核心推理骨架...",
            }
            skel_sys = (
                "你是 Tri-Core AI 主核。请仅输出不超过 400 字的高密度核心推理骨架与关键结论，"
                "无需展开冗长修辞，供副核 A 扩写使用。"
            )
            if plugin_prompt:
                skel_sys += f"\n\n{plugin_prompt}"
            skel_user = f"{context_block}\n\n【复杂任务】\n{prep.refined_prompt}"
            token = CURRENT_CORE_VAR.set("main")
            try:
                skeleton = await self.llm.complete(
                    model=self.model_map["main"],
                    system_prompt=skel_sys,
                    user_prompt=skel_user,
                    max_tokens=600,
                    json_mode=False,
                    temperature=0.25,
                    on_usage=self._usage_callback("main"),
                )
            finally:
                CURRENT_CORE_VAR.reset(token)

            yield {
                "type": "status",
                "stage": "sub_a_expanding",
                "detail": "副核 A 正在基于主核骨架高保真扩写...",
            }
            expand_sys = (
                "你是 Tri-Core AI 副核 A。请严格遵循主核给出的核心骨架，将其扩写为结构清晰、"
                "细节完整、便于学习的正式回答，不得偏离骨架核心结论。"
            )
            if plugin_prompt:
                expand_sys += f"\n\n{plugin_prompt}"
            expand_user = (
                f"{context_block}\n\n【用户问题】\n{prep.refined_prompt}\n\n"
                f"【主核核心骨架】\n{skeleton}"
            )
            token_a = CURRENT_CORE_VAR.set("sub_a")
            try:
                async for chunk in self.llm.stream_complete(
                    model=self.model_map["sub_a"],
                    system_prompt=expand_sys,
                    user_prompt=expand_user,
                    max_tokens=2000,
                    temperature=0.3,
                    on_usage=self._usage_callback("sub_a"),
                ):
                    if t_first_token is None:
                        t_first_token = time.perf_counter()
                    answer_chunks.append(chunk)
                    yield {"type": "token", "content": chunk}
            finally:
                CURRENT_CORE_VAR.reset(token_a)

        else:
            # Deep mode: parallel consultation + main synthesis + hidden eval delimiter filter
            route_label = "deep_parallel"
            yield {
                "type": "status",
                "stage": "sub_cores",
                "detail": "Deep 模式并发会诊：正在调用活跃副核...",
            }
            active_subs = self.weight_engine.get_active_sub_cores(prep.scenario)
            sleeping_subs = self.weight_engine.get_sleeping_sub_cores(prep.scenario)

            for sub in sleeping_subs:
                saved_usd = _estimate_call_cost_usd(
                    self.model_map[sub],
                    context_block + prep.refined_prompt,
                    est_completion_tokens=300,
                )
                await self.storage.log_sleep_saving(
                    session_id=self.session_id,
                    core_name=sub,
                    reason="hysteresis_sleep",
                    estimated_saved_usd=saved_usd,
                )
                self.weight_engine.tick_sleeping_cooldown(prep.scenario, sub)

            sub_outputs: Dict[str, str] = {}

            async def _safe_call(sub_name: str) -> None:
                try:
                    sub_outputs[sub_name] = await self._run_sub_core_consultation(
                        core_name=sub_name,
                        scenario=prep.scenario,
                        refined_prompt=prep.refined_prompt,
                        context_block=context_block,
                    )
                except asyncio.TimeoutError:
                    sub_core_errors[sub_name] = f"timeout after {self.sub_core_timeout}s"
                except Exception as exc:
                    sub_core_errors[sub_name] = str(exc)

            if active_subs:
                await asyncio.gather(*(_safe_call(sub) for sub in active_subs))

            yield {
                "type": "status",
                "stage": "main_synthesis",
                "detail": "主核正在综合副核会诊意见并裁决输出...",
            }

            sub_report_lines: List[str] = []
            for sub in active_subs:
                w = self.weight_engine.get_state(prep.scenario, sub).current_weight
                if sub in sub_outputs:
                    sub_report_lines.append(
                        f"--- {sub} (当前权重 {w}) ---\n{sub_outputs[sub]}"
                    )
                elif sub in sub_core_errors:
                    sub_report_lines.append(
                        f"--- {sub} (调用异常: {sub_core_errors[sub]}) ---"
                    )
            sub_reports_text = (
                "\n\n".join(sub_report_lines)
                if sub_report_lines
                else "（本轮无活跃副核意见，请独立作答）"
            )

            synth_sys = (
                "你是 Tri-Core AI 主核裁决器。请综合用户问题、上下文与各副核意见给出最终高质量回答。\n"
                f"在正文完全结束后，请换行输出严格分隔符 `{EVAL_DELIMITER}`，紧接着输出一个 JSON 对象，"
                "对本轮参与会诊的副核进行三维增量打分（0~10 整数）：\n"
                '{"sub_a": {"blind_spot": 8, "accuracy": 9, "adoption": 7}, '
                '"sub_b": {"blind_spot": 7, "accuracy": 8, "adoption": 6}}\n'
                f"注意：分隔符 `{EVAL_DELIMITER}` 及之后的内容仅供系统内部权重更新，绝不能出现在正文之中。"
            )
            if plugin_prompt:
                synth_sys += f"\n\n{plugin_prompt}"
            synth_user = (
                f"{context_block}\n\n【用户问题】\n{prep.refined_prompt}\n\n"
                f"【副核会诊意见】\n{sub_reports_text}"
            )

            stream_filter = DelimiterStreamFilter(EVAL_DELIMITER)
            token_m = CURRENT_CORE_VAR.set("main")
            try:
                async for chunk in self.llm.stream_complete(
                    model=self.model_map["main"],
                    system_prompt=synth_sys,
                    user_prompt=synth_user,
                    max_tokens=2400,
                    temperature=0.25,
                    on_usage=self._usage_callback("main"),
                ):
                    visible = stream_filter.feed(chunk)
                    if visible:
                        if t_first_token is None:
                            t_first_token = time.perf_counter()
                        answer_chunks.append(visible)
                        yield {"type": "token", "content": visible}
            finally:
                CURRENT_CORE_VAR.reset(token_m)

            tail_visible = stream_filter.flush()
            if tail_visible:
                answer_chunks.append(tail_visible)
                yield {"type": "token", "content": tail_visible}

            # Parse hidden evaluation JSON and update EMA weights
            if stream_filter.hidden_tail.strip():
                eval_data = _extract_json_object(stream_filter.hidden_tail)
                if isinstance(eval_data, dict):
                    for sub in active_subs:
                        scores = eval_data.get(sub)
                        if isinstance(scores, dict):
                            log = self.weight_engine.update_from_eval(
                                scenario=prep.scenario,
                                core=sub,
                                blind_spot=float(scores.get("blind_spot", 5)),
                                accuracy=float(scores.get("accuracy", 5)),
                                adoption=float(scores.get("adoption", 5)),
                            )
                            weight_logs.append(log)

        final_answer = "".join(answer_chunks).strip()

        # --------------------------------------------------------------
        # Stage 4: Zero-cost cold memory persistence
        # --------------------------------------------------------------
        await self.storage.save_cold_turn(
            session_id=self.session_id,
            turn_id=next_turn,
            scenario=prep.scenario,
            user_message=user_message,
            main_answer=final_answer,
            route=route_label,
            refined_prompt=prep.refined_prompt if prep.was_refined else "",
        )

        # Persist updated weights & turn meta immediately (respecting meta lock if set)
        if "meta" not in self.locked_memory_keys:
            self.hot_memory["meta"]["current_turn"] = next_turn
            self.hot_memory["meta"]["current_scenario"] = prep.scenario
        await self.storage.save_session_state(
            session_id=self.session_id,
            weight_matrix_json=self.weight_engine.to_json(),
            hot_memory_json=json.dumps(self.hot_memory, ensure_ascii=False),
        )

        # --------------------------------------------------------------
        # Stage 5: Intent-gated async hot memory update
        # --------------------------------------------------------------
        should_write_memory = (memory_policy == "force") or (
            memory_policy == "auto" and prep.record_memory
        )
        if should_write_memory:
            task = asyncio.create_task(
                self._update_memory_async(
                    turn_id=next_turn,
                    scenario=prep.scenario,
                    user_message=user_message,
                    final_answer=final_answer,
                )
            )
            self._bg_tasks.add(task)
            task.add_done_callback(self._bg_tasks.discard)

        billing_post = await self.storage.get_session_billing(self.session_id)
        t_end = time.perf_counter()
        total_time_s = round(max(0.01, t_end - t_start), 2)
        thinking_time_s = round(
            max(0.01, (t_first_token - t_start) if t_first_token is not None else total_time_s),
            2,
        )
        gen_time_s = max(0.05, total_time_s - thinking_time_s)
        output_tokens = estimate_tokens(final_answer) if final_answer else 0
        tokens_per_sec = round(output_tokens / gen_time_s, 1) if output_tokens > 0 else 0.0

        # --------------------------------------------------------------
        # Stage 6: Done event
        # --------------------------------------------------------------
        yield {
            "type": "done",
            "mode": effective_mode,
            "requested_mode": mode,
            "eco_profile": active_eco_profile,
            "route": route_label,
            "turn_id": next_turn,
            "scenario": prep.scenario,
            "memory_written": should_write_memory,
            "refined_prompt": prep.refined_prompt,
            "was_refined": prep.was_refined,
            "refinement_type": prep.refinement_type,
            "budget_warning": bool(billing_post.get("budget_warning", budget_warning)),
            "budget_exceeded": bool(billing_post.get("budget_exceeded", budget_exceeded)),
            "budget_downgraded": budget_downgraded,
            "metrics": {
                "thinking_time_s": thinking_time_s,
                "total_time_s": total_time_s,
                "output_tokens": output_tokens,
                "tokens_per_sec": tokens_per_sec,
            },
            "weight_logs": weight_logs,
            "sub_core_errors": sub_core_errors,
        }
