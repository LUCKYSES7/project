"""Tri-Core asynchronous orchestrator: Eco/Deep routing, intent-gated memory, and stream filtering."""

from __future__ import annotations

import asyncio
import copy
import json
import re
from dataclasses import dataclass, field
from typing import Any, AsyncIterator, Dict, List, Literal, Optional, Set

from llm_client import LLMClient, TokenUsage, estimate_tokens, get_model_pricing
from storage import DEFAULT_MEMORY_TEMPLATE, SQLiteStorage
from weight_engine import WeightEngine, normalize_scenario

EVAL_DELIMITER = "===EVAL_JSON==="

RunMode = Literal["eco", "deep"]
MemoryPolicy = Literal["auto", "force", "off"]

DEFAULT_MEMORY: Dict[str, Any] = copy.deepcopy(DEFAULT_MEMORY_TEMPLATE)
MEMORY_REQUIRED_KEYS = (
    "meta",
    "profile",
    "decisions",
    "exact_entities",
    "open_loops",
    "timeline_index",
)


@dataclass
class PreprocessResult:
    refined_prompt: str
    scenario: str = "general"
    high_complexity: bool = False
    negative_feedback: bool = False
    recall_turns: List[int] = field(default_factory=list)
    record_memory: bool = True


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
        self.model_map: Dict[str, str] = {}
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
            "你是 Tri-Core AI 的前置路由与意图门控模块（sub_b）。"
            "请结合当前热记忆与用户输入，输出严格 JSON 对象，包含以下字段：\n"
            '- "refined_prompt": 精炼后的清晰任务描述（字符串）\n'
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

        raw = await self.llm.complete(
            model=self.model_map["sub_b"],
            system_prompt=sys_prompt,
            user_prompt=user_payload,
            max_tokens=500,
            json_mode=True,
            temperature=0.1,
            on_usage=self._usage_callback("preprocess"),
        )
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

        return PreprocessResult(
            refined_prompt=str(parsed.get("refined_prompt") or user_message),
            scenario=normalize_scenario(str(parsed.get("scenario", "general"))),
            high_complexity=bool(parsed.get("high_complexity", False)),
            negative_feedback=neg_fb,
            recall_turns=recall_turns,
            record_memory=bool(parsed.get("record_memory", True)),
        )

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
                raw = await self.llm.complete(
                    model=self.model_map["sub_b"],
                    system_prompt=sys_prompt,
                    user_prompt=user_prompt,
                    max_tokens=900,
                    json_mode=True,
                    temperature=0.1,
                    on_usage=self._usage_callback("historian"),
                )
                parsed = _extract_json_object(raw)
                if parsed is None or not _validate_hot_memory(parsed):
                    # Atomic rollback on invalid JSON
                    self.hot_memory = old_memory
                    return

                parsed["meta"]["current_turn"] = max(
                    int(parsed["meta"].get("current_turn", 0)),
                    turn_id,
                )
                parsed["meta"]["current_scenario"] = scenario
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

    async def handle_message_stream(
        self,
        user_message: str,
        mode: RunMode = "eco",
        memory_policy: MemoryPolicy = "auto",
        user_feedback: Optional[str] = None,
        plugin_prompt: Optional[str] = None,
    ) -> AsyncIterator[Dict[str, Any]]:
        await self._ensure_initialized()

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
            "detail": "正在分析任务意图与路由策略...",
        }
        prep = await self._run_preprocess(user_message, user_feedback=user_feedback)
        self.weight_engine.on_scenario_switch(prep.scenario)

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
        if mode == "eco" and prep.negative_feedback:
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
            async for chunk in self.llm.stream_complete(
                model=self.model_map["main"],
                system_prompt=sys_prompt,
                user_prompt=user_prompt,
                max_tokens=2000,
                temperature=0.25,
                on_usage=self._usage_callback("main"),
            ):
                answer_chunks.append(chunk)
                yield {"type": "token", "content": chunk}

        elif mode == "eco" and not prep.high_complexity:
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
            async for chunk in self.llm.stream_complete(
                model=self.model_map["sub_a"],
                system_prompt=sys_prompt,
                user_prompt=user_prompt,
                max_tokens=1600,
                temperature=0.3,
                on_usage=self._usage_callback("sub_a"),
            ):
                answer_chunks.append(chunk)
                yield {"type": "token", "content": chunk}

            saved_usd = _estimate_call_cost_usd(
                self.model_map["main"],
                sys_prompt + user_prompt,
                est_completion_tokens=max(120, estimate_tokens("".join(answer_chunks))),
            )
            await self.storage.log_sleep_saving(
                session_id=self.session_id,
                core_name="main",
                reason="eco_fast_path",
                estimated_saved_usd=saved_usd,
            )

        elif mode == "eco" and prep.high_complexity:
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
            skeleton = await self.llm.complete(
                model=self.model_map["main"],
                system_prompt=skel_sys,
                user_prompt=skel_user,
                max_tokens=600,
                json_mode=False,
                temperature=0.25,
                on_usage=self._usage_callback("main"),
            )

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
            async for chunk in self.llm.stream_complete(
                model=self.model_map["sub_a"],
                system_prompt=expand_sys,
                user_prompt=expand_user,
                max_tokens=2000,
                temperature=0.3,
                on_usage=self._usage_callback("sub_a"),
            ):
                answer_chunks.append(chunk)
                yield {"type": "token", "content": chunk}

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
                    answer_chunks.append(visible)
                    yield {"type": "token", "content": visible}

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
        )

        # Persist updated weights & turn meta immediately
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

        # --------------------------------------------------------------
        # Stage 6: Done event
        # --------------------------------------------------------------
        yield {
            "type": "done",
            "mode": mode,
            "route": route_label,
            "turn_id": next_turn,
            "scenario": prep.scenario,
            "memory_written": should_write_memory,
            "weight_logs": weight_logs,
            "sub_core_errors": sub_core_errors,
        }
