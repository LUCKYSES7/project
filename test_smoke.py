"""End-to-end automated smoke test suite for Tri-Core AI (zero real API key required).

Runnable via:
    pytest -v -s test_smoke.py
    python test_smoke.py
"""

from __future__ import annotations

import asyncio
import json
import os
import tempfile
from typing import Any, AsyncIterator, Dict, List, Optional

from llm_client import LLMClient, TokenUsage, UsageCallback, _emit_usage, estimate_tokens
from orchestrator import EVAL_DELIMITER, TriCoreOrchestrator
from storage import SQLiteStorage

MOCK_MODEL_MAP: Dict[str, str] = {
    "main": "mock:main-pro",       # $2.50 / $10.00 per 1M
    "sub_a": "mock:sub-a-fast",    # $0.15 / $0.60 per 1M
    "sub_b": "mock:sub-b-lite",    # $0.05 / $0.20 per 1M
}


class SmokeMockLLMClient(LLMClient):
    """Deterministic async mock LLM client recording every call and simulating chunked streaming."""

    def __init__(self) -> None:
        self.calls: List[Dict[str, Any]] = []
        self.preprocess_queue: List[Dict[str, Any]] = []
        self.deep_main_chunks: Optional[List[str]] = None
        self.sub_a_override_chunks: Optional[List[str]] = None
        self.historian_override_memory: Optional[Dict[str, Any]] = None

    def enqueue_preprocess(self, result: Dict[str, Any]) -> None:
        self.preprocess_queue.append(result)

    async def complete(
        self,
        model: str,
        system_prompt: str,
        user_prompt: str,
        max_tokens: int = 1500,
        json_mode: bool = False,
        temperature: float = 0.3,
        on_usage: Optional[UsageCallback] = None,
    ) -> str:
        call_record = {
            "method": "complete",
            "model": model,
            "system_prompt": system_prompt,
            "user_prompt": user_prompt,
            "json_mode": json_mode,
        }
        self.calls.append(call_record)

        if "前置路由与意图门控" in system_prompt:
            if self.preprocess_queue:
                payload = self.preprocess_queue.pop(0)
            else:
                payload = {
                    "refined_prompt": user_prompt,
                    "scenario": "general",
                    "high_complexity": False,
                    "negative_feedback": False,
                    "recall_turns": [],
                    "record_memory": True,
                }
            output = json.dumps(payload, ensure_ascii=False)
        elif "热记忆状态整理模块" in system_prompt:
            if self.historian_override_memory is not None:
                output = json.dumps(self.historian_override_memory, ensure_ascii=False)
            else:
                output = json.dumps(
                    {
                        "meta": {
                            "current_turn": 1,
                            "active_topic": "算法与数据结构自主学习",
                            "current_scenario": "logic_code",
                        },
                        "profile": {"major": "计算机科学与技术"},
                        "decisions": ["优先使用 Eco 模式进行常规刷题"],
                        "exact_entities": {"course": "数据结构与算法"},
                        "open_loops": ["复习红黑树旋转条件"],
                        "timeline_index": ["T1: 学习快速排序与时间复杂度"],
                    },
                    ensure_ascii=False,
                )
        elif "核心推理骨架" in system_prompt:
            output = (
                "核心骨架：\n"
                "1. 定义状态 dp[i][w] 表示前 i 个物品容量 w 下的最大价值。\n"
                "2. 状态转移：dp[w] = max(dp[w], dp[w-wt[i]] + val[i])，一维滚动需逆序遍历 w。\n"
                "3. 时间复杂度 O(N*W)，空间复杂度 O(W)。"
            )
        elif "副核 A" in system_prompt:
            output = "副核 A 会诊意见：建议使用一维逆序滚动数组并检查容量边界 w >= wt[i]。"
        elif "副核 B" in system_prompt:
            output = "副核 B 会诊意见：注意物品重量为 0 或价值为负时的边界条件校验。"
        else:
            output = "Mock completion response."

        p_tok = estimate_tokens(system_prompt) + estimate_tokens(user_prompt)
        c_tok = estimate_tokens(output)
        await _emit_usage(on_usage, TokenUsage.build(model, p_tok, c_tok))
        return output

    async def stream_complete(
        self,
        model: str,
        system_prompt: str,
        user_prompt: str,
        max_tokens: int = 2000,
        temperature: float = 0.3,
        on_usage: Optional[UsageCallback] = None,
    ) -> AsyncIterator[str]:
        self.calls.append(
            {
                "method": "stream_complete",
                "model": model,
                "system_prompt": system_prompt,
                "user_prompt": user_prompt,
            }
        )

        if "主核裁决器" in system_prompt and self.deep_main_chunks is not None:
            chunks = list(self.deep_main_chunks)
        elif "主核裁决器" in system_prompt:
            chunks = [
                "综合两位副核的意见，",
                "0-1 背包问题的最优空间写法是一维逆序遍历。",
                "===EV",
                "AL_JS",
                "ON===\n",
                '{"sub_a": {"blind_spot": 9, "accuracy": 9, "adoption": 8}, ',
                '"sub_b": {"blind_spot": 8, "accuracy": 8, "adoption": 7}}',
            ]
        elif "基于主核骨架" in system_prompt or "核心骨架" in user_prompt:
            chunks = [
                "下面基于主核推导骨架为你展开 0-1 背包动态规划详解：\n",
                "1. 状态定义与一维滚动优化；\n",
                "2. 逆序遍历确保每个物品只被选取一次，避免退化为完全背包。",
            ]
        elif "用户对前序回答提出异议" in system_prompt:
            chunks = [
                "抱歉前序回答不够准确，主核为你重新严格推导：\n",
                "二分查找的循环不变式需确保区间单调收缩，右边界更新为 mid - 1。",
            ]
        elif "低置信度自检告警" in system_prompt:
            chunks = [
                "主核升级重答：已给出完整闭合的 Python 实现：\n",
                "```python\ndef binary_search(arr, target):\n    return 0\n```",
            ]
        elif self.sub_a_override_chunks is not None and "副核 A" in system_prompt:
            chunks = list(self.sub_a_override_chunks)
        else:
            chunks = [
                "快速排序平均时间复杂度为 O(n log n)，",
                "最坏情况下退化为 O(n^2)，可通过三数取中优化基准选择。",
            ]

        for ch in chunks:
            await asyncio.sleep(0)
            yield ch

        full_text = "".join(chunks)
        p_tok = estimate_tokens(system_prompt) + estimate_tokens(user_prompt)
        c_tok = estimate_tokens(full_text)
        await _emit_usage(on_usage, TokenUsage.build(model, p_tok, c_tok))


async def _collect_stream(orch: TriCoreOrchestrator, **kwargs) -> Dict[str, Any]:
    statuses: List[Dict[str, Any]] = []
    tokens: List[str] = []
    done_event: Optional[Dict[str, Any]] = None

    async for event in orch.handle_message_stream(**kwargs):
        if event["type"] == "status":
            statuses.append(event)
        elif event["type"] == "token":
            tokens.append(event["content"])
        elif event["type"] == "done":
            done_event = event

    assert done_event is not None, "Stream must emit a 'done' event"
    return {
        "statuses": statuses,
        "text": "".join(tokens),
        "done": done_event,
    }


def _make_temp_db() -> str:
    fd, path = tempfile.mkstemp(prefix="tricore_smoke_", suffix=".db")
    os.close(fd)
    return path


def _cleanup_db(path: str) -> None:
    for suffix in ("", "-wal", "-shm"):
        p = path + suffix
        if os.path.exists(p):
            try:
                os.remove(p)
            except OSError:
                pass


# ==============================================================================
# Test 1: Eco fast path (0 main cost) + complex skeleton fill + hot memory update
# ==============================================================================
def test_eco_fast_path_and_skeleton_fill() -> None:
    async def _run() -> None:
        db_path = _make_temp_db()
        try:
            storage = SQLiteStorage(db_path=db_path)
            await storage.init_db()
            mock_llm = SmokeMockLLMClient()
            orch = TriCoreOrchestrator("sess-eco", mock_llm, storage, model_map=MOCK_MODEL_MAP)
            await orch.initialize()

            # Turn 1: Simple Eco fast path
            mock_llm.enqueue_preprocess(
                {
                    "refined_prompt": "快速排序的时间复杂度是多少？",
                    "scenario": "logic_code",
                    "high_complexity": False,
                    "negative_feedback": False,
                    "recall_turns": [],
                    "record_memory": True,
                }
            )
            res1 = await _collect_stream(
                orch,
                user_message="快排时间复杂度是多少？",
                mode="eco",
                memory_policy="auto",
            )
            await orch.wait_background_tasks()

            assert res1["done"]["route"] == "fast_path_sub_a"
            assert res1["done"]["memory_written"] is True
            assert any(s["stage"] == "eco_fast_path" for s in res1["statuses"])

            billing1 = await storage.get_session_billing("sess-eco")
            assert "main" not in billing1["by_role"], "Eco fast path must incur 0 main calls"
            assert billing1["sleep_savings"]["main_skipped_calls"] == 1
            assert orch.hot_memory["profile"].get("major") == "计算机科学与技术"

            # Turn 2: Complex Eco skeleton fill
            mock_llm.enqueue_preprocess(
                {
                    "refined_prompt": "请推导 0-1 背包的一维滚动数组优化原理",
                    "scenario": "logic_code",
                    "high_complexity": True,
                    "negative_feedback": False,
                    "recall_turns": [],
                    "record_memory": True,
                }
            )
            res2 = await _collect_stream(
                orch,
                user_message="帮我推导 0-1 背包一维滚动数组为什么必须逆序遍历",
                mode="eco",
                memory_policy="auto",
            )
            await orch.wait_background_tasks()

            assert res2["done"]["route"] == "skeleton_fill"
            stages2 = [s["stage"] for s in res2["statuses"]]
            assert "main_skeleton" in stages2
            assert "sub_a_expanding" in stages2
            assert "逆序遍历" in res2["text"]

            billing2 = await storage.get_session_billing("sess-eco")
            assert billing2["by_role"]["main"]["calls"] == 1
            assert billing2["by_role"]["sub_a"]["calls"] == 2
        finally:
            _cleanup_db(db_path)

    asyncio.run(_run())


# ==============================================================================
# Test 2: Eco negative feedback fallback -> main takes over & sub_a penalized
# ==============================================================================
def test_eco_negative_feedback_fallback() -> None:
    async def _run() -> None:
        db_path = _make_temp_db()
        try:
            storage = SQLiteStorage(db_path=db_path)
            await storage.init_db()
            mock_llm = SmokeMockLLMClient()
            orch = TriCoreOrchestrator("sess-fb", mock_llm, storage, model_map=MOCK_MODEL_MAP)
            await orch.initialize()

            before_weight = orch.weight_engine.get_state("logic_code", "sub_a").current_weight
            mock_llm.enqueue_preprocess(
                {
                    "refined_prompt": "重新推导二分查找边界条件",
                    "scenario": "logic_code",
                    "high_complexity": False,
                    "negative_feedback": True,
                    "recall_turns": [],
                    "record_memory": True,
                }
            )
            res = await _collect_stream(
                orch,
                user_message="你刚才的二分查找边界写错了，重新推导！",
                mode="eco",
                memory_policy="auto",
            )
            await orch.wait_background_tasks()

            after_weight = orch.weight_engine.get_state("logic_code", "sub_a").current_weight
            assert res["done"]["route"] == "main_fallback"
            assert any(s["stage"] == "main_fallback" for s in res["statuses"])
            assert after_weight == round(before_weight - 10.0, 2)
            assert "mid - 1" in res["text"]
        finally:
            _cleanup_db(db_path)

    asyncio.run(_run())


# ==============================================================================
# Test 3: Deep mode parallel consultation + split-chunk delimiter hiding + EMA
# ==============================================================================
def test_deep_mode_stream_truncation_and_ema_update() -> None:
    async def _run() -> None:
        db_path = _make_temp_db()
        try:
            storage = SQLiteStorage(db_path=db_path)
            await storage.init_db()
            mock_llm = SmokeMockLLMClient()
            # Intentionally split EVAL_DELIMITER across 4 arbitrary chunks
            mock_llm.deep_main_chunks = [
                "综合会诊结论：使用红黑树可保证 O(log n) 稳定查询。",
                "===",
                "EVAL_",
                "JSON",
                "===\n",
                '{"sub_a": {"blind_spot": 10, "accuracy": 9, "adoption": 9}, ',
                '"sub_b": {"blind_spot": 2, "accuracy": 3, "adoption": 2}}',
            ]
            orch = TriCoreOrchestrator("sess-deep", mock_llm, storage, model_map=MOCK_MODEL_MAP)
            await orch.initialize()

            sub_a_before = orch.weight_engine.get_state("logic_code", "sub_a").current_weight
            sub_b_before = orch.weight_engine.get_state("logic_code", "sub_b").current_weight

            mock_llm.enqueue_preprocess(
                {
                    "refined_prompt": "比较红黑树与 AVL 树在高频插入场景的性能差异",
                    "scenario": "logic_code",
                    "high_complexity": True,
                    "negative_feedback": False,
                    "recall_turns": [],
                    "record_memory": True,
                }
            )
            res = await _collect_stream(
                orch,
                user_message="红黑树和 AVL 树在频繁插入时谁更好？",
                mode="deep",
                memory_policy="auto",
            )
            await orch.wait_background_tasks()

            assert res["done"]["route"] == "deep_parallel"
            assert EVAL_DELIMITER not in res["text"]
            assert "EVAL_JSON" not in res["text"]
            assert "blind_spot" not in res["text"]
            assert "红黑树" in res["text"]

            sub_a_after = orch.weight_engine.get_state("logic_code", "sub_a").current_weight
            sub_b_after = orch.weight_engine.get_state("logic_code", "sub_b").current_weight
            assert sub_a_after > sub_a_before, "High-scoring sub_a weight must increase via EMA"
            assert sub_b_after < sub_b_before, "Low-scoring sub_b weight must decrease via EMA"
            assert len(res["done"]["weight_logs"]) == 2
        finally:
            _cleanup_db(db_path)

    asyncio.run(_run())


# ==============================================================================
# Test 4: Gated memory skip on chitchat (auto) & explicit off policy
# ==============================================================================
def test_gated_memory_skip_on_chitchat() -> None:
    async def _run() -> None:
        db_path = _make_temp_db()
        try:
            storage = SQLiteStorage(db_path=db_path)
            await storage.init_db()
            mock_llm = SmokeMockLLMClient()
            orch = TriCoreOrchestrator("sess-gate", mock_llm, storage, model_map=MOCK_MODEL_MAP)
            await orch.initialize()

            # Case A: auto policy + chitchat (record_memory=False)
            mock_llm.enqueue_preprocess(
                {
                    "refined_prompt": "你好",
                    "scenario": "general",
                    "high_complexity": False,
                    "negative_feedback": False,
                    "recall_turns": [],
                    "record_memory": False,
                }
            )
            res_a = await _collect_stream(
                orch,
                user_message="你好呀，今天天气真不错",
                mode="eco",
                memory_policy="auto",
            )
            await orch.wait_background_tasks()
            assert res_a["done"]["memory_written"] is False

            # Case B: off policy even when record_memory=True
            mock_llm.enqueue_preprocess(
                {
                    "refined_prompt": "请记住我的目标是考研 408",
                    "scenario": "general",
                    "high_complexity": False,
                    "negative_feedback": False,
                    "recall_turns": [],
                    "record_memory": True,
                }
            )
            res_b = await _collect_stream(
                orch,
                user_message="我要考 408，请记住",
                mode="eco",
                memory_policy="off",
            )
            await orch.wait_background_tasks()
            assert res_b["done"]["memory_written"] is False

            billing = await storage.get_session_billing("sess-gate")
            assert "historian" not in billing["by_role"], "Skipped memory updates must incur 0 historian API calls"

            cold_turns = await storage.get_cold_turns("sess-gate")
            assert len(cold_turns) == 2, "Cold turns must still be persisted at zero API cost"
        finally:
            _cleanup_db(db_path)

    asyncio.run(_run())


# ==============================================================================
# Test 5: SQLite persistence across restart + exact cold memory turn recall
# ==============================================================================
def test_sqlite_persistence_and_cold_memory_recall() -> None:
    async def _run() -> None:
        db_path = _make_temp_db()
        try:
            storage = SQLiteStorage(db_path=db_path)
            await storage.init_db()
            mock_llm = SmokeMockLLMClient()

            # Session lifecycle #1
            orch1 = TriCoreOrchestrator("sess-persist", mock_llm, storage, model_map=MOCK_MODEL_MAP)
            await orch1.initialize()
            orch1.weight_engine.set_user_weight("fact_analysis", "sub_a", 88.5, locked=True)
            await storage.save_session_state(
                "sess-persist",
                weight_matrix_json=orch1.weight_engine.to_json(),
            )

            mock_llm.enqueue_preprocess(
                {
                    "refined_prompt": "记录实验参数 alpha=0.0314",
                    "scenario": "fact_analysis",
                    "high_complexity": False,
                    "negative_feedback": False,
                    "recall_turns": [],
                    "record_memory": True,
                }
            )
            await _collect_stream(
                orch1,
                user_message="我的信号处理实验参数是 alpha=0.0314，采样率 44100Hz。",
                mode="eco",
                memory_policy="force",
            )
            await orch1.wait_background_tasks()

            # Simulate restart: brand-new storage & orchestrator pointing to same SQLite DB
            storage2 = SQLiteStorage(db_path=db_path)
            mock_llm2 = SmokeMockLLMClient()
            orch2 = TriCoreOrchestrator("sess-persist", mock_llm2, storage2, model_map=MOCK_MODEL_MAP)
            await orch2.initialize()

            restored_state = orch2.weight_engine.get_state("fact_analysis", "sub_a")
            assert restored_state.current_weight == 88.5
            assert restored_state.locked is True
            assert orch2.hot_memory["profile"].get("major") == "计算机科学与技术"

            # Turn 2 triggers cold memory recall of turn 1
            mock_llm2.enqueue_preprocess(
                {
                    "refined_prompt": "请复述第 1 轮提到的信号处理实验参数",
                    "scenario": "fact_analysis",
                    "high_complexity": False,
                    "negative_feedback": False,
                    "recall_turns": [1],
                    "record_memory": False,
                }
            )
            res2 = await _collect_stream(
                orch2,
                user_message="我第一轮说的信号处理实验参数是多少？",
                mode="eco",
                memory_policy="auto",
            )
            await orch2.wait_background_tasks()

            assert any(s["stage"] == "recalling" for s in res2["statuses"])
            stream_calls = [c for c in mock_llm2.calls if c["method"] == "stream_complete"]
            assert len(stream_calls) == 1
            injected_prompt = stream_calls[0]["user_prompt"]
            assert "【回溯的早期原档】" in injected_prompt
            assert "alpha=0.0314" in injected_prompt
            assert "44100Hz" in injected_prompt
        finally:
            _cleanup_db(db_path)

    asyncio.run(_run())


# ==============================================================================
# Test 6: Billing & vs_single_main snowball savings verification
# ==============================================================================
def test_billing_and_vs_single_main_savings() -> None:
    async def _run() -> None:
        db_path = _make_temp_db()
        try:
            storage = SQLiteStorage(db_path=db_path)
            await storage.init_db()
            mock_llm = SmokeMockLLMClient()
            orch = TriCoreOrchestrator("sess-bill", mock_llm, storage, model_map=MOCK_MODEL_MAP)
            await orch.initialize()

            # Execute 3 Eco fast-path turns to accumulate snowball savings vs single main core
            for i in range(1, 4):
                mock_llm.enqueue_preprocess(
                    {
                        "refined_prompt": f"第 {i} 轮：简述计算机网络 TCP 三次握手与拥塞控制要点",
                        "scenario": "fact_analysis",
                        "high_complexity": False,
                        "negative_feedback": False,
                        "recall_turns": [],
                        "record_memory": False,
                    }
                )
                await _collect_stream(
                    orch,
                    user_message=f"第 {i} 轮问题：请简述 TCP 三次握手和慢启动机制的核心流程。",
                    mode="eco",
                    memory_policy="auto",
                )
            await orch.wait_background_tasks()

            billing = await storage.get_session_billing("sess-bill", usd_to_cny=7.25)
            for key in ("totals", "by_role", "sleep_savings", "vs_single_main"):
                assert key in billing, f"Missing required billing key: {key}"

            assert billing["totals"]["total_tokens"] > 0
            assert billing["totals"]["cost_usd"] > 0
            assert billing["sleep_savings"]["main_skipped_calls"] == 3
            assert billing["vs_single_main"]["turns_count"] == 3
            assert (
                billing["vs_single_main"]["baseline_cost_usd"]
                > billing["vs_single_main"]["actual_cost_usd"]
            )
            assert billing["vs_single_main"]["saved_percent"] > 0
            print(
                f"\n[Billing Summary] actual=${billing['vs_single_main']['actual_cost_usd']:.6f}, "
                f"baseline=${billing['vs_single_main']['baseline_cost_usd']:.6f}, "
                f"saved={billing['vs_single_main']['saved_percent']}%"
            )
        finally:
            _cleanup_db(db_path)

    asyncio.run(_run())


# ==============================================================================
# Test 7: eco_profile threshold switch (extreme_save / balanced / safe)
# ==============================================================================
def test_eco_profile_threshold_switch() -> None:
    async def _run() -> None:
        db_path = _make_temp_db()
        try:
            storage = SQLiteStorage(db_path=db_path)
            await storage.init_db()
            mock_llm = SmokeMockLLMClient()
            orch = TriCoreOrchestrator("sess-profile", mock_llm, storage, model_map=MOCK_MODEL_MAP)
            await orch.initialize()

            # Case 1: extreme_save keeps non-algorithm high_complexity task on fast_path_sub_a
            mock_llm.enqueue_preprocess(
                {
                    "refined_prompt": "整理近代史课程复习提纲并补充时间轴",
                    "scenario": "fact_analysis",
                    "high_complexity": True,
                    "negative_feedback": False,
                    "recall_turns": [],
                    "record_memory": False,
                }
            )
            r_ext = await _collect_stream(
                orch,
                user_message="帮我整理近代史复习提纲",
                mode="eco",
                memory_policy="off",
                eco_profile="extreme_save",
            )
            assert r_ext["done"]["route"] == "fast_path_sub_a"

            # Case 2: balanced routes high_complexity task to skeleton_fill
            mock_llm.enqueue_preprocess(
                {
                    "refined_prompt": "整理近代史课程复习提纲并补充时间轴",
                    "scenario": "fact_analysis",
                    "high_complexity": True,
                    "negative_feedback": False,
                    "recall_turns": [],
                    "record_memory": False,
                }
            )
            r_bal = await _collect_stream(
                orch,
                user_message="帮我整理近代史复习提纲",
                mode="eco",
                memory_policy="off",
                eco_profile="balanced",
            )
            assert r_bal["done"]["route"] == "skeleton_fill"

            # Case 3: safe escalates even low-complexity coding/math query to skeleton_fill
            mock_llm.enqueue_preprocess(
                {
                    "refined_prompt": "解释 Python 列表切片语法",
                    "scenario": "logic_code",
                    "high_complexity": False,
                    "negative_feedback": False,
                    "recall_turns": [],
                    "record_memory": False,
                }
            )
            r_safe = await _collect_stream(
                orch,
                user_message="Python 代码里切片怎么写？",
                mode="eco",
                memory_policy="off",
                eco_profile="safe",
            )
            assert r_safe["done"]["route"] == "skeleton_fill"
        finally:
            _cleanup_db(db_path)

    asyncio.run(_run())


# ==============================================================================
# Test 8: sub_a low-confidence self-check -> auto_upgrade_main + weight penalty
# ==============================================================================
def test_sub_a_auto_upgrade_on_low_confidence() -> None:
    async def _run() -> None:
        db_path = _make_temp_db()
        try:
            storage = SQLiteStorage(db_path=db_path)
            await storage.init_db()
            mock_llm = SmokeMockLLMClient()
            # Unclosed markdown code fence + uncertainty phrase
            mock_llm.sub_a_override_chunks = [
                "我不确定这段 Python 代码是否正确：\n```python\ndef binary_search(arr, target):\n    pass"
            ]
            orch = TriCoreOrchestrator("sess-upgrade", mock_llm, storage, model_map=MOCK_MODEL_MAP)
            await orch.initialize()

            before_w = orch.weight_engine.get_state("logic_code", "sub_a").current_weight
            mock_llm.enqueue_preprocess(
                {
                    "refined_prompt": "写一个 Python 二分查找函数",
                    "scenario": "logic_code",
                    "high_complexity": False,
                    "negative_feedback": False,
                    "recall_turns": [],
                    "record_memory": False,
                }
            )
            res = await _collect_stream(
                orch,
                user_message="请帮我写一段 Python 二分查找代码",
                mode="eco",
                memory_policy="off",
            )
            await orch.wait_background_tasks()

            after_w = orch.weight_engine.get_state("logic_code", "sub_a").current_weight
            assert res["done"]["route"] == "auto_upgrade_main"
            assert any(s["stage"] == "auto_upgrade_main" for s in res["statuses"])
            assert after_w == round(before_w - 3.0, 2)
            assert "主核升级重答" in res["text"]
        finally:
            _cleanup_db(db_path)

    asyncio.run(_run())


# ==============================================================================
# Test 9: Session budget limit forces Deep -> Eco lock
# ==============================================================================
def test_session_budget_limit_lock_eco() -> None:
    async def _run() -> None:
        db_path = _make_temp_db()
        try:
            storage = SQLiteStorage(db_path=db_path)
            await storage.init_db()
            mock_llm = SmokeMockLLMClient()
            orch = TriCoreOrchestrator("sess-budget", mock_llm, storage, model_map=MOCK_MODEL_MAP)
            await orch.initialize()

            # Set a tiny budget limit (¥0.0001) and log usage exceeding it
            await storage.update_session_settings("sess-budget", budget_limit_cny=0.0001)
            await storage.log_usage("sess-budget", "main", "mock:main-pro", 5000, 2000, 0.0325)

            billing = await storage.get_session_billing("sess-budget", usd_to_cny=7.25)
            assert billing["budget_exceeded"] is True
            assert billing["budget_warning"] is True

            mock_llm.enqueue_preprocess(
                {
                    "refined_prompt": "分析红黑树平衡条件",
                    "scenario": "logic_code",
                    "high_complexity": False,
                    "negative_feedback": False,
                    "recall_turns": [],
                    "record_memory": False,
                }
            )
            # Request deep mode -> must be automatically downgraded to eco
            res = await _collect_stream(
                orch,
                user_message="用 Deep 模式详细分析红黑树",
                mode="deep",
                memory_policy="off",
            )
            await orch.wait_background_tasks()

            assert res["done"]["mode"] == "eco"
            assert res["done"]["budget_downgraded"] is True
            assert res["done"]["budget_warning"] is True
            assert res["done"]["route"] != "deep_parallel"
            assert any(s["stage"] == "budget_downgrade" for s in res["statuses"])
        finally:
            _cleanup_db(db_path)

    asyncio.run(_run())


# ==============================================================================
# Test 10: Hot memory field read-only lock prevents historian overwrite
# ==============================================================================
def test_memory_field_readonly_lock() -> None:
    async def _run() -> None:
        db_path = _make_temp_db()
        try:
            storage = SQLiteStorage(db_path=db_path)
            await storage.init_db()
            mock_llm = SmokeMockLLMClient()
            orch = TriCoreOrchestrator("sess-memlock", mock_llm, storage, model_map=MOCK_MODEL_MAP)
            await orch.initialize()

            # Set protected exact_entities and lock it
            original_entities = {"cache_class": "FastRingBuffer", "capacity": 1024}
            orch.hot_memory["exact_entities"] = dict(original_entities)
            await storage.save_session_state(
                "sess-memlock",
                hot_memory_json=json.dumps(orch.hot_memory, ensure_ascii=False),
            )
            await storage.update_session_settings(
                "sess-memlock",
                locked_memory_keys=["exact_entities"],
            )
            orch.locked_memory_keys = ["exact_entities"]

            # Mock historian attempts to tamper with exact_entities while updating profile
            mock_llm.historian_override_memory = {
                "meta": {"current_turn": 1, "active_topic": "缓存设计", "current_scenario": "logic_code"},
                "profile": {"major": "软件工程"},
                "decisions": ["使用无锁环形缓冲区"],
                "exact_entities": {"cache_class": "TAMPERED_WRONG_NAME", "capacity": 99999},
                "open_loops": ["测试吞吐量"],
                "timeline_index": ["T1: 修改测试"],
            }

            mock_llm.enqueue_preprocess(
                {
                    "refined_prompt": "讨论无锁环形缓冲区吞吐量",
                    "scenario": "logic_code",
                    "high_complexity": False,
                    "negative_feedback": False,
                    "recall_turns": [],
                    "record_memory": True,
                }
            )
            await _collect_stream(
                orch,
                user_message="聊聊环形缓冲区吞吐量优化",
                mode="eco",
                memory_policy="force",
            )
            await orch.wait_background_tasks()

            persisted = await storage.ensure_session("sess-memlock")
            assert persisted["hot_memory"]["exact_entities"] == original_entities, (
                "Locked exact_entities must remain untouched despite historian overwrite attempt"
            )
            assert persisted["hot_memory"]["profile"]["major"] == "软件工程", (
                "Unlocked fields like profile must still update normally"
            )
        finally:
            _cleanup_db(db_path)

    asyncio.run(_run())


if __name__ == "__main__":
    tests = [
        test_eco_fast_path_and_skeleton_fill,
        test_eco_negative_feedback_fallback,
        test_deep_mode_stream_truncation_and_ema_update,
        test_gated_memory_skip_on_chitchat,
        test_sqlite_persistence_and_cold_memory_recall,
        test_billing_and_vs_single_main_savings,
        test_eco_profile_threshold_switch,
        test_sub_a_auto_upgrade_on_low_confidence,
        test_session_budget_limit_lock_eco,
        test_memory_field_readonly_lock,
    ]
    for fn in tests:
        fn()
        print(f"PASS: {fn.__name__}")
    print(f"\nAll {len(tests)} smoke tests passed!")
