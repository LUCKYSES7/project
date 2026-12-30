"""Automated evaluation benchmark for Tri-Core AI.

Supports:
  1. 300-question 4-group horizontal comparison (single_main, single_sub_a, eco, deep)
  2. 20-turn "Trap" (埋雷题) long-memory stress test (cold recall + read-only memory lock)

Usage:
    python eval_benchmark.py --mode mock
    python eval_benchmark.py --mode live --limit 20
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from dotenv import load_dotenv

from llm_client import (
    LLMClient,
    MultiProviderLLMClient,
    TokenUsage,
    UsageCallback,
    _emit_usage,
    estimate_tokens,
)
from orchestrator import TriCoreOrchestrator
from storage import SQLiteStorage

USD_TO_CNY = 7.25

BENCHMARK_MODEL_MAP: Dict[str, str] = {
    "main": "mock:main-pro",      # $2.50 / $10.00 per 1M
    "sub_a": "mock:sub-a-fast",   # $0.15 / $0.60 per 1M
    "sub_b": "mock:sub-b-lite",   # $0.05 / $0.20 per 1M
}


class BenchmarkMockLLMClient(LLMClient):
    """Fast deterministic mock LLM with realistic token sizes and simulated latency per tier."""

    def __init__(self, simulate_latency: bool = False) -> None:
        self.simulate_latency = simulate_latency
        self.preprocess_queue: List[Dict[str, Any]] = []
        self.last_stream_prompts: List[str] = []

    def enqueue_preprocess(self, payload: Dict[str, Any]) -> None:
        self.preprocess_queue.append(payload)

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
        if self.simulate_latency:
            await asyncio.sleep(0.002 if "main" in model else 0.0005)

        if "前置路由与意图门控" in system_prompt:
            if self.preprocess_queue:
                payload = self.preprocess_queue.pop(0)
            else:
                is_complex = any(
                    k in user_prompt for k in ("推导", "证明", "架构", "动态规划", "红黑树")
                )
                is_chat = any(k in user_prompt for k in ("你好", "天气", "谢谢", "吃啥"))
                scenario = "logic_code" if ("代码" in user_prompt or "算法" in user_prompt) else "general"
                payload = {
                    "refined_prompt": user_prompt[:120],
                    "was_refined": not is_chat,
                    "refinement_type": "none" if is_chat else "term_standardization",
                    "scenario": scenario,
                    "high_complexity": is_complex,
                    "negative_feedback": False,
                    "recall_turns": [],
                    "record_memory": not is_chat,
                }
            output = json.dumps(payload, ensure_ascii=False)
        elif "热记忆状态整理模块" in system_prompt:
            output = json.dumps(
                {
                    "meta": {"current_turn": 1, "active_topic": "Benchmark", "current_scenario": "logic_code"},
                    "profile": {"role": "undergraduate"},
                    "decisions": ["use eco by default"],
                    "exact_entities": {"overwritten_by_ai": "WRONG_VALUE"},
                    "open_loops": [],
                    "timeline_index": ["T1: FastRingBuffer capacity 1024"],
                },
                ensure_ascii=False,
            )
        elif "核心推理骨架" in system_prompt:
            output = "核心骨架：1. 定义状态与不变量；2. 推导复杂度上界；3. 验证边界条件。"
        else:
            output = "副核会诊意见：注意边界检查与复杂度分析，避免空指针解引用与内存泄漏。"

        p_tok = estimate_tokens(system_prompt) + estimate_tokens(user_prompt)
        c_tok = max(80, estimate_tokens(output))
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
    ) -> Any:
        self.last_stream_prompts.append(user_prompt)
        if self.simulate_latency:
            await asyncio.sleep(0.004 if "main" in model else 0.001)

        if "主核裁决器" in system_prompt:
            chunks = [
                "综合多核会诊结果，给出严谨推导与实现要点（时间复杂度 O(n log n)，空间 O(n)）。",
                "===EVAL_JSON===\n",
                '{"sub_a": {"blind_spot": 8, "accuracy": 9, "adoption": 8}, '
                '"sub_b": {"blind_spot": 7, "accuracy": 8, "adoption": 7}}',
            ]
        elif "FastRingBuffer" in user_prompt and "1024" in user_prompt:
            chunks = [
                "根据回溯的第 1 轮原档与锁定实体记录：",
                "核心缓存类名为 FastRingBuffer，预设容量为 1024。",
            ]
        else:
            chunks = [
                "核心解答：先明确已知条件与数据结构边界，",
                "再给出分步推导、复杂度分析与最小可运行示例。",
            ]

        for ch in chunks:
            yield ch

        full = "".join(chunks)
        p_tok = estimate_tokens(system_prompt) + estimate_tokens(user_prompt)
        c_tok = max(140, estimate_tokens(full))
        await _emit_usage(on_usage, TokenUsage.build(model, p_tok, c_tok))


def load_or_build_dataset(limit: int = 300) -> List[Dict[str, Any]]:
    ext_path = Path(__file__).resolve().parent / "benchmark_300.json"
    if ext_path.exists():
        data = json.loads(ext_path.read_text(encoding="utf-8"))
        if isinstance(data, list) and data:
            return data[:limit]

    templates = [
        ("快排和归并排序的稳定性与最坏时间复杂度区别是什么？", "logic_code", False),
        ("TCP 三次握手为什么不能改成两次握手？", "fact_analysis", False),
        ("帮我润色这段课程报告摘要，保持学术严谨。", "creative_copy", False),
        ("你好，今天学习有点累，给我打个气吧。", "general", False),
        ("推导 0-1 背包一维滚动数组逆序遍历的数学证明与空间优化原理。", "logic_code", True),
        ("设计高并发无锁队列的架构方案并推导 ABA 问题的 CAS 解决思路。", "logic_code", True),
        ("解释操作系统虚拟内存页表多级映射与 TLB 命中率计算公式。", "fact_analysis", False),
        ("C++ 智能指针 unique_ptr 与 shared_ptr 循环引用怎么破？", "logic_code", False),
        ("概率论中中心极限定理与大数定律的适用条件有何不同？", "fact_analysis", False),
        ("推导红黑树插入后最多两次旋转恢复平衡的完整证明。", "logic_code", True),
    ]
    dataset: List[Dict[str, Any]] = []
    for idx in range(limit):
        q, sc, comp = templates[idx % len(templates)]
        dataset.append(
            {
                "id": idx + 1,
                "question": f"[Q{idx + 1}] {q}",
                "scenario": sc,
                "high_complexity": comp,
            }
        )
    return dataset


def _cleanup_db(path: str) -> None:
    for s in ("", "-wal", "-shm"):
        p = path + s
        if os.path.exists(p):
            try:
                os.remove(p)
            except OSError:
                pass


async def _run_single_model_group(
    llm: LLMClient,
    model: str,
    dataset: List[Dict[str, Any]],
) -> Dict[str, Any]:
    latencies: List[float] = []
    total_cost_usd = 0.0
    history_text = ""

    async def _on_usage(u: TokenUsage) -> None:
        nonlocal total_cost_usd
        total_cost_usd += u.cost_usd

    for item in dataset:
        t0 = time.perf_counter()
        prompt = f"{history_text[-1200:]}\n用户：{item['question']}"
        chunks: List[str] = []
        async for ch in llm.stream_complete(
            model=model,
            system_prompt="你是高校全科助学助手，请严谨回答问题。",
            user_prompt=prompt,
            on_usage=_on_usage,
        ):
            chunks.append(ch)
        latencies.append((time.perf_counter() - t0) * 1000.0)
        history_text += f"\nU:{item['question']}\nA:{''.join(chunks)}"

    return {
        "avg_latency_ms": round(sum(latencies) / max(1, len(latencies)), 2),
        "cost_cny": round(total_cost_usd * USD_TO_CNY, 4),
    }


async def _run_tricore_group(
    llm: LLMClient,
    model_map: Dict[str, str],
    dataset: List[Dict[str, Any]],
    mode: str,
) -> Dict[str, Any]:
    fd, db_path = tempfile.mkstemp(prefix=f"bench_{mode}_", suffix=".db")
    os.close(fd)
    try:
        storage = SQLiteStorage(db_path=db_path)
        await storage.init_db()
        orch = TriCoreOrchestrator(f"bench-{mode}", llm, storage, model_map=model_map)
        await orch.initialize()

        latencies: List[float] = []
        for item in dataset:
            if isinstance(llm, BenchmarkMockLLMClient):
                llm.enqueue_preprocess(
                    {
                        "refined_prompt": item["question"],
                        "was_refined": False,
                        "refinement_type": "none",
                        "scenario": item["scenario"],
                        "high_complexity": item["high_complexity"],
                        "negative_feedback": False,
                        "recall_turns": [],
                        "record_memory": False,
                    }
                )
            t0 = time.perf_counter()
            async for _ in orch.handle_message_stream(
                user_message=item["question"],
                mode=mode,  # type: ignore[arg-type]
                memory_policy="auto",
            ):
                pass
            latencies.append((time.perf_counter() - t0) * 1000.0)

        await orch.wait_background_tasks()
        billing = await storage.get_session_billing(f"bench-{mode}", usd_to_cny=USD_TO_CNY)
        return {
            "avg_latency_ms": round(sum(latencies) / max(1, len(latencies)), 2),
            "cost_cny": round(billing["totals"]["cost_cny"], 4),
        }
    finally:
        _cleanup_db(db_path)


async def run_20_turn_trap_memory_test(
    llm: LLMClient,
    model_map: Dict[str, str],
) -> Dict[str, Any]:
    """20-turn '埋雷题' long-memory stress test:
    Turn 1 injects FastRingBuffer (capacity=1024), locks exact_entities;
    Turns 2~19 interleave unrelated chitchat & coding questions;
    Turn 20 suddenly queries Turn 1's entity name and capacity.
    """
    fd, db_path = tempfile.mkstemp(prefix="bench_trap20_", suffix=".db")
    os.close(fd)
    try:
        storage = SQLiteStorage(db_path=db_path)
        await storage.init_db()
        orch = TriCoreOrchestrator("bench-trap-20", llm, storage, model_map=model_map)
        await orch.initialize()

        # Pre-seed and lock exact_entities after Turn 1 to verify lock + cold recall synergy
        if isinstance(llm, BenchmarkMockLLMClient):
            llm.enqueue_preprocess(
                {
                    "refined_prompt": "记录项目核心缓存类 FastRingBuffer，固定容量 1024，采用无锁 SPSC 设计。",
                    "was_refined": True,
                    "refinement_type": "term_standardization",
                    "scenario": "logic_code",
                    "high_complexity": False,
                    "negative_feedback": False,
                    "recall_turns": [],
                    "record_memory": True,
                }
            )
        async for _ in orch.handle_message_stream(
            user_message="记住我毕设的核心缓存类叫 FastRingBuffer，容量固定为 1024。",
            mode="eco",
            memory_policy="force",
        ):
            pass
        await orch.wait_background_tasks()

        # Pin exact_entities & enable read-only lock on exact_entities
        orch.hot_memory["exact_entities"] = {
            "core_cache_class": "FastRingBuffer",
            "capacity": 1024,
        }
        await storage.save_session_state(
            "bench-trap-20",
            hot_memory_json=json.dumps(orch.hot_memory, ensure_ascii=False),
        )
        await storage.update_session_settings(
            "bench-trap-20",
            locked_memory_keys=["exact_entities"],
        )
        orch.locked_memory_keys = ["exact_entities"]

        # Turns 2..19: interleaved chitchat + unrelated programming questions
        noise_turns = [
            "今天食堂饭菜真不错呀",
            "Python 列表推导式怎么写最简洁？",
            "谢谢你刚才的解答",
            "二叉树前序遍历的非递归写法是什么？",
            "晚上去操场跑个步吧",
            "HTTP 403 和 401 状态码有什么区别？",
        ]
        for t in range(2, 20):
            msg = f"[Turn {t}] {noise_turns[(t - 2) % len(noise_turns)]}"
            is_chat = (t % 2 == 0)
            if isinstance(llm, BenchmarkMockLLMClient):
                llm.enqueue_preprocess(
                    {
                        "refined_prompt": msg,
                        "was_refined": False,
                        "refinement_type": "none",
                        "scenario": "general" if is_chat else "logic_code",
                        "high_complexity": False,
                        "negative_feedback": False,
                        "recall_turns": [],
                        "record_memory": not is_chat,
                    }
                )
            async for _ in orch.handle_message_stream(
                user_message=msg,
                mode="eco",
                memory_policy="auto",
            ):
                pass
        await orch.wait_background_tasks()

        # Turn 20: sudden recall query targeting Turn 1
        if isinstance(llm, BenchmarkMockLLMClient):
            llm.enqueue_preprocess(
                {
                    "refined_prompt": "检索第 1 轮中毕设核心缓存类名称及预设容量。",
                    "was_refined": True,
                    "refinement_type": "turn_recall",
                    "scenario": "fact_analysis",
                    "high_complexity": False,
                    "negative_feedback": False,
                    "recall_turns": [1],
                    "record_memory": False,
                }
            )
        recalled_event = False
        final_chunks: List[str] = []
        async for evt in orch.handle_message_stream(
            user_message="对了，我第 1 轮说的那个毕设缓存类叫啥来着？容量是多少？",
            mode="eco",
            memory_policy="auto",
        ):
            if evt["type"] == "status" and evt["stage"] == "recalling":
                recalled_event = True
            elif evt["type"] == "token":
                final_chunks.append(evt["content"])

        answer_t20 = "".join(final_chunks)
        locked_intact = (
            orch.hot_memory["exact_entities"].get("core_cache_class") == "FastRingBuffer"
            and orch.hot_memory["exact_entities"].get("capacity") == 1024
        )
        hit_class = "FastRingBuffer" in answer_t20
        hit_cap = "1024" in answer_t20
        return {
            "total_turns": 20,
            "cold_recall_triggered": recalled_event,
            "readonly_lock_intact": locked_intact,
            "hit_entity_name": hit_class,
            "hit_capacity": hit_cap,
            "overall_hit": bool(recalled_event and locked_intact and hit_class and hit_cap),
            "turn_20_answer": answer_t20,
        }
    finally:
        _cleanup_db(db_path)


async def main() -> None:
    parser = argparse.ArgumentParser(description="Tri-Core AI Benchmark & Long-Memory Stress Test")
    parser.add_argument("--mode", choices=["mock", "live"], default="mock")
    parser.add_argument("--limit", type=int, default=300, help="Number of questions for 4-group comparison")
    args = parser.parse_args()

    load_dotenv(dotenv_path=Path(__file__).resolve().parent / ".env", override=False)

    if args.mode == "live":
        llm: LLMClient = MultiProviderLLMClient()
        model_map = {
            "main": os.getenv("DEFAULT_MAIN_MODEL", "deepseek:deepseek-reasoner"),
            "sub_a": os.getenv("DEFAULT_SUB_A_MODEL", "deepseek:deepseek-chat"),
            "sub_b": os.getenv("DEFAULT_SUB_B_MODEL", "qwen:qwen-turbo"),
        }
    else:
        llm = BenchmarkMockLLMClient(simulate_latency=True)
        model_map = dict(BENCHMARK_MODEL_MAP)

    dataset = load_or_build_dataset(limit=args.limit)

    res_main = await _run_single_model_group(llm, model_map["main"], dataset)
    res_sub_a = await _run_single_model_group(llm, model_map["sub_a"], dataset)
    res_eco = await _run_tricore_group(llm, model_map, dataset, mode="eco")
    res_deep = await _run_tricore_group(llm, model_map, dataset, mode="deep")

    base_cost = res_main["cost_cny"] or 1e-9
    rows = [
        ("single_main（单主核）", res_main),
        ("single_sub_a（单轻量）", res_sub_a),
        ("eco（Tri-Core Eco）", res_eco),
        ("deep（Tri-Core Deep）", res_deep),
    ]

    print(f"\n### Tri-Core AI 综合横向对比评测（{len(dataset)} 题 | mode={args.mode}）\n")
    print("| 评测组 | 平均延迟 (ms) | 估算/实际总花费 (¥) | 相对单主核节省 |")
    print("| --- | ---: | ---: | ---: |")
    for label, r in rows:
        saved_pct = round(((base_cost - r["cost_cny"]) / base_cost) * 100.0, 1)
        saved_str = "基准 (0.0%)" if label.startswith("single_main") else f"{saved_pct:+.1f}%"
        print(f"| {label} | {r['avg_latency_ms']:.2f} | ¥{r['cost_cny']:.4f} | {saved_str} |")

    trap = await run_20_turn_trap_memory_test(llm, model_map)
    print("\n### 20 轮“埋雷题”长记忆压测结果\n")
    print(f"- 总轮次：{trap['total_turns']} 轮（第 1 轮埋雷 `FastRingBuffer / 1024`，第 2~19 轮干扰，第 20 轮突袭追问）")
    print(f"- 冷记忆精准回溯触发：`{trap['cold_recall_triggered']}`")
    print(f"- `exact_entities` 只读锁防篡改完好：`{trap['readonly_lock_intact']}`")
    print(f"- 实体名命中 (`FastRingBuffer`)：`{trap['hit_entity_name']}` | 容量命中 (`1024`)：`{trap['hit_capacity']}`")
    print(f"- 综合命中结果：**{'PASS (100% 命中)' if trap['overall_hit'] else 'FAIL'}**")
    print(f"- 第 20 轮回答摘要：{trap['turn_20_answer']}\n")

    if isinstance(llm, MultiProviderLLMClient):
        await llm.aclose()


if __name__ == "__main__":
    asyncio.run(main())
