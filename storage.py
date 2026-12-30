"""SQLite3 WAL persistence layer (5 tables) and single-main snowball cost comparison."""

from __future__ import annotations

import asyncio
import json
import os
import sqlite3
import uuid
from typing import Any, Dict, List, Optional, Tuple

from llm_client import estimate_tokens, get_model_pricing
from weight_engine import WeightEngine

DEFAULT_MODEL_MAP: Dict[str, str] = {
    "main": os.getenv("DEFAULT_MAIN_MODEL", "deepseek:deepseek-reasoner"),
    "sub_a": os.getenv("DEFAULT_SUB_A_MODEL", "deepseek:deepseek-chat"),
    "sub_b": os.getenv("DEFAULT_SUB_B_MODEL", "qwen:qwen-turbo"),
}

_UNSET = object()

DEFAULT_MEMORY_TEMPLATE: Dict[str, Any] = {
    "meta": {
        "current_turn": 0,
        "active_topic": "",
        "current_scenario": "general",
    },
    "profile": {},
    "decisions": [],
    "exact_entities": {},
    "open_loops": [],
    "timeline_index": [],
}

BUILTIN_PLUGINS: List[Dict[str, str]] = [
    {
        "plugin_id": "builtin-cpp-debug",
        "name": "C++ 代码诊断",
        "command": "/cpp-debug",
        "description": "定位 C/C++ 编译错误、内存越界与未定义行为，并给出最小修复方案。",
        "system_prompt": (
            "你是高校计算机课程 C/C++ 助教。请优先定位代码中的语法错误、指针/内存风险与边界条件，"
            "按【问题定位】【原理解析】【修复建议】三段结构清晰作答。"
        ),
        "default_mode": "deep",
    },
    {
        "plugin_id": "builtin-paper-polish",
        "name": "学术论文润色",
        "command": "/paper-polish",
        "description": "针对中英文课程报告与学术论文段落进行严谨性、逻辑连贯性与术语润色。",
        "system_prompt": (
            "你是学术写作审稿专家。请在不改变原意与实验数据的前提下，提升段落的学术表达规范性、"
            "逻辑衔接与精炼度，并列出关键修改说明。"
        ),
        "default_mode": "eco",
    },
    {
        "plugin_id": "builtin-math-step",
        "name": "数学分步推导",
        "command": "/math-step",
        "description": "针对高数、线代、概率论与离散数学题目提供严谨的分步推导与易错点提示。",
        "system_prompt": (
            "你是大学数学助教。请先明确已知条件与求解目标，再逐步展示推导依据与公式变形，"
            "最后总结常见易错点与验算方法。"
        ),
        "default_mode": "deep",
    },
]


def _default_model_map_from_env() -> Dict[str, Any]:
    return {
        "main": os.getenv("DEFAULT_MAIN_MODEL", DEFAULT_MODEL_MAP["main"]),
        "sub_a": os.getenv("DEFAULT_SUB_A_MODEL", DEFAULT_MODEL_MAP["sub_a"]),
        "sub_b": os.getenv("DEFAULT_SUB_B_MODEL", DEFAULT_MODEL_MAP["sub_b"]),
        "eco_profile": "balanced",
        "budget_limit_cny": None,
        "locked_memory_keys": [],
    }


def _normalize_session_config(raw: Dict[str, Any]) -> Dict[str, Any]:
    defaults = _default_model_map_from_env()
    merged = dict(defaults)
    if isinstance(raw, dict):
        merged.update(raw)
    if merged.get("eco_profile") not in ("extreme_save", "balanced", "safe"):
        merged["eco_profile"] = "balanced"
    bl = merged.get("budget_limit_cny")
    if bl is not None:
        try:
            merged["budget_limit_cny"] = float(bl)
        except (TypeError, ValueError):
            merged["budget_limit_cny"] = None
    locks = merged.get("locked_memory_keys")
    if not isinstance(locks, list):
        merged["locked_memory_keys"] = []
    else:
        merged["locked_memory_keys"] = [str(k) for k in locks]
    return merged


class SQLiteStorage:
    """Async SQLite3 storage wrapper using WAL mode and asyncio.to_thread."""

    def __init__(self, db_path: str = "tricore_ai.db") -> None:
        self.db_path = db_path

    def _connect(self) -> sqlite3.Connection:
        parent = os.path.dirname(os.path.abspath(self.db_path))
        if parent and not os.path.exists(parent):
            os.makedirs(parent, exist_ok=True)
        conn = sqlite3.connect(self.db_path, timeout=30.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA foreign_keys=ON;")
        return conn

    # ------------------------------------------------------------------
    # Schema initialization & built-in plugin seeding
    # ------------------------------------------------------------------

    def _init_db_sync(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS sessions (
                    session_id TEXT PRIMARY KEY,
                    weight_matrix_json TEXT NOT NULL,
                    hot_memory_json TEXT NOT NULL,
                    model_map_json TEXT NOT NULL,
                    sort_order INTEGER NOT NULL DEFAULT 0,
                    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                );

                CREATE TABLE IF NOT EXISTS cold_turns (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL REFERENCES sessions(session_id) ON DELETE CASCADE,
                    turn_id INTEGER NOT NULL,
                    scenario TEXT NOT NULL,
                    user_message TEXT NOT NULL,
                    refined_prompt TEXT NOT NULL DEFAULT '',
                    main_answer TEXT NOT NULL,
                    route TEXT NOT NULL,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    UNIQUE(session_id, turn_id)
                );

                CREATE TABLE IF NOT EXISTS usage_logs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL REFERENCES sessions(session_id) ON DELETE CASCADE,
                    role TEXT NOT NULL,
                    model TEXT NOT NULL,
                    prompt_tokens INTEGER NOT NULL,
                    completion_tokens INTEGER NOT NULL,
                    cost_usd REAL NOT NULL,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                );

                CREATE TABLE IF NOT EXISTS sleep_savings (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL REFERENCES sessions(session_id) ON DELETE CASCADE,
                    core_name TEXT NOT NULL,
                    reason TEXT NOT NULL,
                    estimated_saved_usd REAL NOT NULL,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                );

                CREATE TABLE IF NOT EXISTS plugins (
                    plugin_id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    command TEXT NOT NULL UNIQUE,
                    description TEXT NOT NULL,
                    system_prompt TEXT NOT NULL,
                    default_mode TEXT NOT NULL DEFAULT 'eco',
                    enabled INTEGER NOT NULL DEFAULT 1,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                );
                """
            )
            # Safe schema migrations for existing DBs
            cols = {
                r["name"]
                for r in conn.execute("PRAGMA table_info(cold_turns)").fetchall()
            }
            if "refined_prompt" not in cols:
                conn.execute(
                    "ALTER TABLE cold_turns ADD COLUMN refined_prompt TEXT NOT NULL DEFAULT ''"
                )
            sess_cols = {
                r["name"]
                for r in conn.execute("PRAGMA table_info(sessions)").fetchall()
            }
            if "sort_order" not in sess_cols:
                conn.execute(
                    "ALTER TABLE sessions ADD COLUMN sort_order INTEGER NOT NULL DEFAULT 0"
                )
            conn.commit()

    async def init_db(self) -> None:
        await asyncio.to_thread(self._init_db_sync)

    def _seed_builtin_plugins_sync(self) -> None:
        with self._connect() as conn:
            for item in BUILTIN_PLUGINS:
                conn.execute(
                    """
                    INSERT OR IGNORE INTO plugins
                    (plugin_id, name, command, description, system_prompt, default_mode, enabled)
                    VALUES (?, ?, ?, ?, ?, ?, 1)
                    """,
                    (
                        item["plugin_id"],
                        item["name"],
                        item["command"],
                        item["description"],
                        item["system_prompt"],
                        item["default_mode"],
                    ),
                )
            conn.commit()

    async def seed_builtin_plugins(self) -> None:
        await asyncio.to_thread(self._seed_builtin_plugins_sync)

    # ------------------------------------------------------------------
    # Sessions
    # ------------------------------------------------------------------

    def _ensure_session_sync(
        self,
        session_id: str,
        model_map: Optional[Dict[str, str]] = None,
    ) -> Dict[str, Any]:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM sessions WHERE session_id = ?",
                (session_id,),
            ).fetchone()
            if row is not None:
                return {
                    "session_id": row["session_id"],
                    "weight_matrix": json.loads(row["weight_matrix_json"]),
                    "hot_memory": json.loads(row["hot_memory_json"]),
                    "model_map": _normalize_session_config(json.loads(row["model_map_json"])),
                    "updated_at": row["updated_at"],
                }

            weights = WeightEngine().to_dict()
            memory = json.loads(json.dumps(DEFAULT_MEMORY_TEMPLATE))
            mmap = _normalize_session_config(dict(model_map) if model_map else _default_model_map_from_env())
            conn.execute(
                """
                INSERT INTO sessions (session_id, weight_matrix_json, hot_memory_json, model_map_json)
                VALUES (?, ?, ?, ?)
                """,
                (
                    session_id,
                    json.dumps(weights, ensure_ascii=False),
                    json.dumps(memory, ensure_ascii=False),
                    json.dumps(mmap, ensure_ascii=False),
                ),
            )
            conn.commit()
            return {
                "session_id": session_id,
                "weight_matrix": weights,
                "hot_memory": memory,
                "model_map": mmap,
                "updated_at": None,
            }

    async def ensure_session(
        self,
        session_id: str,
        model_map: Optional[Dict[str, str]] = None,
    ) -> Dict[str, Any]:
        return await asyncio.to_thread(self._ensure_session_sync, session_id, model_map)

    def _save_session_state_sync(
        self,
        session_id: str,
        weight_matrix_json: Optional[str] = None,
        hot_memory_json: Optional[str] = None,
        model_map_json: Optional[str] = None,
    ) -> None:
        self._ensure_session_sync(session_id)
        updates: List[str] = []
        params: List[Any] = []
        if weight_matrix_json is not None:
            updates.append("weight_matrix_json = ?")
            params.append(weight_matrix_json)
        if hot_memory_json is not None:
            updates.append("hot_memory_json = ?")
            params.append(hot_memory_json)
        if model_map_json is not None:
            updates.append("model_map_json = ?")
            params.append(model_map_json)
        if not updates:
            return
        updates.append("updated_at = CURRENT_TIMESTAMP")
        params.append(session_id)
        with self._connect() as conn:
            conn.execute(
                f"UPDATE sessions SET {', '.join(updates)} WHERE session_id = ?",
                params,
            )
            conn.commit()

    async def save_session_state(
        self,
        session_id: str,
        weight_matrix_json: Optional[str] = None,
        hot_memory_json: Optional[str] = None,
        model_map_json: Optional[str] = None,
    ) -> None:
        await asyncio.to_thread(
            self._save_session_state_sync,
            session_id,
            weight_matrix_json,
            hot_memory_json,
            model_map_json,
        )

    def _update_session_settings_sync(
        self,
        session_id: str,
        eco_profile: Any = _UNSET,
        budget_limit_cny: Any = _UNSET,
        locked_memory_keys: Any = _UNSET,
        model_overrides: Optional[Dict[str, str]] = None,
    ) -> Dict[str, Any]:
        sess = self._ensure_session_sync(session_id)
        cfg = _normalize_session_config(sess["model_map"])
        if model_overrides:
            for k in ("main", "sub_a", "sub_b"):
                if k in model_overrides and model_overrides[k]:
                    cfg[k] = str(model_overrides[k]).strip()
        if eco_profile is not _UNSET:
            cfg["eco_profile"] = eco_profile
        if budget_limit_cny is not _UNSET:
            cfg["budget_limit_cny"] = None if budget_limit_cny is None else float(budget_limit_cny)
        if locked_memory_keys is not _UNSET:
            cfg["locked_memory_keys"] = list(dict.fromkeys(str(k) for k in locked_memory_keys))
        cfg = _normalize_session_config(cfg)
        self._save_session_state_sync(
            session_id=session_id,
            model_map_json=json.dumps(cfg, ensure_ascii=False),
        )
        return cfg

    async def update_session_settings(
        self,
        session_id: str,
        eco_profile: Any = _UNSET,
        budget_limit_cny: Any = _UNSET,
        locked_memory_keys: Any = _UNSET,
        model_overrides: Optional[Dict[str, str]] = None,
    ) -> Dict[str, Any]:
        return await asyncio.to_thread(
            self._update_session_settings_sync,
            session_id,
            eco_profile,
            budget_limit_cny,
            locked_memory_keys,
            model_overrides,
        )

    def _list_sessions_sync(self, limit: int = 30) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT s.session_id, s.sort_order, s.updated_at,
                       (SELECT user_message FROM cold_turns c
                        WHERE c.session_id = s.session_id
                        ORDER BY c.turn_id ASC LIMIT 1) AS first_message,
                       (SELECT COUNT(*) FROM cold_turns c
                        WHERE c.session_id = s.session_id) AS turn_count
                FROM sessions s
                ORDER BY s.sort_order ASC, s.updated_at DESC
                LIMIT ?
                """,
                (int(limit),),
            ).fetchall()
            return [
                {
                    "session_id": r["session_id"],
                    "sort_order": int(r["sort_order"] or 0),
                    "title": (r["first_message"][:22] + "...") if r["first_message"] and len(r["first_message"]) > 22 else (r["first_message"] or "新会话"),
                    "turn_count": int(r["turn_count"] or 0),
                    "updated_at": r["updated_at"],
                }
                for r in rows
            ]

    async def list_sessions(self, limit: int = 30) -> List[Dict[str, Any]]:
        return await asyncio.to_thread(self._list_sessions_sync, limit)

    def _delete_session_sync(self, session_id: str) -> bool:
        with self._connect() as conn:
            cur = conn.execute("DELETE FROM sessions WHERE session_id = ?", (session_id,))
            conn.commit()
            return cur.rowcount > 0

    async def delete_session(self, session_id: str) -> bool:
        return await asyncio.to_thread(self._delete_session_sync, session_id)

    def _reorder_sessions_sync(self, session_ids: List[str]) -> None:
        with self._connect() as conn:
            for idx, sid in enumerate(session_ids):
                conn.execute(
                    "UPDATE sessions SET sort_order = ? WHERE session_id = ?",
                    (idx, str(sid)),
                )
            conn.commit()

    async def reorder_sessions(self, session_ids: List[str]) -> None:
        await asyncio.to_thread(self._reorder_sessions_sync, session_ids)

    # ------------------------------------------------------------------
    # Cold turns
    # ------------------------------------------------------------------

    def _save_cold_turn_sync(
        self,
        session_id: str,
        turn_id: int,
        scenario: str,
        user_message: str,
        main_answer: str,
        route: str,
        refined_prompt: str = "",
    ) -> None:
        self._ensure_session_sync(session_id)
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO cold_turns (session_id, turn_id, scenario, user_message, refined_prompt, main_answer, route)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(session_id, turn_id) DO UPDATE SET
                    scenario = excluded.scenario,
                    user_message = excluded.user_message,
                    refined_prompt = excluded.refined_prompt,
                    main_answer = excluded.main_answer,
                    route = excluded.route
                """,
                (session_id, turn_id, scenario, user_message, refined_prompt, main_answer, route),
            )
            conn.commit()

    async def save_cold_turn(
        self,
        session_id: str,
        turn_id: int,
        scenario: str,
        user_message: str,
        main_answer: str,
        route: str,
        refined_prompt: str = "",
    ) -> None:
        await asyncio.to_thread(
            self._save_cold_turn_sync,
            session_id,
            turn_id,
            scenario,
            user_message,
            main_answer,
            route,
            refined_prompt,
        )

    def _get_cold_turns_sync(
        self,
        session_id: str,
        turn_ids: Optional[List[int]] = None,
    ) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            if turn_ids is not None:
                clean_ids = [int(t) for t in turn_ids if isinstance(t, int) or str(t).isdigit()]
                if not clean_ids:
                    return []
                placeholders = ",".join("?" for _ in clean_ids)
                rows = conn.execute(
                    f"""
                    SELECT turn_id, scenario, user_message, refined_prompt, main_answer, route, created_at
                    FROM cold_turns
                    WHERE session_id = ? AND turn_id IN ({placeholders})
                    ORDER BY turn_id ASC
                    """,
                    [session_id, *clean_ids],
                ).fetchall()
            else:
                rows = conn.execute(
                    """
                    SELECT turn_id, scenario, user_message, refined_prompt, main_answer, route, created_at
                    FROM cold_turns
                    WHERE session_id = ?
                    ORDER BY turn_id ASC
                    """,
                    (session_id,),
                ).fetchall()
            return [dict(r) for r in rows]

    async def get_cold_turns(
        self,
        session_id: str,
        turn_ids: Optional[List[int]] = None,
    ) -> List[Dict[str, Any]]:
        return await asyncio.to_thread(self._get_cold_turns_sync, session_id, turn_ids)

    def _get_max_turn_id_sync(self, session_id: str) -> int:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT COALESCE(MAX(turn_id), 0) AS max_turn FROM cold_turns WHERE session_id = ?",
                (session_id,),
            ).fetchone()
            return int(row["max_turn"]) if row else 0

    async def get_max_turn_id(self, session_id: str) -> int:
        return await asyncio.to_thread(self._get_max_turn_id_sync, session_id)

    # ------------------------------------------------------------------
    # Usage logs & Sleep savings
    # ------------------------------------------------------------------

    def _log_usage_sync(
        self,
        session_id: str,
        role: str,
        model: str,
        prompt_tokens: int,
        completion_tokens: int,
        cost_usd: float,
    ) -> None:
        self._ensure_session_sync(session_id)
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO usage_logs (session_id, role, model, prompt_tokens, completion_tokens, cost_usd)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    session_id,
                    role,
                    model,
                    int(prompt_tokens),
                    int(completion_tokens),
                    float(cost_usd),
                ),
            )
            conn.commit()

    async def log_usage(
        self,
        session_id: str,
        role: str,
        model: str,
        prompt_tokens: int,
        completion_tokens: int,
        cost_usd: float,
    ) -> None:
        await asyncio.to_thread(
            self._log_usage_sync,
            session_id,
            role,
            model,
            prompt_tokens,
            completion_tokens,
            cost_usd,
        )

    def _log_sleep_saving_sync(
        self,
        session_id: str,
        core_name: str,
        reason: str,
        estimated_saved_usd: float,
    ) -> None:
        self._ensure_session_sync(session_id)
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO sleep_savings (session_id, core_name, reason, estimated_saved_usd)
                VALUES (?, ?, ?, ?)
                """,
                (session_id, core_name, reason, float(estimated_saved_usd)),
            )
            conn.commit()

    async def log_sleep_saving(
        self,
        session_id: str,
        core_name: str,
        reason: str,
        estimated_saved_usd: float,
    ) -> None:
        await asyncio.to_thread(
            self._log_sleep_saving_sync,
            session_id,
            core_name,
            reason,
            estimated_saved_usd,
        )

    # ------------------------------------------------------------------
    # Billing & single-main snowball baseline comparison
    # ------------------------------------------------------------------

    def _get_session_billing_sync(
        self,
        session_id: str,
        usd_to_cny: float = 7.25,
        main_pricing: Optional[Tuple[float, float]] = None,
    ) -> Dict[str, Any]:
        session = self._ensure_session_sync(session_id)
        model_map = session["model_map"]
        main_model = model_map.get("main", DEFAULT_MODEL_MAP["main"])
        in_price, out_price = main_pricing if main_pricing is not None else get_model_pricing(main_model)

        with self._connect() as conn:
            usage_rows = conn.execute(
                """
                SELECT role, model,
                       COUNT(*) AS calls,
                       SUM(prompt_tokens) AS prompt_tokens,
                       SUM(completion_tokens) AS completion_tokens,
                       SUM(cost_usd) AS cost_usd
                FROM usage_logs
                WHERE session_id = ?
                GROUP BY role, model
                """,
                (session_id,),
            ).fetchall()

            saving_rows = conn.execute(
                """
                SELECT core_name, reason,
                       COUNT(*) AS count,
                       SUM(estimated_saved_usd) AS estimated_saved_usd
                FROM sleep_savings
                WHERE session_id = ?
                GROUP BY core_name, reason
                """,
                (session_id,),
            ).fetchall()

            cold_rows = conn.execute(
                """
                SELECT turn_id, user_message, main_answer
                FROM cold_turns
                WHERE session_id = ?
                ORDER BY turn_id ASC
                """,
                (session_id,),
            ).fetchall()

        total_prompt = 0
        total_completion = 0
        total_cost_usd = 0.0
        total_calls = 0
        by_role: Dict[str, Dict[str, Any]] = {}

        for row in usage_rows:
            role = row["role"]
            p_tok = int(row["prompt_tokens"] or 0)
            c_tok = int(row["completion_tokens"] or 0)
            cost = float(row["cost_usd"] or 0.0)
            calls = int(row["calls"] or 0)

            total_prompt += p_tok
            total_completion += c_tok
            total_cost_usd += cost
            total_calls += calls

            if role not in by_role:
                by_role[role] = {
                    "calls": 0,
                    "prompt_tokens": 0,
                    "completion_tokens": 0,
                    "total_tokens": 0,
                    "cost_usd": 0.0,
                    "cost_cny": 0.0,
                    "models": [],
                }
            entry = by_role[role]
            entry["calls"] += calls
            entry["prompt_tokens"] += p_tok
            entry["completion_tokens"] += c_tok
            entry["total_tokens"] += p_tok + c_tok
            entry["cost_usd"] = round(entry["cost_usd"] + cost, 8)
            entry["cost_cny"] = round(entry["cost_usd"] * usd_to_cny, 6)
            if row["model"] not in entry["models"]:
                entry["models"].append(row["model"])

        total_skipped_count = 0
        main_skipped_count = 0
        total_estimated_saved_usd = 0.0
        savings_breakdown: List[Dict[str, Any]] = []
        for row in saving_rows:
            cnt = int(row["count"] or 0)
            est_usd = float(row["estimated_saved_usd"] or 0.0)
            total_skipped_count += cnt
            if row["core_name"] == "main":
                main_skipped_count += cnt
            total_estimated_saved_usd += est_usd
            savings_breakdown.append(
                {
                    "core_name": row["core_name"],
                    "reason": row["reason"],
                    "count": cnt,
                    "estimated_saved_usd": round(est_usd, 8),
                    "estimated_saved_cny": round(est_usd * usd_to_cny, 6),
                }
            )

        # Traditional single-main-core snowball baseline simulation
        base_sys_tokens = 150
        history_tokens = 0
        baseline_prompt_tokens = 0
        baseline_completion_tokens = 0
        for row in cold_rows:
            u_tok = estimate_tokens(row["user_message"])
            a_tok = estimate_tokens(row["main_answer"])
            baseline_prompt_tokens += base_sys_tokens + history_tokens + u_tok
            baseline_completion_tokens += a_tok
            history_tokens += u_tok + a_tok

        baseline_cost_usd = (
            (baseline_prompt_tokens / 1_000_000.0) * in_price
            + (baseline_completion_tokens / 1_000_000.0) * out_price
        )
        baseline_cost_cny = baseline_cost_usd * usd_to_cny
        net_saved_usd = baseline_cost_usd - total_cost_usd
        net_saved_cny = net_saved_usd * usd_to_cny
        saved_percent = (
            round((net_saved_usd / baseline_cost_usd) * 100.0, 1)
            if baseline_cost_usd > 0
            else 0.0
        )

        actual_cost_cny = round(total_cost_usd * usd_to_cny, 6)
        budget_limit_cny = model_map.get("budget_limit_cny")
        if budget_limit_cny is not None and float(budget_limit_cny) > 0:
            limit_val = float(budget_limit_cny)
            budget_used_percent = round((actual_cost_cny / limit_val) * 100.0, 1)
            budget_exceeded = actual_cost_cny >= limit_val
            budget_warning = budget_used_percent >= 80.0
        else:
            limit_val = None
            budget_used_percent = 0.0
            budget_exceeded = False
            budget_warning = False

        return {
            "session_id": session_id,
            "usd_to_cny": usd_to_cny,
            "budget_limit_cny": limit_val,
            "budget_used_percent": budget_used_percent,
            "budget_exceeded": budget_exceeded,
            "budget_warning": budget_warning,
            "totals": {
                "calls": total_calls,
                "prompt_tokens": total_prompt,
                "completion_tokens": total_completion,
                "total_tokens": total_prompt + total_completion,
                "cost_usd": round(total_cost_usd, 8),
                "cost_cny": actual_cost_cny,
            },
            "by_role": by_role,
            "sleep_savings": {
                "total_skipped_calls": total_skipped_count,
                "main_skipped_calls": main_skipped_count,
                "estimated_saved_usd": round(total_estimated_saved_usd, 8),
                "estimated_saved_cny": round(total_estimated_saved_usd * usd_to_cny, 6),
                "breakdown": savings_breakdown,
            },
            "vs_single_main": {
                "main_model": main_model,
                "main_pricing_per_1m": {"input_usd": in_price, "output_usd": out_price},
                "turns_count": len(cold_rows),
                "baseline_prompt_tokens": baseline_prompt_tokens,
                "baseline_completion_tokens": baseline_completion_tokens,
                "baseline_total_tokens": baseline_prompt_tokens + baseline_completion_tokens,
                "baseline_cost_usd": round(baseline_cost_usd, 8),
                "baseline_cost_cny": round(baseline_cost_cny, 6),
                "actual_cost_usd": round(total_cost_usd, 8),
                "actual_cost_cny": actual_cost_cny,
                "net_saved_usd": round(net_saved_usd, 8),
                "net_saved_cny": round(net_saved_cny, 6),
                "saved_percent": saved_percent,
            },
        }

    async def get_session_billing(
        self,
        session_id: str,
        usd_to_cny: float = 7.25,
        main_pricing: Optional[Tuple[float, float]] = None,
    ) -> Dict[str, Any]:
        return await asyncio.to_thread(
            self._get_session_billing_sync,
            session_id,
            usd_to_cny,
            main_pricing,
        )

    # ------------------------------------------------------------------
    # Declarative safe plugins CRUD
    # ------------------------------------------------------------------

    def _list_plugins_sync(self, enabled_only: bool = False) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            if enabled_only:
                rows = conn.execute(
                    "SELECT * FROM plugins WHERE enabled = 1 ORDER BY created_at ASC"
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM plugins ORDER BY created_at ASC"
                ).fetchall()
            return [
                {
                    "plugin_id": r["plugin_id"],
                    "name": r["name"],
                    "command": r["command"],
                    "description": r["description"],
                    "system_prompt": r["system_prompt"],
                    "default_mode": r["default_mode"],
                    "enabled": bool(r["enabled"]),
                    "created_at": r["created_at"],
                }
                for r in rows
            ]

    async def list_plugins(self, enabled_only: bool = False) -> List[Dict[str, Any]]:
        return await asyncio.to_thread(self._list_plugins_sync, enabled_only)

    def _get_plugin_by_command_sync(self, command: str) -> Optional[Dict[str, Any]]:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM plugins WHERE command = ? AND enabled = 1",
                (command,),
            ).fetchone()
            if row is None:
                return None
            return {
                "plugin_id": row["plugin_id"],
                "name": row["name"],
                "command": row["command"],
                "description": row["description"],
                "system_prompt": row["system_prompt"],
                "default_mode": row["default_mode"],
                "enabled": bool(row["enabled"]),
                "created_at": row["created_at"],
            }

    async def get_plugin_by_command(self, command: str) -> Optional[Dict[str, Any]]:
        return await asyncio.to_thread(self._get_plugin_by_command_sync, command)

    def _create_plugin_sync(
        self,
        name: str,
        command: str,
        description: str,
        system_prompt: str,
        default_mode: str = "eco",
        enabled: bool = True,
        plugin_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        pid = plugin_id or f"plugin-{uuid.uuid4().hex[:10]}"
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO plugins (plugin_id, name, command, description, system_prompt, default_mode, enabled)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    pid,
                    name.strip(),
                    command.strip(),
                    description.strip(),
                    system_prompt.strip(),
                    default_mode,
                    1 if enabled else 0,
                ),
            )
            conn.commit()
            row = conn.execute(
                "SELECT * FROM plugins WHERE plugin_id = ?",
                (pid,),
            ).fetchone()
            return {
                "plugin_id": row["plugin_id"],
                "name": row["name"],
                "command": row["command"],
                "description": row["description"],
                "system_prompt": row["system_prompt"],
                "default_mode": row["default_mode"],
                "enabled": bool(row["enabled"]),
                "created_at": row["created_at"],
            }

    async def create_plugin(
        self,
        name: str,
        command: str,
        description: str,
        system_prompt: str,
        default_mode: str = "eco",
        enabled: bool = True,
        plugin_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        return await asyncio.to_thread(
            self._create_plugin_sync,
            name,
            command,
            description,
            system_prompt,
            default_mode,
            enabled,
            plugin_id,
        )

    def _delete_plugin_sync(self, plugin_id: str) -> bool:
        with self._connect() as conn:
            cur = conn.execute("DELETE FROM plugins WHERE plugin_id = ?", (plugin_id,))
            conn.commit()
            return cur.rowcount > 0

    async def delete_plugin(self, plugin_id: str) -> bool:
        return await asyncio.to_thread(self._delete_plugin_sync, plugin_id)
