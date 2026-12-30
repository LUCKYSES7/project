"""FastAPI service for Tri-Core AI with SSE streaming, REST APIs, and declarative plugins."""

from __future__ import annotations

import asyncio
import json
import os
import re
import sqlite3
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Dict, Literal, Optional

import httpx
from dotenv import load_dotenv, set_key, unset_key
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, StreamingResponse
from pydantic import BaseModel, ConfigDict, Field, field_validator

from llm_client import CORE_API_KEY_ENVS, MODEL_PRICING_PER_1M, PROVIDER_DEFAULTS, MultiProviderLLMClient
from orchestrator import (
    MEMORY_REQUIRED_KEYS,
    EcoProfile,
    MemoryPolicy,
    RunMode,
    TriCoreOrchestrator,
    _validate_hot_memory,
)
from storage import SQLiteStorage
from weight_engine import CORES, SCENARIOS, WeightEngine

BASE_DIR = Path(__file__).resolve().parent
INDEX_HTML_PATH = BASE_DIR / "index.html"

store = SQLiteStorage(db_path=os.getenv("DB_PATH", str(BASE_DIR / "tricore_ai.db")))
llm_client = MultiProviderLLMClient()
_orchestrators: Dict[str, TriCoreOrchestrator] = {}


@asynccontextmanager
async def lifespan(_app: FastAPI):
    load_dotenv(dotenv_path=BASE_DIR / ".env", override=False)
    db_path = os.getenv("DB_PATH")
    if db_path:
        store.db_path = db_path
    await store.init_db()
    await store.seed_builtin_plugins()
    try:
        yield
    finally:
        await llm_client.aclose()


app = FastAPI(
    title="Tri-Code (Tri-Core AI)",
    description="低成本多核异构智能体动态路由编排与分层记忆系统",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


async def get_orchestrator(session_id: str) -> TriCoreOrchestrator:
    orch = _orchestrators.get(session_id)
    if orch is None:
        orch = TriCoreOrchestrator(session_id=session_id, llm=llm_client, storage=store)
        await orch.initialize()
        _orchestrators[session_id] = orch
    else:
        await orch.reload_from_storage()
    return orch


# ----------------------------------------------------------------------
# Pydantic v2 Request / Response Schemas
# ----------------------------------------------------------------------


class ChatStreamRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    message: str = Field(..., min_length=1, max_length=20000)
    mode: RunMode = "eco"
    memory_policy: MemoryPolicy = "auto"
    eco_profile: Optional[EcoProfile] = None
    enable_refine: bool = False
    plugin_command: Optional[str] = None
    user_feedback: Optional[str] = None


class RefineRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    message: str = Field(..., min_length=1, max_length=20000)


class WeightPatchRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    scenario: Literal["logic_code", "fact_analysis", "creative_copy", "general"]
    core: Literal["main", "sub_a", "sub_b"]
    weight: float = Field(..., ge=0.0, le=100.0)
    locked: Optional[bool] = None


class MemoryPutRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    memory: Dict[str, Any]


class ModelConfigPutRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    main: Optional[str] = Field(default=None, min_length=3, max_length=120)
    sub_a: Optional[str] = Field(default=None, min_length=3, max_length=120)
    sub_b: Optional[str] = Field(default=None, min_length=3, max_length=120)
    eco_profile: Optional[EcoProfile] = None


class BudgetPutRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    budget_limit_cny: Optional[float] = Field(default=None, ge=0.0, le=100000.0)


class MemoryLocksPatchRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    locked_memory_keys: list[str] = Field(default_factory=list)

    @field_validator("locked_memory_keys")
    @classmethod
    def validate_keys(cls, value: list[str]) -> list[str]:
        invalid = [k for k in value if k not in MEMORY_REQUIRED_KEYS]
        if invalid:
            raise ValueError(f"不支持的热记忆栏位: {invalid}")
        return list(dict.fromkeys(value))


class PluginCreateRequest(BaseModel):
    """Strict declarative plugin schema: forbids extra/executable fields for campus security."""

    model_config = ConfigDict(extra="forbid")

    name: str = Field(..., min_length=1, max_length=60)
    command: str = Field(..., min_length=2, max_length=33)
    description: str = Field(..., min_length=1, max_length=300)
    system_prompt: str = Field(..., min_length=5, max_length=4000)
    default_mode: RunMode = "eco"
    enabled: bool = True

    @field_validator("command")
    @classmethod
    def validate_command(cls, value: str) -> str:
        cmd = value.strip()
        if not re.match(r"^/[a-zA-Z0-9_-]{1,32}$", cmd):
            raise ValueError("command 必须以 '/' 开头，且仅包含字母、数字、连字符或下划线")
        return cmd


PROVIDER_RECOMMENDED_MAPS: Dict[str, Dict[str, str]] = {
    "deepseek": {
        "main": "deepseek:deepseek-reasoner",
        "sub_a": "deepseek:deepseek-chat",
        "sub_b": "deepseek:deepseek-chat",
    },
    "openai": {
        "main": "openai:gpt-4o",
        "sub_a": "openai:gpt-4o-mini",
        "sub_b": "openai:gpt-4o-mini",
    },
    "qwen": {
        "main": "qwen:qwen-max",
        "sub_a": "qwen:qwen-plus",
        "sub_b": "qwen:qwen-turbo",
    },
    "kimi": {
        "main": "kimi:moonshot-v1-32k",
        "sub_a": "kimi:moonshot-v1-8k",
        "sub_b": "kimi:moonshot-v1-8k",
    },
    "gemini": {
        "main": "gemini:gemini-2.5-pro",
        "sub_a": "gemini:gemini-2.5-flash",
        "sub_b": "gemini:gemini-2.0-flash",
    },
}


class CoreKeysUpdateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    session_id: Optional[str] = None
    main_api_key: Optional[str] = Field(default=None, max_length=512)
    sub_a_api_key: Optional[str] = Field(default=None, max_length=512)
    sub_b_api_key: Optional[str] = Field(default=None, max_length=512)
    main_model: Optional[str] = Field(default=None, max_length=120)
    sub_a_model: Optional[str] = Field(default=None, max_length=120)
    sub_b_model: Optional[str] = Field(default=None, max_length=120)


class DetectKeyRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    api_key: str = Field(..., min_length=8, max_length=512)
    core: Literal["main", "sub_a", "sub_b"] = "main"
    base_url: Optional[str] = Field(default=None, max_length=512)


def _mask_secret(secret: str) -> str:
    s = secret.strip()
    if not s:
        return ""
    if len(s) <= 8:
        return "*" * len(s)
    return f"{s[:4]}****{s[-4:]}"


def _persist_env_var(key: str, value: str) -> None:
    os.environ[key] = value
    env_path = BASE_DIR / ".env"
    if not env_path.exists():
        env_path.write_text("# Tri-Core AI local environment configuration\n", encoding="utf-8")
    set_key(str(env_path), key, value)


# ----------------------------------------------------------------------
# Root UI & Health
# ----------------------------------------------------------------------


@app.get("/", response_class=HTMLResponse)
async def serve_index() -> HTMLResponse:
    if not INDEX_HTML_PATH.exists():
        raise HTTPException(status_code=404, detail="index.html not found")
    return HTMLResponse(content=INDEX_HTML_PATH.read_text(encoding="utf-8"))


@app.get("/api/health")
async def health_check() -> Dict[str, Any]:
    return {
        "status": "ok",
        "service": "tricore-ai",
        "scenarios": list(SCENARIOS),
        "cores": list(CORES),
    }


class SessionsReorderRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    session_ids: list[str] = Field(default_factory=list)


@app.get("/api/sessions")
async def list_sessions() -> Dict[str, Any]:
    sessions = await store.list_sessions(limit=30)
    return {"sessions": sessions}


@app.put("/api/sessions/reorder")
async def reorder_sessions(req: SessionsReorderRequest) -> Dict[str, Any]:
    await store.reorder_sessions(req.session_ids)
    return {"reordered": True, "session_ids": req.session_ids}


@app.delete("/api/sessions/{session_id}")
async def delete_session(session_id: str) -> Dict[str, Any]:
    deleted = await store.delete_session(session_id)
    _orchestrators.pop(session_id, None)
    return {"deleted": deleted, "session_id": session_id}


@app.get("/api/sessions/{session_id}/turns")
async def get_session_turns(session_id: str) -> Dict[str, Any]:
    turns = await store.get_cold_turns(session_id)
    return {"session_id": session_id, "turns": turns}


def _resolve_core_key_info(core: str, model: str) -> tuple[str, str]:
    """Return (raw_key, source) where source is 'core' | 'env' | 'none'."""
    direct = os.getenv(CORE_API_KEY_ENVS[core], "").strip()
    if direct:
        return direct, "core"
    provider, _ = MultiProviderLLMClient.parse_model(model)
    cfg = PROVIDER_DEFAULTS.get(provider)
    if cfg:
        for env_name in cfg["api_key_envs"]:
            val = os.getenv(env_name, "").strip()
            if val:
                return val, "env"
    return "", "none"


@app.get("/api/keys")
async def get_api_keys_status(session_id: Optional[str] = Query(default=None)) -> Dict[str, Any]:
    if session_id:
        sess = await store.ensure_session(session_id)
        model_map = sess["model_map"]
    else:
        model_map = {
            "main": os.getenv("DEFAULT_MAIN_MODEL", "deepseek:deepseek-reasoner"),
            "sub_a": os.getenv("DEFAULT_SUB_A_MODEL", "deepseek:deepseek-chat"),
            "sub_b": os.getenv("DEFAULT_SUB_B_MODEL", "qwen:qwen-turbo"),
        }

    cores_out: Dict[str, Dict[str, Any]] = {}
    configured_count = 0
    for core in ("main", "sub_a", "sub_b"):
        model = model_map.get(core, "")
        raw_key, source = _resolve_core_key_info(core, model)
        configured = bool(raw_key)
        if configured:
            configured_count += 1
        cores_out[core] = {
            "configured": configured,
            "source": source,
            "masked_key": _mask_secret(raw_key),
            "model": model,
        }

    return {
        "any_configured": configured_count > 0,
        "all_configured": configured_count == 3,
        "configured_count": configured_count,
        "cores": cores_out,
        "available_models": sorted(
            m for m in MODEL_PRICING_PER_1M.keys() if not m.startswith("mock:")
        ),
    }


@app.delete("/api/keys")
async def clear_all_api_keys(session_id: Optional[str] = Query(default=None)) -> Dict[str, Any]:
    all_key_vars = [
        "MAIN_API_KEY",
        "SUB_A_API_KEY",
        "SUB_B_API_KEY",
        "OPENAI_API_KEY",
        "DEEPSEEK_API_KEY",
        "QWEN_API_KEY",
        "DASHSCOPE_API_KEY",
        "KIMI_API_KEY",
        "MOONSHOT_API_KEY",
        "GEMINI_API_KEY",
        "GOOGLE_API_KEY",
    ]
    env_path = BASE_DIR / ".env"
    for var in all_key_vars:
        os.environ.pop(var, None)
        if env_path.exists():
            unset_key(str(env_path), var)
    status = await get_api_keys_status(session_id=session_id)
    return {"cleared": True, **status}


PROVIDER_DISPLAY_NAMES: Dict[str, str] = {
    "deepseek": "DeepSeek",
    "openai": "OpenAI",
    "qwen": "通义千问 Qwen",
    "kimi": "Kimi / Moonshot",
    "gemini": "Google Gemini",
}


async def _probe_provider_models(
    client: httpx.AsyncClient,
    provider: str,
    api_key: str,
    base_url_override: Optional[str] = None,
) -> Optional[Dict[str, Any]]:
    cfg = PROVIDER_DEFAULTS[provider]
    base_url = (
        base_url_override.strip()
        if base_url_override and base_url_override.strip()
        else (os.getenv(cfg["base_url_env"], cfg["default_base_url"]) or cfg["default_base_url"])
    )
    url = base_url.rstrip("/") + "/models"
    try:
        resp = await client.get(
            url,
            headers={"Authorization": f"Bearer {api_key}"},
            timeout=6.0,
        )
        if resp.status_code != 200:
            return None
        data = resp.json()
        raw_models = data.get("data") if isinstance(data, dict) else None
        model_ids: list[str] = []
        if isinstance(raw_models, list):
            for item in raw_models:
                if isinstance(item, dict) and item.get("id"):
                    mid = str(item["id"]).strip()
                    # Strip leading "models/" prefix returned by Gemini OpenAI-compat endpoint
                    if mid.startswith("models/"):
                        mid = mid[7:]
                    model_ids.append(f"{provider}:{mid}")
        return {
            "provider": provider,
            "provider_label": PROVIDER_DISPLAY_NAMES.get(provider, provider),
            "models": sorted(set(model_ids)),
        }
    except Exception:
        return None


@app.post("/api/keys/detect")
async def detect_api_key(req: DetectKeyRequest) -> Dict[str, Any]:
    """Auto-detect provider & recommended model(s) from a pasted API key via live /models probe."""
    key = req.api_key.strip()
    if key.startswith("AIza"):
        candidates = ["gemini"]
    elif key.startswith(("sk-proj-", "sk-svcacct-")):
        candidates = ["openai"]
    else:
        candidates = ["deepseek", "qwen", "kimi", "openai", "gemini"]

    async with httpx.AsyncClient(timeout=httpx.Timeout(6.5, connect=4.0)) as client:
        results = await asyncio.gather(
            *(_probe_provider_models(client, prov, key, req.base_url) for prov in candidates),
            return_exceptions=False,
        )

    matched = next((r for r in results if r is not None), None)
    if matched is None:
        return {
            "detected": False,
            "provider": None,
            "provider_label": None,
            "recommended_model": None,
            "recommended_map": None,
            "available_models": [],
            "message": "未能自动识别该 API 密钥所属厂商，请检查密钥是否有效或手动指定 <provider>:<model>。",
        }

    prov = matched["provider"]
    rec_map = dict(PROVIDER_RECOMMENDED_MAPS[prov])
    live_models = matched["models"]

    # Prefer recommended model if present in live_models; else pick first matching live model
    chosen = rec_map.get(req.core, rec_map["main"])
    if live_models and chosen not in live_models:
        chosen = live_models[0]

    return {
        "detected": True,
        "provider": prov,
        "provider_label": matched["provider_label"],
        "recommended_model": chosen,
        "recommended_map": rec_map,
        "available_models": live_models[:40],
        "message": f"已识别为 {matched['provider_label']}",
    }


@app.put("/api/keys")
async def update_api_keys(req: CoreKeysUpdateRequest) -> Dict[str, Any]:
    key_fields = {
        "main": req.main_api_key,
        "sub_a": req.sub_a_api_key,
        "sub_b": req.sub_b_api_key,
    }
    for core, val in key_fields.items():
        if val is not None and val.strip():
            _persist_env_var(CORE_API_KEY_ENVS[core], val.strip())

    model_updates = {
        "main": req.main_model,
        "sub_a": req.sub_a_model,
        "sub_b": req.sub_b_model,
    }
    applied_model_map: Optional[Dict[str, str]] = None
    if any(v and v.strip() for v in model_updates.values()):
        base_map = (
            (await store.ensure_session(req.session_id))["model_map"]
            if req.session_id
            else {
                "main": os.getenv("DEFAULT_MAIN_MODEL", "deepseek:deepseek-reasoner"),
                "sub_a": os.getenv("DEFAULT_SUB_A_MODEL", "deepseek:deepseek-chat"),
                "sub_b": os.getenv("DEFAULT_SUB_B_MODEL", "qwen:qwen-turbo"),
            }
        )
        new_map = dict(base_map)
        env_model_names = {
            "main": "DEFAULT_MAIN_MODEL",
            "sub_a": "DEFAULT_SUB_A_MODEL",
            "sub_b": "DEFAULT_SUB_B_MODEL",
        }
        for core, mval in model_updates.items():
            if mval and mval.strip():
                new_map[core] = mval.strip()
                _persist_env_var(env_model_names[core], mval.strip())
        applied_model_map = new_map
        if req.session_id:
            await store.save_session_state(
                session_id=req.session_id,
                model_map_json=json.dumps(new_map, ensure_ascii=False),
            )
            if req.session_id in _orchestrators:
                _orchestrators[req.session_id].model_map = new_map

    status = await get_api_keys_status(session_id=req.session_id)
    return {
        "saved": True,
        "applied_model_map": applied_model_map,
        **status,
    }


# ----------------------------------------------------------------------
# SSE Streaming Chat
# ----------------------------------------------------------------------


@app.post("/api/sessions/{session_id}/refine")
async def refine_prompt_endpoint(session_id: str, req: RefineRequest) -> Dict[str, Any]:
    orch = await get_orchestrator(session_id)
    try:
        prep = await orch.refine_only(req.message.strip())
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {
        "original": req.message.strip(),
        "refined": prep.refined_prompt,
        "was_refined": prep.was_refined,
        "refinement_type": prep.refinement_type,
        "scenario": prep.scenario,
        "high_complexity": prep.high_complexity,
        "recall_turns": prep.recall_turns,
        "record_memory": prep.record_memory,
    }


@app.post("/api/sessions/{session_id}/chat/stream")
async def chat_stream(session_id: str, req: ChatStreamRequest) -> StreamingResponse:
    orch = await get_orchestrator(session_id)

    plugin_prompt: Optional[str] = None
    active_mode: RunMode = req.mode
    effective_message = req.message.strip()

    cmd_candidate = req.plugin_command.strip() if req.plugin_command else None
    if not cmd_candidate and effective_message.startswith("/"):
        first_token = effective_message.split(maxsplit=1)[0]
        if re.match(r"^/[a-zA-Z0-9_-]{1,32}$", first_token):
            cmd_candidate = first_token

    if cmd_candidate:
        plugin = await store.get_plugin_by_command(cmd_candidate)
        if plugin is not None:
            plugin_prompt = plugin["system_prompt"]
            if effective_message.startswith(cmd_candidate):
                stripped = effective_message[len(cmd_candidate) :].strip()
                if stripped:
                    effective_message = stripped

    async def event_generator():
        try:
            async for event in orch.handle_message_stream(
                user_message=effective_message,
                mode=active_mode,
                memory_policy=req.memory_policy,
                user_feedback=req.user_feedback,
                plugin_prompt=plugin_prompt,
                eco_profile=req.eco_profile,
                enable_refine=req.enable_refine,
            ):
                payload = json.dumps(event, ensure_ascii=False)
                yield f"data: {payload}\n\n"
        except Exception as exc:
            err_payload = json.dumps(
                {"type": "error", "message": str(exc)},
                ensure_ascii=False,
            )
            yield f"data: {err_payload}\n\n"

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


# ----------------------------------------------------------------------
# Billing
# ----------------------------------------------------------------------


@app.get("/api/sessions/{session_id}/billing")
async def get_billing(
    session_id: str,
    usd_to_cny: float = Query(default=7.25, gt=0.0, le=100.0),
) -> Dict[str, Any]:
    return await store.get_session_billing(session_id=session_id, usd_to_cny=usd_to_cny)


@app.put("/api/sessions/{session_id}/budget")
async def put_budget(session_id: str, req: BudgetPutRequest) -> Dict[str, Any]:
    limit_val = req.budget_limit_cny
    if limit_val is not None and limit_val <= 0:
        limit_val = None
    cfg = await store.update_session_settings(
        session_id=session_id,
        budget_limit_cny=limit_val,
    )
    if session_id in _orchestrators:
        _orchestrators[session_id].model_map = cfg
        _orchestrators[session_id].budget_limit_cny = limit_val
    billing = await store.get_session_billing(session_id=session_id)
    return {
        "session_id": session_id,
        "budget_limit_cny": limit_val,
        "budget_used_percent": billing["budget_used_percent"],
        "budget_exceeded": billing["budget_exceeded"],
        "budget_warning": billing["budget_warning"],
    }


# ----------------------------------------------------------------------
# Routing Weights
# ----------------------------------------------------------------------


@app.get("/api/sessions/{session_id}/weights")
async def get_weights(session_id: str) -> Dict[str, Any]:
    session = await store.ensure_session(session_id)
    return {
        "session_id": session_id,
        "weights": session["weight_matrix"],
    }


@app.patch("/api/sessions/{session_id}/weights")
async def patch_weight(session_id: str, req: WeightPatchRequest) -> Dict[str, Any]:
    session = await store.ensure_session(session_id)
    engine = WeightEngine.from_dict(session["weight_matrix"])
    change = engine.set_user_weight(
        scenario=req.scenario,
        core=req.core,
        weight=req.weight,
        locked=req.locked,
    )
    await store.save_session_state(
        session_id=session_id,
        weight_matrix_json=engine.to_json(),
    )
    if session_id in _orchestrators:
        _orchestrators[session_id].weight_engine = engine
    return {
        "session_id": session_id,
        "change": change,
        "weights": engine.to_dict(),
    }


# ----------------------------------------------------------------------
# Hot Memory
# ----------------------------------------------------------------------


@app.get("/api/sessions/{session_id}/memory")
async def get_memory(session_id: str) -> Dict[str, Any]:
    session = await store.ensure_session(session_id)
    return {
        "session_id": session_id,
        "memory": session["hot_memory"],
        "locked_memory_keys": session["model_map"].get("locked_memory_keys", []),
    }


@app.put("/api/sessions/{session_id}/memory")
async def put_memory(session_id: str, req: MemoryPutRequest) -> Dict[str, Any]:
    if not _validate_hot_memory(req.memory):
        raise HTTPException(
            status_code=422,
            detail="热记忆 JSON 必须包含完整的 6 栏结构：meta, profile, decisions, exact_entities, open_loops, timeline_index",
        )
    await store.save_session_state(
        session_id=session_id,
        hot_memory_json=json.dumps(req.memory, ensure_ascii=False),
    )
    if session_id in _orchestrators:
        _orchestrators[session_id].hot_memory = req.memory
    return {
        "session_id": session_id,
        "memory": req.memory,
    }


@app.patch("/api/sessions/{session_id}/memory/locks")
async def patch_memory_locks(session_id: str, req: MemoryLocksPatchRequest) -> Dict[str, Any]:
    cfg = await store.update_session_settings(
        session_id=session_id,
        locked_memory_keys=req.locked_memory_keys,
    )
    if session_id in _orchestrators:
        _orchestrators[session_id].model_map = cfg
        _orchestrators[session_id].locked_memory_keys = list(cfg["locked_memory_keys"])
    return {
        "session_id": session_id,
        "locked_memory_keys": cfg["locked_memory_keys"],
    }


# ----------------------------------------------------------------------
# Model Config
# ----------------------------------------------------------------------


@app.get("/api/sessions/{session_id}/config")
async def get_config(session_id: str) -> Dict[str, Any]:
    session = await store.ensure_session(session_id)
    mm = session["model_map"]
    return {
        "session_id": session_id,
        "model_map": mm,
        "eco_profile": mm.get("eco_profile", "balanced"),
        "budget_limit_cny": mm.get("budget_limit_cny"),
        "locked_memory_keys": mm.get("locked_memory_keys", []),
        "available_models": sorted(
            m for m in MODEL_PRICING_PER_1M.keys() if not m.startswith("mock:")
        ),
    }


@app.put("/api/sessions/{session_id}/config")
async def put_config(session_id: str, req: ModelConfigPutRequest) -> Dict[str, Any]:
    overrides: Dict[str, str] = {}
    if req.main:
        overrides["main"] = req.main.strip()
    if req.sub_a:
        overrides["sub_a"] = req.sub_a.strip()
    if req.sub_b:
        overrides["sub_b"] = req.sub_b.strip()

    kwargs: Dict[str, Any] = {"model_overrides": overrides or None}
    if req.eco_profile is not None:
        kwargs["eco_profile"] = req.eco_profile

    new_cfg = await store.update_session_settings(session_id=session_id, **kwargs)
    if session_id in _orchestrators:
        _orchestrators[session_id].model_map = new_cfg
        _orchestrators[session_id].eco_profile = new_cfg["eco_profile"]
    return {
        "session_id": session_id,
        "model_map": new_cfg,
        "eco_profile": new_cfg["eco_profile"],
    }


# ----------------------------------------------------------------------
# Declarative Plugins CRUD
# ----------------------------------------------------------------------


@app.get("/api/plugins")
async def list_plugins() -> Dict[str, Any]:
    plugins = await store.list_plugins(enabled_only=False)
    return {"plugins": plugins}


@app.post("/api/plugins", status_code=201)
async def create_plugin(req: PluginCreateRequest) -> Dict[str, Any]:
    try:
        plugin = await store.create_plugin(
            name=req.name,
            command=req.command,
            description=req.description,
            system_prompt=req.system_prompt,
            default_mode=req.default_mode,
            enabled=req.enabled,
        )
    except sqlite3.IntegrityError as exc:
        raise HTTPException(
            status_code=409,
            detail=f"插件命令 {req.command} 已存在",
        ) from exc
    return {"plugin": plugin}


@app.delete("/api/plugins/{plugin_id}")
async def delete_plugin(plugin_id: str) -> Dict[str, Any]:
    deleted = await store.delete_plugin(plugin_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="插件不存在")
    return {"deleted": True, "plugin_id": plugin_id}


if __name__ == "__main__":
    import uvicorn

    load_dotenv(dotenv_path=BASE_DIR / ".env", override=False)
    uvicorn.run(
        "server:app",
        host=os.getenv("HOST", "0.0.0.0"),
        port=int(os.getenv("PORT", "8000")),
        reload=False,
    )
