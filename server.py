"""FastAPI service for Tri-Core AI with SSE streaming, REST APIs, and declarative plugins."""

from __future__ import annotations

import json
import os
import re
import sqlite3
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Dict, Literal, Optional

from dotenv import load_dotenv, set_key
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, StreamingResponse
from pydantic import BaseModel, ConfigDict, Field, field_validator

from llm_client import MODEL_PRICING_PER_1M, PROVIDER_DEFAULTS, MultiProviderLLMClient
from orchestrator import MemoryPolicy, RunMode, TriCoreOrchestrator, _validate_hot_memory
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
    title="Tri-Core AI",
    description="面向自主学习的低成本多核异构智能体协同与分层记忆助学系统",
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
    plugin_command: Optional[str] = None
    user_feedback: Optional[str] = None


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

    main: str = Field(..., min_length=3, max_length=120)
    sub_a: str = Field(..., min_length=3, max_length=120)
    sub_b: str = Field(..., min_length=3, max_length=120)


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


class ProviderKeyUpdate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    provider: Literal["deepseek", "openai", "qwen", "kimi", "gemini"]
    api_key: str = Field(..., min_length=1, max_length=512)
    base_url: Optional[str] = Field(default=None, max_length=512)
    session_id: Optional[str] = None
    auto_map_models: bool = True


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


@app.get("/api/sessions")
async def list_sessions() -> Dict[str, Any]:
    sessions = await store.list_sessions(limit=30)
    return {"sessions": sessions}


@app.get("/api/sessions/{session_id}/turns")
async def get_session_turns(session_id: str) -> Dict[str, Any]:
    turns = await store.get_cold_turns(session_id)
    return {"session_id": session_id, "turns": turns}


@app.get("/api/keys")
async def get_api_keys_status() -> Dict[str, Any]:
    providers_out: Dict[str, Dict[str, Any]] = {}
    any_configured = False
    for prov in ("deepseek", "openai", "qwen", "kimi", "gemini"):
        cfg = PROVIDER_DEFAULTS[prov]
        raw_key = ""
        for env_name in cfg["api_key_envs"]:
            val = os.getenv(env_name, "").strip()
            if val:
                raw_key = val
                break
        configured = bool(raw_key)
        if configured:
            any_configured = True
        base_url = os.getenv(cfg["base_url_env"], cfg["default_base_url"]) or cfg["default_base_url"]
        providers_out[prov] = {
            "configured": configured,
            "masked_key": _mask_secret(raw_key),
            "base_url": base_url,
            "default_base_url": cfg["default_base_url"],
            "recommended_models": PROVIDER_RECOMMENDED_MAPS[prov],
        }
    return {
        "any_configured": any_configured,
        "providers": providers_out,
    }


@app.put("/api/keys")
async def update_api_key(req: ProviderKeyUpdate) -> Dict[str, Any]:
    cfg = PROVIDER_DEFAULTS[req.provider]
    primary_key_env = cfg["api_key_envs"][0]
    _persist_env_var(primary_key_env, req.api_key.strip())

    if req.base_url and req.base_url.strip():
        _persist_env_var(cfg["base_url_env"], req.base_url.strip())

    applied_model_map: Optional[Dict[str, str]] = None
    if req.auto_map_models:
        rec = dict(PROVIDER_RECOMMENDED_MAPS[req.provider])
        _persist_env_var("DEFAULT_MAIN_MODEL", rec["main"])
        _persist_env_var("DEFAULT_SUB_A_MODEL", rec["sub_a"])
        _persist_env_var("DEFAULT_SUB_B_MODEL", rec["sub_b"])
        applied_model_map = rec
        if req.session_id:
            await store.save_session_state(
                session_id=req.session_id,
                model_map_json=json.dumps(rec, ensure_ascii=False),
            )
            if req.session_id in _orchestrators:
                _orchestrators[req.session_id].model_map = rec

    status = await get_api_keys_status()
    return {
        "saved": True,
        "provider": req.provider,
        "applied_model_map": applied_model_map,
        **status,
    }


# ----------------------------------------------------------------------
# SSE Streaming Chat
# ----------------------------------------------------------------------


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


# ----------------------------------------------------------------------
# Model Config
# ----------------------------------------------------------------------


@app.get("/api/sessions/{session_id}/config")
async def get_config(session_id: str) -> Dict[str, Any]:
    session = await store.ensure_session(session_id)
    return {
        "session_id": session_id,
        "model_map": session["model_map"],
        "available_models": sorted(
            m for m in MODEL_PRICING_PER_1M.keys() if not m.startswith("mock:")
        ),
    }


@app.put("/api/sessions/{session_id}/config")
async def put_config(session_id: str, req: ModelConfigPutRequest) -> Dict[str, Any]:
    new_map = {"main": req.main.strip(), "sub_a": req.sub_a.strip(), "sub_b": req.sub_b.strip()}
    await store.save_session_state(
        session_id=session_id,
        model_map_json=json.dumps(new_map, ensure_ascii=False),
    )
    if session_id in _orchestrators:
        _orchestrators[session_id].model_map = new_map
    return {
        "session_id": session_id,
        "model_map": new_map,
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
