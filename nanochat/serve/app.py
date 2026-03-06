"""
FastAPI application for the nanochat serving system.
"""
from __future__ import annotations

import asyncio
import json
import logging
import subprocess
import time
from contextlib import asynccontextmanager

import torch
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse

from nanochat.common import autodetect_device_type, compute_init
from nanochat.serve.config import ServeConfig
from nanochat.serve.state import ServerState, ServerStatus
from nanochat.serve.registry import ModelRegistry
from nanochat.serve.model_worker import ModelWorker
from nanochat.serve.metrics import MetricsCollector
from nanochat.serve.schemas import (
    HealthResponse,
    ModelListResponse,
    CheckpointEntry,
    ModelInfoResponse,
    LoadModelRequest,
    LoadModelResponse,
    UnloadModelResponse,
    GenerateRequest,
    GenerateResponse,
    ChatRequest,
    ChatMessage,
    ChatCompletionResponse,
    MetricsResponse,
)

logger = logging.getLogger(__name__)

# These are set by create_app() before the lifespan runs.
_config: ServeConfig = ServeConfig()
_device: torch.device = torch.device("cpu")
_device_type: str = "cpu"
_ptdtype: torch.dtype = torch.bfloat16

# Cached at startup
_git_sha: str = ""
_server_version: str = "0.1.0"


def _resolve_git_sha() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL, text=True,
        ).strip()
    except Exception:
        return "unknown"


def _get_gpu_stats() -> dict:
    if not torch.cuda.is_available():
        return {}
    try:
        free, total = torch.cuda.mem_get_info()
        used = total - free
        # utilization: fraction of memory in use as a rough proxy
        utilization = (used / total * 100) if total > 0 else 0.0
        return {
            "memory_used_mb": round(used / 1048576, 1),
            "memory_total_mb": round(total / 1048576, 1),
            "utilization_pct": round(utilization, 1),
        }
    except Exception:
        return {}


def create_app(config: ServeConfig) -> FastAPI:
    """Create and configure the FastAPI app."""
    global _config, _device, _device_type, _ptdtype, _git_sha
    _config = config
    _git_sha = _resolve_git_sha()

    # Compute init
    device_type = autodetect_device_type() if config.device_type == "" else config.device_type
    _, _, _, _, device = compute_init(device_type)
    _device = device
    _device_type = device_type
    _ptdtype = torch.float32 if config.dtype == "float32" else torch.bfloat16

    application = FastAPI(title="nanochat serve", lifespan=_lifespan)
    application.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # Register routes
    application.get("/v1/health")(health)
    application.get("/v1/models")(list_models)
    application.post("/v1/models/load")(load_model)
    application.post("/v1/models/unload")(unload_model)
    application.get("/v1/info")(model_info)
    application.post("/v1/generate")(generate)
    application.post("/v1/chat/completions")(chat_completions)
    application.get("/v1/metrics")(get_metrics)

    return application


@asynccontextmanager
async def _lifespan(app: FastAPI):
    # Init shared objects
    app.state.server_state = ServerState()
    app.state.registry = ModelRegistry()
    app.state.worker = ModelWorker(_device, _device_type, _ptdtype)
    app.state.metrics = MetricsCollector()

    # Optional startup model load
    if _config.startup_source:
        await _do_load(
            app,
            _config.startup_source,
            _config.startup_model_tag or None,
            _config.startup_step or None,
        )

    logger.info(f"nanochat serve ready at http://{_config.host}:{_config.port}")
    yield


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

async def _do_load(app: FastAPI, source: str, model_tag: str | None, step: int | None):
    """Resolve checkpoint and load model. Updates server state."""
    state: ServerState = app.state.server_state
    registry: ModelRegistry = app.state.registry
    worker: ModelWorker = app.state.worker

    # Resolve checkpoint
    if step and model_tag:
        ckpt = registry.get_checkpoint(source, model_tag, step)
    else:
        ckpt = registry.get_latest(source, model_tag or None)

    if ckpt is None:
        msg = f"No checkpoint found for source={source} tag={model_tag} step={step}"
        await state.set_error(msg)
        raise HTTPException(status_code=404, detail=msg)

    # Unload if currently loaded
    if worker.is_loaded:
        worker.unload()

    await state.set_loading()
    try:
        loop = asyncio.get_running_loop()
        await loop.run_in_executor(None, worker.load_sync, ckpt.checkpoint_dir, ckpt.step)
        await state.set_ready(ckpt.source, ckpt.model_tag, ckpt.step)
    except Exception as e:
        await state.set_error(str(e))
        raise HTTPException(status_code=500, detail=f"Failed to load model: {e}")


def _clamp(value, lo, hi):
    return max(lo, min(hi, value))


def _resolve_gen_params(temperature=None, top_k=None, max_tokens=None):
    """Apply defaults and clamp to abuse limits."""
    temp = temperature if temperature is not None else _config.temperature
    tk = top_k if top_k is not None else _config.top_k
    mt = max_tokens if max_tokens is not None else _config.max_tokens
    temp = _clamp(temp, 0.0, _config.max_temperature)
    tk = _clamp(tk, 0, _config.max_top_k)
    mt = _clamp(mt, 1, _config.max_max_tokens)
    return temp, tk, mt


def _validate_chat_messages(messages: list[ChatMessage]):
    if not messages:
        raise HTTPException(status_code=400, detail="At least one message is required")
    if len(messages) > _config.max_messages_per_request:
        raise HTTPException(status_code=400, detail=f"Too many messages (max {_config.max_messages_per_request})")
    total = 0
    for i, m in enumerate(messages):
        if not m.content:
            raise HTTPException(status_code=400, detail=f"Message {i} has empty content")
        if len(m.content) > _config.max_message_length:
            raise HTTPException(status_code=400, detail=f"Message {i} too long (max {_config.max_message_length} chars)")
        if m.role not in ("user", "assistant"):
            raise HTTPException(status_code=400, detail=f"Message {i} invalid role '{m.role}' (must be user or assistant)")
        total += len(m.content)
    if total > _config.max_total_conversation_length:
        raise HTTPException(status_code=400, detail=f"Total conversation too long (max {_config.max_total_conversation_length} chars)")


def _require_ready(app: FastAPI):
    state: ServerState = app.state.server_state
    if not state.is_ready:
        raise HTTPException(status_code=503, detail=f"Model not ready (status: {state.status.value})")


def _build_chat_tokens(worker: ModelWorker, messages: list[ChatMessage]) -> list[int]:
    """Build token sequence from chat messages — same format as chat_web.py."""
    tok = worker.tokenizer
    bos = tok.get_bos_token_id()
    user_start = tok.encode_special("<|user_start|>")
    user_end = tok.encode_special("<|user_end|>")
    assistant_start = tok.encode_special("<|assistant_start|>")
    assistant_end = tok.encode_special("<|assistant_end|>")

    tokens = [bos]
    for m in messages:
        if m.role == "user":
            tokens.append(user_start)
            tokens.extend(tok.encode(m.content))
            tokens.append(user_end)
        elif m.role == "assistant":
            tokens.append(assistant_start)
            tokens.extend(tok.encode(m.content))
            tokens.append(assistant_end)
    tokens.append(assistant_start)
    return tokens


def _get_model_meta(app: FastAPI) -> dict:
    """Build model info dict for metrics."""
    state: ServerState = app.state.server_state
    worker: ModelWorker = app.state.worker
    info = worker.get_model_info() if worker.is_loaded else {}
    return {
        "source": state.loaded_source,
        "tag": state.loaded_model_tag,
        "step": state.loaded_step,
        "num_parameters": info.get("num_parameters", 0),
    }


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------


async def health(request: Request):
    """Health check — always responds, even during loading."""
    state: ServerState = request.app.state.server_state
    return HealthResponse(
        status=state.status.value,
        loaded_source=state.loaded_source,
        loaded_model_tag=state.loaded_model_tag,
        loaded_step=state.loaded_step,
        error=state.error_message,
    )


async def list_models(request: Request):
    registry: ModelRegistry = request.app.state.registry
    checkpoints = registry.scan_all()
    return ModelListResponse(
        checkpoints=[
            CheckpointEntry(source=c.source, model_tag=c.model_tag, step=c.step)
            for c in checkpoints
        ]
    )


async def load_model(body: LoadModelRequest, request: Request):
    state: ServerState = request.app.state.server_state
    async with state.lifecycle_lock:
        await _do_load(
            request.app,
            body.source,
            body.model_tag or None,
            body.step or None,
        )
    return LoadModelResponse(
        status="loaded",
        source=state.loaded_source,
        model_tag=state.loaded_model_tag,
        step=state.loaded_step,
    )


async def unload_model(request: Request):
    state: ServerState = request.app.state.server_state
    worker: ModelWorker = request.app.state.worker
    async with state.lifecycle_lock:
        worker.unload()
        await state.set_empty()
    return UnloadModelResponse(status="unloaded")


async def model_info(request: Request):
    state: ServerState = request.app.state.server_state
    worker: ModelWorker = request.app.state.worker
    if not state.is_ready:
        return ModelInfoResponse(status=state.status.value)
    info = worker.get_model_info()
    return ModelInfoResponse(
        status=state.status.value,
        source=state.loaded_source,
        model_tag=state.loaded_model_tag,
        step=state.loaded_step,
        **info,
    )


async def generate(body: GenerateRequest, request: Request):
    _require_ready(request.app)
    worker: ModelWorker = request.app.state.worker
    metrics: MetricsCollector = request.app.state.metrics

    temp, tk, mt = _resolve_gen_params(body.temperature, body.top_k, body.max_tokens)

    # Tokenize prompt
    bos = worker.tokenizer.get_bos_token_id()
    tokens = worker.tokenizer.encode(body.prompt, prepend=bos)
    input_token_count = len(tokens)

    metrics.enter_queue()

    if body.stream:
        async def sse_stream():
            metrics.leave_queue()
            metrics.start_request()
            t0 = time.monotonic()
            tokens_generated = 0
            ttft_ms = 0.0
            try:
                async for chunk in worker.generate_stream(tokens, temp, tk, mt, body.seed):
                    if "token" in chunk:
                        yield f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n"
                    if "done" in chunk:
                        tokens_generated = chunk["tokens_generated"]
                        ttft_ms = chunk["ttft_ms"]
                        yield f"data: {json.dumps(chunk)}\n\n"
                elapsed_ms = (time.monotonic() - t0) * 1000
                metrics.record(elapsed_ms, tokens_generated,
                               ttft_ms=ttft_ms, input_tokens=input_token_count)
            except Exception:
                metrics.record_error()
                raise
            finally:
                metrics.end_request()

        return StreamingResponse(sse_stream(), media_type="text/event-stream")
    else:
        metrics.leave_queue()
        metrics.start_request()
        try:
            t0 = time.monotonic()
            result = await worker.generate_all(tokens, temp, tk, mt, body.seed)
            elapsed_ms = (time.monotonic() - t0) * 1000
            metrics.record(elapsed_ms, result["tokens_generated"],
                           ttft_ms=result["ttft_ms"], input_tokens=input_token_count)
            return GenerateResponse(
                text=result["text"],
                tokens_generated=result["tokens_generated"],
                elapsed_ms=result["elapsed_ms"],
            )
        except Exception:
            metrics.record_error()
            raise
        finally:
            metrics.end_request()


async def chat_completions(body: ChatRequest, request: Request):
    _require_ready(request.app)
    _validate_chat_messages(body.messages)
    worker: ModelWorker = request.app.state.worker
    metrics: MetricsCollector = request.app.state.metrics

    temp, tk, mt = _resolve_gen_params(body.temperature, body.top_k, body.max_tokens)
    tokens = _build_chat_tokens(worker, body.messages)
    input_token_count = len(tokens)

    metrics.enter_queue()

    if body.stream:
        async def sse_stream():
            metrics.leave_queue()
            metrics.start_request()
            t0 = time.monotonic()
            tokens_generated = 0
            ttft_ms = 0.0
            try:
                async for chunk in worker.generate_stream(tokens, temp, tk, mt, body.seed):
                    if "token" in chunk:
                        yield f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n"
                    if "done" in chunk:
                        tokens_generated = chunk["tokens_generated"]
                        ttft_ms = chunk["ttft_ms"]
                        yield f"data: {json.dumps(chunk)}\n\n"
                elapsed_ms = (time.monotonic() - t0) * 1000
                metrics.record(elapsed_ms, tokens_generated,
                               ttft_ms=ttft_ms, input_tokens=input_token_count)
            except Exception:
                metrics.record_error()
                raise
            finally:
                metrics.end_request()

        return StreamingResponse(sse_stream(), media_type="text/event-stream")
    else:
        metrics.leave_queue()
        metrics.start_request()
        try:
            t0 = time.monotonic()
            result = await worker.generate_all(tokens, temp, tk, mt, body.seed)
            elapsed_ms = (time.monotonic() - t0) * 1000
            metrics.record(elapsed_ms, result["tokens_generated"],
                           ttft_ms=result["ttft_ms"], input_tokens=input_token_count)
            return ChatCompletionResponse(
                text=result["text"],
                tokens_generated=result["tokens_generated"],
                elapsed_ms=result["elapsed_ms"],
            )
        except Exception:
            metrics.record_error()
            raise
        finally:
            metrics.end_request()


async def get_metrics(request: Request):
    metrics: MetricsCollector = request.app.state.metrics
    snap = metrics.snapshot()
    snap["gpu"] = _get_gpu_stats()
    snap["model"] = _get_model_meta(request.app)
    snap["server"] = {"version": _server_version, "git_sha": _git_sha}
    return MetricsResponse(**snap)
