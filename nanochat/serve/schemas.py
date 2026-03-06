"""
Pydantic request/response models for the serve API.
"""
from __future__ import annotations

from pydantic import BaseModel
from typing import Optional


# --- Responses ---

class HealthResponse(BaseModel):
    status: str
    loaded_source: str = ""
    loaded_model_tag: str = ""
    loaded_step: int = 0
    error: str = ""


class CheckpointEntry(BaseModel):
    source: str
    model_tag: str
    step: int


class ModelListResponse(BaseModel):
    checkpoints: list[CheckpointEntry]


class ModelInfoResponse(BaseModel):
    status: str
    source: str = ""
    model_tag: str = ""
    step: int = 0
    config: dict = {}
    num_parameters: int = 0
    device: str = ""


class LoadModelResponse(BaseModel):
    status: str
    source: str
    model_tag: str
    step: int


class UnloadModelResponse(BaseModel):
    status: str


class GenerateResponse(BaseModel):
    text: str
    tokens_generated: int
    elapsed_ms: float = 0.0


class ChatCompletionResponse(BaseModel):
    text: str
    tokens_generated: int
    elapsed_ms: float = 0.0


class WindowStats(BaseModel):
    requests: int = 0
    tokens_generated: int = 0
    input_tokens: int = 0
    requests_per_second: float = 0.0
    tokens_per_second: float = 0.0
    latency_p50_ms: float = 0.0
    latency_p99_ms: float = 0.0
    ttft_avg_ms: float = 0.0
    ttft_p50_ms: float = 0.0
    ttft_p99_ms: float = 0.0
    avg_input_tokens: float = 0.0
    avg_output_tokens: float = 0.0


class MetricsResponse(BaseModel):
    # Totals
    uptime_seconds: float
    total_requests: int
    total_tokens_generated: int
    total_input_tokens: int = 0
    total_errors: int = 0
    # Current
    active_requests: int = 0
    queued_requests: int = 0
    # Averages over window
    requests_per_second: float
    tokens_per_second: float
    latency_p50_ms: float
    latency_p99_ms: float
    ttft_avg_ms: float = 0.0
    ttft_p50_ms: float = 0.0
    ttft_p99_ms: float = 0.0
    avg_input_tokens: float = 0.0
    avg_output_tokens: float = 0.0
    # Windowed
    windows: dict = {}
    # GPU
    gpu: dict = {}
    # Server info
    model: dict = {}
    server: dict = {}


class ErrorResponse(BaseModel):
    detail: str


# --- Requests ---

class LoadModelRequest(BaseModel):
    source: str  # "base", "sft", "rl"
    model_tag: str = ""  # empty => auto-detect largest
    step: int = 0  # 0 => latest


class ChatMessage(BaseModel):
    role: str
    content: str


class GenerateRequest(BaseModel):
    prompt: str
    temperature: Optional[float] = None
    top_k: Optional[int] = None
    max_tokens: Optional[int] = None
    stream: bool = True
    seed: Optional[int] = None


class ChatRequest(BaseModel):
    messages: list[ChatMessage]
    temperature: Optional[float] = None
    top_k: Optional[int] = None
    max_tokens: Optional[int] = None
    stream: bool = True
    seed: Optional[int] = None
