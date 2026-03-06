"""
GPU model lifecycle: load, unload, generate.
"""
from __future__ import annotations

import asyncio
import logging
import random
import time
import json
import torch
from contextlib import nullcontext
from typing import AsyncGenerator

from nanochat.checkpoint_manager import build_model
from nanochat.engine import Engine

logger = logging.getLogger(__name__)


class ModelWorker:

    def __init__(self, device: torch.device, device_type: str, dtype: torch.dtype):
        self.device = device
        self.device_type = device_type
        self.dtype = dtype
        self.engine: Engine | None = None
        self.tokenizer = None
        self.meta_data: dict | None = None
        self.autocast_ctx = (
            torch.amp.autocast(device_type=device_type, dtype=dtype)
            if device_type == "cuda"
            else nullcontext()
        )
        self._gen_semaphore = asyncio.Semaphore(1)

    @property
    def is_loaded(self) -> bool:
        return self.engine is not None

    def load_sync(self, checkpoint_dir: str, step: int):
        """Blocking model load — run in executor."""
        logger.info(f"Loading model from {checkpoint_dir} step {step} onto {self.device}")
        model, tokenizer, meta_data = build_model(checkpoint_dir, step, self.device, phase="eval")
        self.engine = Engine(model, tokenizer)
        self.tokenizer = tokenizer
        self.meta_data = meta_data
        logger.info("Model loaded successfully")

    def unload(self):
        """Free GPU memory."""
        if self.engine is not None:
            del self.engine.model
            del self.engine
            self.engine = None
            self.tokenizer = None
            self.meta_data = None
            if self.device_type == "cuda":
                torch.cuda.empty_cache()
            logger.info("Model unloaded, GPU memory freed")

    def get_model_info(self) -> dict:
        """Return info about the loaded model."""
        if self.engine is None:
            return {}
        config = self.engine.model.config
        num_params = sum(p.numel() for p in self.engine.model.parameters())
        return {
            "config": {
                "sequence_len": config.sequence_len,
                "vocab_size": config.vocab_size,
                "n_layer": config.n_layer,
                "n_head": config.n_head,
                "n_kv_head": config.n_kv_head,
                "n_embd": config.n_embd,
            },
            "num_parameters": num_params,
            "device": str(self.device),
        }

    async def generate_stream(
        self,
        tokens: list[int],
        temperature: float = 0.8,
        top_k: int = 50,
        max_tokens: int = 512,
        seed: int | None = None,
    ) -> AsyncGenerator[dict, None]:
        """Async generator yielding token dicts. Serialized by semaphore."""
        assert self.engine is not None, "No model loaded"
        if seed is None:
            seed = random.randint(0, 2**31 - 1)

        async with self._gen_semaphore:
            assistant_end = self.tokenizer.encode_special("<|assistant_end|>")
            bos = self.tokenizer.get_bos_token_id()

            accumulated_tokens = []
            last_clean_text = ""
            tokens_generated = 0
            ttft_ms = 0.0
            input_token_count = len(tokens)
            t0 = time.monotonic()

            with self.autocast_ctx:
                for token_column, token_masks in self.engine.generate(
                    tokens,
                    num_samples=1,
                    max_tokens=max_tokens,
                    temperature=temperature,
                    top_k=top_k,
                    seed=seed,
                ):
                    token = token_column[0]
                    if token == assistant_end or token == bos:
                        break

                    accumulated_tokens.append(token)
                    tokens_generated += 1

                    if tokens_generated == 1:
                        ttft_ms = (time.monotonic() - t0) * 1000

                    current_text = self.tokenizer.decode(accumulated_tokens)

                    if not current_text.endswith("\ufffd"):
                        new_text = current_text[len(last_clean_text):]
                        if new_text:
                            yield {"token": new_text}
                            last_clean_text = current_text

                    # Yield control every 8 tokens for event loop responsiveness
                    if tokens_generated % 8 == 0:
                        await asyncio.sleep(0)

            elapsed_ms = (time.monotonic() - t0) * 1000
            yield {
                "done": True,
                "tokens_generated": tokens_generated,
                "input_tokens": input_token_count,
                "ttft_ms": round(ttft_ms, 1),
                "elapsed_ms": round(elapsed_ms, 1),
            }

    async def generate_all(
        self,
        tokens: list[int],
        temperature: float = 0.8,
        top_k: int = 50,
        max_tokens: int = 512,
        seed: int | None = None,
    ) -> dict:
        """Non-streaming: returns dict with text, tokens_generated, elapsed_ms, ttft_ms, input_tokens."""
        parts = []
        result = {"tokens_generated": 0, "elapsed_ms": 0.0, "ttft_ms": 0.0, "input_tokens": 0}
        async for chunk in self.generate_stream(tokens, temperature, top_k, max_tokens, seed):
            if "token" in chunk:
                parts.append(chunk["token"])
            if "done" in chunk:
                result["tokens_generated"] = chunk["tokens_generated"]
                result["elapsed_ms"] = chunk["elapsed_ms"]
                result["ttft_ms"] = chunk["ttft_ms"]
                result["input_tokens"] = chunk["input_tokens"]
        result["text"] = "".join(parts)
        return result
