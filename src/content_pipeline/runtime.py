"""Small model gateway: LangChain structured output, bounded retries, safe errors."""

from __future__ import annotations

import asyncio
import json
from contextlib import asynccontextmanager, nullcontext
from contextvars import ContextVar
from dataclasses import dataclass
from datetime import datetime
from functools import partial
from time import perf_counter
from typing import Any, Protocol, TypeVar

import httpx
from langchain_core.exceptions import OutputParserException
from langchain_core.messages import AIMessage
from langchain_deepseek import ChatDeepSeek
from langchain_openai import ChatOpenAI
from openai import APIConnectionError, APIStatusError, APITimeoutError, RateLimitError
from pydantic import BaseModel, ValidationError

from .config import Settings
from .models import ErrorInfo
from .prompts import PROMPTS

T = TypeVar("T", bound=BaseModel)
model_calls: ContextVar[list[dict] | None] = ContextVar("model_calls", default=None)


def json_data(value: Any) -> str:
    def encode(item: Any) -> Any:
        if isinstance(item, BaseModel):
            return item.model_dump(mode="json")
        if isinstance(item, datetime):
            return item.isoformat()
        raise TypeError(f"Cannot encode {type(item).__name__}")

    return json.dumps(value, ensure_ascii=False, default=encode)


class PipelineFailure(Exception):
    def __init__(self, error: ErrorInfo):
        super().__init__(error.message)
        self.error = error


class ModelBackend(Protocol):
    mode: str

    async def ainvoke(self, role: str, schema: type[T], payload: dict) -> Any: ...


@dataclass
class ModelReply:
    parsed: Any
    raw: AIMessage
    parsing_error: Exception | None


class LiveModel:
    mode = "real"

    def __init__(self, settings: Settings, *, http_async_client: httpx.AsyncClient | None = None):
        self._timeout = settings.timeout_seconds
        self._http_client = http_async_client
        self._chat = ContextVar("chat_session", default=None)
        options = {"timeout": self._timeout, "max_retries": 0}
        self.method = settings.structured_output_method
        if settings.llm_provider == "deepseek":
            if not settings.deepseek_api_key or not settings.deepseek_api_key.get_secret_value():
                raise ValueError("DeepSeek 真实模型需要配置 DEEPSEEK_API_KEY")
            if self.method == "auto":
                self.method = "function_calling"
            if self.method != "function_calling":
                raise ValueError(
                    "DeepSeek 请配置 STRUCTURED_OUTPUT_METHOD=auto 或 function_calling"
                )
            self.name = settings.deepseek_model
            self._create_chat = partial(
                ChatDeepSeek,
                model=settings.deepseek_model,
                api_key=settings.deepseek_api_key.get_secret_value(),
                api_base=settings.deepseek_base_url,
                extra_body={"thinking": {"type": "disabled"}},
                **options,
            )
        else:
            if not settings.openai_api_key or not settings.openai_api_key.get_secret_value():
                raise ValueError("真实模型需要配置 OPENAI_API_KEY")
            self.method = "json_schema" if self.method == "auto" else self.method
            self.name = settings.openai_model
            self._create_chat = partial(
                ChatOpenAI,
                model=settings.openai_model,
                api_key=settings.openai_api_key.get_secret_value(),
                base_url=settings.openai_base_url,
                **options,
            )

    @asynccontextmanager
    async def session(self):
        # A Streamlit rerun can execute on a fresh event loop. Share connections only
        # within the current execution so resume never reuses a closed loop's socket.
        client_scope = (
            nullcontext(self._http_client)
            if self._http_client is not None
            else httpx.AsyncClient(timeout=self._timeout)
        )
        async with client_scope as client:
            chat = self._create_chat(http_async_client=client)
            token = self._chat.set(chat)
            try:
                yield chat
            finally:
                self._chat.reset(token)

    async def ainvoke(self, role: str, schema: type[T], payload: dict) -> ModelReply:
        if chat := self._chat.get():
            return await self._structured(chat, role, schema, payload)
        async with self.session() as chat:
            return await self._structured(chat, role, schema, payload)

    async def _structured(self, chat, role: str, schema: type[T], payload: dict) -> ModelReply:
        chain = PROMPTS[role] | chat.with_structured_output(
            schema, method=self.method, include_raw=True
        )
        reply = await chain.ainvoke({"context": json_data(payload)})
        return ModelReply(**reply)


class ModelGateway:
    def __init__(self, backend: ModelBackend, settings: Settings):
        self.backend = backend
        self.settings = settings

    @property
    def mode(self) -> str:
        return self.backend.mode

    async def generate(self, role: str, schema: type[T], payload: dict) -> tuple[T, int]:
        current = dict(payload)
        calls = model_calls.get()
        for attempt in range(1, self.settings.max_model_attempts + 1):
            entry = None
            start = perf_counter()
            if calls is not None:
                entry = {
                    "call": len(calls) + 1,
                    "agent": role,
                    "attempt": attempt,
                    "platform": current.get("platform"),
                    "mode": self.mode,
                    "model": None,
                    "input_tokens": None,
                    "output_tokens": None,
                    "total_tokens": None,
                    "outcome": "interrupted",
                }
                calls.append(entry)
            try:
                raw = await self.backend.ainvoke(role, schema, current)
                if isinstance(raw, ModelReply):
                    if entry is not None:
                        usage = raw.raw.usage_metadata or {}
                        entry.update(
                            model=raw.raw.response_metadata.get("model_name"),
                            input_tokens=usage.get("input_tokens"),
                            output_tokens=usage.get("output_tokens"),
                            total_tokens=usage.get("total_tokens"),
                        )
                    if raw.parsing_error:
                        raise raw.parsing_error
                    raw = raw.parsed
                if isinstance(raw, str):
                    value = schema.model_validate_json(raw)
                else:
                    value = schema.model_validate(raw)
                if entry is not None:
                    entry["outcome"] = "ok"
                return value, attempt
            except (ValidationError, OutputParserException) as exc:
                error_name = type(exc).__name__
                kind, retryable = "schema", True
                current["validation_feedback"] = (
                    "上一输出未通过 Schema 校验，请重新完整输出，检查必填字段、时长合计和序号。"
                )
            except (
                APIConnectionError,
                APITimeoutError,
                RateLimitError,
                httpx.TransportError,
            ) as exc:
                error_name = type(exc).__name__
                kind, retryable = "model", True
            except APIStatusError as exc:
                error_name = f"{type(exc).__name__}, HTTP {exc.status_code}"
                kind, retryable = "model", exc.status_code >= 500 or exc.status_code == 429
            finally:
                if entry is not None:
                    entry["elapsed_seconds"] = round(perf_counter() - start, 3)
            # Error messages deliberately omit provider bodies, headers and user data.
            if entry is not None:
                entry["outcome"] = f"{kind}_error"
            if not retryable or attempt == self.settings.max_model_attempts:
                raise PipelineFailure(
                    ErrorInfo(
                        node=role,
                        kind=kind,
                        attempts=attempt,
                        message=f"{role} 调用失败（{error_name}），已结束有限重试。",
                    )
                ) from None
            await asyncio.sleep(self.settings.retry_delay_seconds * attempt)
        raise AssertionError("unreachable")
