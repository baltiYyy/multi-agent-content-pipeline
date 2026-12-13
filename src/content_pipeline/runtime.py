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

from .budget import BudgetExceeded, run_budget, within_budget
from .calibration import ESTIMATOR, TokenCalibration
from .config import Settings
from .models import ErrorInfo
from .prompts import PROMPTS

T = TypeVar("T", bound=BaseModel)
model_calls: ContextVar[list[dict] | None] = ContextVar("model_calls", default=None)
output_limit: ContextVar[int | None] = ContextVar("output_limit", default=None)
_COMPLETION_LIMITS = {
    "search_plan": 900,
    "topic": 1800,
    "review": 2100,
    "distribution": 1600,
    "script_outline": 1800,
}
_AGENT_FOR_TASK = {"search_plan": "topic", "script_outline": "script", "script_segment": "script"}


def estimate_input(role, schema, payload):
    messages = PROMPTS[role].format_messages(context=json_data(payload, compact=True))
    blocks = [str(message.content) for message in messages]
    blocks.append(json_data(schema.model_json_schema(), compact=True))
    # Reserve 1.5 tokens per non-ASCII character and one per pair of ASCII bytes,
    # plus framing overhead. Provider usage is authoritative after the response.
    characters = "".join(blocks)
    ascii_count = sum(character.isascii() for character in characters)
    non_ascii_count = len(characters) - ascii_count
    return (3 * non_ascii_count + ascii_count + 1) // 2 + 512


def completion_limit(role, payload):
    if role == "script":
        return min(12_000, 1100 + 34 * payload["topic"]["recommended_duration_seconds"])
    if role == "script_segment":
        return 1100 + 34 * payload["duration_seconds"]
    return _COMPLETION_LIMITS[role]


def json_data(value: Any, *, compact: bool = False) -> str:
    def encode(item: Any) -> Any:
        if isinstance(item, BaseModel):
            return item.model_dump(mode="json")
        if isinstance(item, datetime):
            return item.isoformat()
        raise TypeError(f"Cannot encode {type(item).__name__}")

    return json.dumps(
        value, ensure_ascii=False, default=encode, separators=(",", ":") if compact else None
    )


class PipelineFailure(Exception):
    def __init__(self, error: ErrorInfo):
        super().__init__(error.message)
        self.error = error


class ModelBackend(Protocol):
    mode: str

    async def ainvoke(self, role: str, schema: type[T], payload: dict) -> Any: ...


class StructuredModel(Protocol):
    @property
    def mode(self) -> str: ...

    async def generate(
        self, role: str, schema: type[T], payload: dict, *, validation_context: dict | None = None
    ) -> tuple[T, int]: ...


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
        options = {"max_tokens": limit} if (limit := output_limit.get()) is not None else {}
        model = chat.with_structured_output(schema, method=self.method, include_raw=True, **options)
        reply = await (PROMPTS[role] | model).ainvoke({"context": json_data(payload, compact=True)})
        return ModelReply(**reply)


class ModelGateway:
    def __init__(self, backend: ModelBackend, settings: Settings):
        self.backend = backend
        self.settings = settings
        directory = (
            settings.token_history_dir
            if self.mode == "real"
            and getattr(backend, "name", None)
            and settings.token_calibration_enabled
            else None
        )
        self.history_directory = directory
        self._calibration = ContextVar("token_calibration", default=None)

    @property
    def mode(self) -> str:
        return self.backend.mode

    @asynccontextmanager
    async def session(self):
        token = self._calibration.set(TokenCalibration(self.history_directory))
        try:
            async with getattr(self.backend, "session", nullcontext)():
                yield
        finally:
            self._calibration.reset(token)

    async def _attempt(self, role, schema, payload, attempt, calls, entry):
        budget = run_budget.get()
        metered = budget is not None and self.mode != "mock"
        reservation = None
        dispatched = False
        limit = None
        if metered:
            baseline = estimate_input(role, schema, payload)
            calibration = self._calibration.get() or TokenCalibration(self.history_directory)
            estimate = calibration.estimate(getattr(self.backend, "name", ""), role, baseline)
            entry.update(
                estimator_version=ESTIMATOR,
                base_input_token_estimate=baseline,
                input_token_estimate=estimate.tokens,
                input_estimate_basis=estimate.basis,
                input_estimate_factor=estimate.factor,
                input_estimate_samples=estimate.samples,
            )
            reservation = await budget.reserve_model(
                role,
                attempt,
                estimate.tokens,
                completion_limit(role, payload),
                base_input_estimate=baseline,
                input_estimate_basis=estimate.basis,
            )
            limit = reservation.output_limit
            entry.update(output_token_limit=limit, reserved_tokens=reservation.tokens)
        start = perf_counter()
        token = output_limit.set(limit)
        try:
            scope = (
                within_budget(budget, budget.remaining_time(role, attempt - 1), role, attempt)
                if budget is not None
                else nullcontext()
            )
            async with scope:
                if calls is not None:
                    entry["call"] = len(calls) + 1
                    calls.append(entry)
                dispatched = True
                raw = await self.backend.ainvoke(role, schema, payload)
            if isinstance(raw, ModelReply):
                usage = raw.raw.usage_metadata or {}
                total = usage.get("total_tokens")
                inputs, outputs = usage.get("input_tokens"), usage.get("output_tokens")
                if total is None and type(inputs) is int and type(outputs) is int:
                    total = inputs + outputs
                entry.update(
                    model=raw.raw.response_metadata.get("model_name"),
                    input_tokens=inputs,
                    output_tokens=outputs,
                    total_tokens=total if type(total) is int and total >= 0 else None,
                )
            return raw
        except BudgetExceeded as exc:
            entry["outcome"] = exc.error.kind
            raise
        finally:
            output_limit.reset(token)
            entry["elapsed_seconds"] = round(perf_counter() - start, 3)
            if reservation is not None:
                await budget.settle_model(
                    reservation, entry["total_tokens"], node=role, dispatched=dispatched
                )

    async def generate(
        self, role: str, schema: type[T], payload: dict, *, validation_context: dict | None = None
    ) -> tuple[T, int]:
        current = dict(payload)
        calls = model_calls.get()
        for attempt in range(1, self.settings.max_model_attempts + 1):
            entry = {
                "agent": _AGENT_FOR_TASK.get(role, role),
                "task": role,
                "attempt": attempt,
                "platform": current.get("platform"),
                "mode": self.mode,
                "model": None,
                "input_tokens": None,
                "output_tokens": None,
                "total_tokens": None,
                "outcome": "interrupted",
            }
            try:
                raw = await self._attempt(role, schema, current, attempt, calls, entry)
                if isinstance(raw, ModelReply):
                    if raw.parsing_error:
                        raise raw.parsing_error
                    raw = raw.parsed
                if isinstance(raw, str):
                    value = schema.model_validate_json(raw, context=validation_context)
                else:
                    value = schema.model_validate(raw, context=validation_context)
                entry["outcome"] = "ok"
                return value, attempt
            except (ValidationError, OutputParserException) as exc:
                error_name = type(exc).__name__
                kind, retryable = "schema", True
                current["validation_feedback"] = (
                    "上一输出未通过 Schema 校验，请检查必填字段、允许类型、章节数、时长合计和序号。"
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
            # Error messages deliberately omit provider bodies, headers and user data.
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
            delay = self.settings.retry_delay_seconds * attempt
            if budget := run_budget.get():
                async with within_budget(
                    budget, budget.remaining_time(role, attempt), role, attempt
                ):
                    await asyncio.sleep(delay)
            else:
                await asyncio.sleep(delay)
        raise AssertionError("unreachable")
