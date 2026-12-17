"""Small model gateway: LangChain structured output, bounded retries, safe errors."""

from __future__ import annotations

import asyncio
import json
import re
from contextlib import asynccontextmanager, nullcontext
from contextvars import ContextVar
from dataclasses import dataclass
from datetime import datetime
from functools import partial
from time import perf_counter
from typing import Any, Protocol, TypeVar

import httpx
from langchain_core.exceptions import OutputParserException
from langchain_core.messages import AIMessage, SystemMessage
from langchain_deepseek import ChatDeepSeek
from langchain_openai import ChatOpenAI
from openai import (
    APIConnectionError,
    APIStatusError,
    APITimeoutError,
    ContentFilterFinishReasonError,
    LengthFinishReasonError,
    RateLimitError,
)
from pydantic import BaseModel, Field, ValidationError
from pydantic_core import PydanticCustomError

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
    "review_long": 2300,
    "distribution": 1600,
    "script_outline": 1400,
    "script_segment_timing": 640,
}
_REVIEW_OUTPUT_MAX = 7200
_RECOVERY_OUTPUT_MAX = 12_000
_COMPACT_RESPONSE = (
    "上一响应被截断。按原 Schema 返回完整、紧凑的 JSON，省略重复说明。"
    "保留全部必填字段及任务要求，必填数组无可选内容时返回空数组。"
)
_AGENT_FOR_TASK = {
    "search_plan": "topic",
    "script_outline": "script",
    "script_segment": "script",
    "script_segment_timing": "script",
    "review_long": "review",
}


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


_JSON_FENCE = re.compile(r"^\`\`\`(?:json)?\s*(.*?)\s*\`\`\`$", re.S | re.I)
_SHOT_SOURCE_ALIASES = ("evidence", "via")
_DIAGNOSTIC_LOCATIONS = {
    "reported_duration_mismatch": "total_duration_seconds",
    "target_duration_mismatch": "shots.duration_seconds",
    "shot_sequence": "shots.shot_number",
    "chapter_count_mismatch": "chapters",
    "chapter_text_limit": "shots",
    "source_ids_invalid": "factual_source_ids",
    "topic_source_ids": "source_ids",
    "topic_source_anchor": "source_ids.0",
    "shot_timing_repair": "duration_updates",
    "unrelated_shots_changed": "shots",
}
_SAFE_FIELD_PARTS = set(
    "shots title visual dialogue duration_seconds total_duration_seconds shot_number bgm "
    "transition purpose exit_context factual_source_ids chapters continuity duration_weight "
    "goal dimensions score reason issues critical_issues suggestions overall_reason "
    "issue_locations issue_number scope shot_numbers chapter_numbers intents query kind "
    "issue_grades severity prior_id verified_resolutions issue_id "
    "recommendation_reason heat_basis expected_heat core_idea source_ids "
    "target_audience hook ending tags description publishing_advice content_format "
    "duration_updates local_index via evidence score_note".split()
)


def validation_details(exc) -> list[dict]:
    if not isinstance(exc, ValidationError):
        return [{"field": "$", "type": "output_parser", "reason": "模型未返回可解析的结构化对象"}]
    details = []
    for item in exc.errors(include_url=False, include_input=False):
        code = item["type"]
        parts = [
            str(part) if type(part) is int or part in _SAFE_FIELD_PARTS else "<额外字段>"
            for part in item["loc"]
        ]
        field = ".".join(parts) or _DIAGNOSTIC_LOCATIONS.get(code, "$")
        if code in _DIAGNOSTIC_LOCATIONS:
            reason = item["msg"]
        elif code in {"model_type", "model_attributes_type"}:
            reason = "应为 JSON 对象，收到的格式不符"
        elif code == "json_invalid":
            reason = "响应为空、不完整或不是合法 JSON"
        elif code == "missing":
            reason = "缺少必填字段"
        elif code == "extra_forbidden":
            reason = "Schema 不允许此额外字段"
        elif code == "value_error":
            reason = "字段组合未通过业务校验"
        else:
            # Standard Pydantic messages are used only for known value/type
            # constraints. Other messages can contain model-controlled text.
            reason = {
                "string_type": "必须是字符串",
                "string_too_long": "超过字段长度上限",
                "string_too_short": "字段不能为空",
                "int_parsing": "必须是整数",
                "int_type": "必须是整数",
                "list_type": "必须是数组",
                "greater_than_equal": "数值低于下限",
                "less_than_equal": "数值高于上限",
                "literal_error": "不属于允许值",
                "too_short": "项目数量少于下限",
                "too_long": "项目数量超过上限",
            }.get(code, "字段类型或约束不匹配")
        details.append({"field": field, "type": code, "reason": reason})
    return details


def decode_output(raw):
    if not isinstance(raw, str):
        return raw
    raw = raw.strip()
    if match := _JSON_FENCE.fullmatch(raw):
        raw = match.group(1).strip()
    try:
        return json.loads(raw)
    except ValueError:
        # Keep the byte sequence for Pydantic's JSON error classification.
        return raw


def normalize_segment(raw, allowed_sources):
    if not isinstance(raw, dict):
        return raw, []
    raw = dict(raw)
    fixes = []
    if "total_duration_seconds" in raw:
        raw.pop("total_duration_seconds")
        fixes.append("total_duration_seconds:derived")
    shots = raw.get("shots")
    if not isinstance(shots, list):
        return raw, fixes
    normalized = []
    for index, shot in enumerate(shots, 1):
        if not isinstance(shot, dict):
            normalized.append(shot)
            continue
        shot = dict(shot)
        if shot.get("shot_number") != index:
            shot["shot_number"] = index
            fixes.append(f"shots.{index - 1}.shot_number:derived")
        for key in _SHOT_SOURCE_ALIASES:
            # Only discard a redundant recognized ID. Free text or an
            # unrecognized reference remains a real validation failure.
            value = shot.get(key)
            refs = value if isinstance(value, list) else [value]
            chapter_refs = raw.get("factual_source_ids")
            if (
                key in shot
                and isinstance(chapter_refs, list)
                and refs
                and all(
                    isinstance(ref, str)
                    and ref in chapter_refs
                    and (allowed_sources is None or ref in allowed_sources)
                    for ref in refs
                )
            ):
                shot.pop(key)
                fixes.append(f"shots.{index - 1}.{key}:redundant_source_id")
        normalized.append(shot)
    raw["shots"] = normalized
    return raw, fixes


class DurationRepair(BaseModel):
    # No shot text or citations can be changed by this envelope.
    model_config = {"extra": "forbid", "strict": True}

    class Update(BaseModel):
        model_config = {"extra": "forbid", "strict": True}
        local_index: int = Field(ge=1)
        duration_seconds: int = Field(ge=1)

    duration_updates: list[Update] = Field(min_length=1)


def apply_duration_repair(raw, draft):
    repair = (
        DurationRepair.model_validate_json(raw)
        if isinstance(raw, str)
        else DurationRepair.model_validate(raw)
    )
    indices = [update.local_index for update in repair.duration_updates]
    if len(set(indices)) != len(indices) or max(indices) > len(draft["shots"]):
        raise ValidationError.from_exception_data(
            "DurationRepair",
            [
                {
                    "type": PydanticCustomError(
                        "shot_timing_repair", "镜头序号必须唯一且存在于当前章"
                    ),
                    "loc": ("duration_updates",),
                    "input": None,
                }
            ],
        )
    shots = [dict(shot) for shot in draft["shots"]]
    for update in repair.duration_updates:
        shot = shots[update.local_index - 1]
        shot["duration_seconds"] = update.duration_seconds
    return {**draft, "shots": shots}


def completion_limit(role, payload):
    if role == "script":
        return min(12_000, 1100 + 34 * payload["topic"]["recommended_duration_seconds"])
    if role == "script_segment":
        return 800 + 30 * payload["duration_seconds"]
    if role in {"review", "review_long"}:
        script = payload.get("script") or {}
        return min(
            _REVIEW_OUTPUT_MAX,
            _COMPLETION_LIMITS[role]
            + 120 * len(script.get("shots", []))
            + 80 * len(script.get("chapters", []))
            + 220 * len(payload.get("prior_blockers", []))
            + (260 if payload.get("review_scope") == "global_consistency" else 0),
        )
    return _COMPLETION_LIMITS[role]


class OutputTruncated(Exception):
    """A provider signalled that this completion ended before it was complete."""


def record_usage(entry, *, model, finish, response_characters, inputs, outputs, total, reasoning):
    if total is None and type(inputs) is int and type(outputs) is int:
        total = inputs + outputs
    entry.update(
        model=model,
        finish_reason=finish,
        response_characters=response_characters,
        input_tokens=inputs,
        output_tokens=outputs,
        reasoning_tokens=reasoning if type(reasoning) is int and reasoning >= 0 else None,
        total_tokens=total if type(total) is int and total >= 0 else None,
    )


def record_truncated_usage(entry, exc: LengthFinishReasonError):
    completion = exc.completion
    choice = next(
        (choice for choice in completion.choices if choice.finish_reason == "length"), None
    )
    content = choice.message.content if choice else None
    characters = len(content) if isinstance(content, str) else None
    if choice and choice.message.tool_calls:
        characters = (characters or 0) + sum(
            len(call.function.arguments)
            for call in choice.message.tool_calls
            if call.type == "function"
        )
    usage = completion.usage
    if usage is not None or entry["total_tokens"] is None:
        details = usage.completion_tokens_details if usage else None
        record_usage(
            entry,
            model=completion.model,
            finish="length",
            response_characters=characters,
            inputs=usage.prompt_tokens if usage else None,
            outputs=usage.completion_tokens if usage else None,
            total=usage.total_tokens if usage else None,
            reasoning=details.reasoning_tokens if details else None,
        )
    else:
        entry["finish_reason"] = "length"


def reply_characters(message: AIMessage) -> int | None:
    parts = (
        [message.content]
        if isinstance(message.content, str)
        else [
            block if isinstance(block, str) else block.get("text", "") for block in message.content
        ]
    )
    for call in message.tool_calls + message.invalid_tool_calls:
        args = call.get("args")
        if args is not None:
            parts.append(args if isinstance(args, str) else json_data(args, compact=True))
    return sum(len(part) for part in parts if isinstance(part, str)) if parts else None


def is_context_limit(exc: APIStatusError) -> bool:
    if exc.status_code not in {400, 413, 422}:
        return False
    if exc.code in {"context_length_exceeded", "context_window_exceeded", "prompt_too_long"}:
        return True
    body = exc.body
    if isinstance(body, dict):
        body = body.get("error", body)
    if isinstance(body, dict):
        body = body.get("message", "")
    message = str(body)
    lowered = message.lower()
    return any(
        term in lowered
        for term in (
            "maximum context length",
            "context length exceeded",
            "exceeds the context window",
            "context window exceeded",
        )
    )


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
        self.provider = settings.llm_provider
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
        json_roles = {
            "review",
            "review_long",
            "script_outline",
            "script_segment",
            "script_segment_timing",
        }
        if self.provider == "deepseek" and role in json_roles:
            messages = PROMPTS[role].format_messages(context=json_data(payload, compact=True))
            messages.insert(
                1,
                SystemMessage(
                    content=(
                        "只返回一个 JSON 对象，严格遵守以下字段定义，不添加额外字段。"
                        + json_data(schema.model_json_schema(), compact=True)
                    )
                ),
            )
            raw = await chat.ainvoke(messages, response_format={"type": "json_object"}, **options)
            return ModelReply(raw.content if isinstance(raw.content, str) else "", raw, None)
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

    async def _attempt(
        self, role, schema, payload, attempt, calls, entry, *, budget_role, headroom
    ):
        budget = run_budget.get()
        metered = budget is not None and self.mode != "mock"
        reservation = None
        dispatched = False
        limit = completion_limit(role, payload) if self.mode != "mock" else None
        if limit is not None and headroom:
            ceiling = (
                _REVIEW_OUTPUT_MAX if role in {"review", "review_long"} else (_RECOVERY_OUTPUT_MAX)
            )
            limit = max(limit, min(ceiling, limit + headroom))
        entry["planned_output_token_limit"] = limit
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
                budget_role,
                attempt,
                estimate.tokens,
                limit,
                base_input_estimate=baseline,
                input_estimate_basis=estimate.basis,
            )
            limit = reservation.output_limit
            entry["reserved_tokens"] = reservation.tokens
        entry["output_token_limit"] = limit
        start = perf_counter()
        token = output_limit.set(limit)
        try:
            scope = (
                within_budget(
                    budget, budget.remaining_time(budget_role, attempt - 1), budget_role, attempt
                )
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
                record_usage(
                    entry,
                    model=raw.raw.response_metadata.get("model_name"),
                    finish=raw.raw.response_metadata.get("finish_reason"),
                    response_characters=reply_characters(raw.raw),
                    inputs=usage.get("input_tokens"),
                    outputs=usage.get("output_tokens"),
                    reasoning=(usage.get("output_token_details") or {}).get("reasoning"),
                    total=usage.get("total_tokens"),
                )
                if isinstance(raw.parsing_error, LengthFinishReasonError):
                    raise raw.parsing_error
                if entry["finish_reason"] == "length":
                    raise OutputTruncated
            return raw
        except LengthFinishReasonError as exc:
            record_truncated_usage(entry, exc)
            raise OutputTruncated from None
        except BudgetExceeded as exc:
            entry["outcome"] = exc.error.kind
            raise
        finally:
            output_limit.reset(token)
            entry["elapsed_seconds"] = round(perf_counter() - start, 3)
            if reservation is not None:
                await budget.settle_model(
                    reservation, entry["total_tokens"], node=budget_role, dispatched=dispatched
                )

    async def generate(
        self, role: str, schema: type[T], payload: dict, *, validation_context: dict | None = None
    ) -> tuple[T, int]:
        current = dict(payload)
        calls = model_calls.get()
        timing_draft = None
        retry_kind = None
        headroom = 0
        compact_output = False
        for attempt in range(1, self.settings.max_model_attempts + 1):
            entry = {
                "agent": _AGENT_FOR_TASK.get(role, role),
                "task": role,
                "chapter_index": payload.get("chapter_index"),
                "review_scope": payload.get("review_scope"),
                "attempt": attempt,
                "retry_kind": retry_kind,
                "platform": current.get("platform"),
                "mode": self.mode,
                "model": None,
                "input_tokens": None,
                "output_tokens": None,
                "reasoning_tokens": None,
                "total_tokens": None,
                "outcome": "interrupted",
            }
            if role in {"review", "review_long"}:
                script = current.get("script") or {}
                entry.update(
                    review_shots=len(script.get("shots", [])),
                    review_chapters=len(script.get("chapters", [])),
                    prior_blockers=len(current.get("prior_blockers", [])),
                )
            raw = None
            try:
                request_role, request_schema, request_payload = role, schema, current
                if timing_draft is not None:
                    request_role, request_schema = "script_segment_timing", DurationRepair
                    request_payload = {
                        "duration_seconds": payload["duration_seconds"],
                        "shots": [
                            {
                                "local_index": index,
                                "duration_seconds": shot["duration_seconds"],
                                "minimum_seconds_for_dialogue": (len(shot["dialogue"]) + 5) // 6,
                            }
                            for index, shot in enumerate(timing_draft["shots"], 1)
                        ],
                        "validation_feedback": current["validation_feedback"],
                    }
                    entry["repair"] = "duration_only"
                    entry["calibration_task"] = request_role
                if compact_output:
                    note = _COMPACT_RESPONSE
                    if role in {"review", "review_long"}:
                        note += "保留审核分级、全部阻断问题及依据，复审仍须引用当前稿。"
                    request_payload = {**request_payload, "output_recovery": note}
                raw = await self._attempt(
                    request_role,
                    request_schema,
                    request_payload,
                    attempt,
                    calls,
                    entry,
                    budget_role=role,
                    headroom=headroom,
                )
                if isinstance(raw, ModelReply):
                    reply = raw
                    if reply.parsing_error:
                        raise reply.parsing_error
                    raw = reply.parsed
                    if (
                        raw is None
                        and not reply.raw.invalid_tool_calls
                        and not reply.raw.tool_calls
                    ):
                        raw = reply.raw.content
                raw = decode_output(raw)
                if timing_draft is not None:
                    raw = apply_duration_repair(raw, timing_draft)
                if role == "script_segment":
                    raw, fixes = normalize_segment(
                        raw, (validation_context or {}).get("source_ids")
                    )
                    if fixes:
                        entry["normalizations"] = fixes
                if isinstance(raw, str):
                    value = schema.model_validate_json(raw, context=validation_context)
                else:
                    value = schema.model_validate(raw, context=validation_context)
                if timing_draft is not None and any(
                    len(shot.dialogue) > 6 * shot.duration_seconds
                    for shot, original in zip(value.shots, timing_draft["shots"], strict=True)
                    if shot.duration_seconds != original["duration_seconds"]
                ):
                    raise ValidationError.from_exception_data(
                        "DurationRepair",
                        [
                            {
                                "type": PydanticCustomError(
                                    "shot_timing_repair", "调整后的镜头时长不足以容纳保留台词"
                                ),
                                "loc": ("duration_updates",),
                                "input": None,
                            }
                        ],
                    )
                entry["outcome"] = "ok"
                return value, attempt
            except OutputTruncated:
                error_name = "finish_reason=length，单次输出达到长度限制"
                kind, retryable = "output_truncated", True
                if compact_output or (
                    attempt + 1 == self.settings.max_model_attempts
                    and entry["output_token_limit"] == entry["planned_output_token_limit"]
                ):
                    headroom += 700
                compact_output = True
            except (ValidationError, OutputParserException) as exc:
                error_name = type(exc).__name__
                kind, retryable = "schema", True
                details = validation_details(exc)
                entry["validation_errors"] = details
                if (
                    role == "script_segment"
                    and isinstance(raw, dict)
                    and {detail["type"] for detail in details} == {"target_duration_mismatch"}
                ):
                    context = {**(validation_context or {}), "target_duration_seconds": None}
                    timing_draft = schema.model_validate(raw, context=context).model_dump(
                        exclude={"total_duration_seconds"}
                    )
                elif timing_draft is not None and not all(
                    detail["field"].startswith("duration_updates") for detail in details
                ):
                    timing_draft = None
                summary = "；".join(
                    f"{detail['field']}：{detail['reason']}" for detail in details[:8]
                )
                current["validation_feedback"] = f"请修正上一响应：{summary}。"
                if role in {"review", "review_long"}:
                    current["validation_feedback"] += (
                        "六维只填 dimension、score、reason，各出现一次，不添加额外键。"
                        "issue_grades 按 issues 逐项编号，核验结果填写已有 issue_id。"
                    )
            except (
                APIConnectionError,
                APITimeoutError,
                RateLimitError,
                httpx.TransportError,
                TimeoutError,
            ) as exc:
                error_name = type(exc).__name__
                kind, retryable = "model", True
            except APIStatusError as exc:
                error_name = f"{type(exc).__name__}, HTTP {exc.status_code}"
                if is_context_limit(exc):
                    error_name += "，模型上下文长度超限"
                    kind, retryable = "context_limit", False
                else:
                    kind, retryable = "model", exc.status_code >= 500 or exc.status_code == 429
            except ContentFilterFinishReasonError:
                error_name = "服务商内容过滤"
                kind, retryable = "model", False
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
            retry_kind = kind
            delay = self.settings.retry_delay_seconds * attempt
            if budget := run_budget.get():
                async with within_budget(
                    budget, budget.remaining_time(role, attempt), role, attempt
                ):
                    await asyncio.sleep(delay)
            else:
                await asyncio.sleep(delay)
        raise AssertionError("unreachable")
