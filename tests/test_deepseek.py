import json

import httpx
import pytest
from pydantic import SecretStr

from content_pipeline.budget import RunBudget, run_budget
from content_pipeline.config import Settings
from content_pipeline.models import (
    LongReviewAssessment,
    ReviewAssessment,
    ScriptSegment,
    TopicDraft,
)
from content_pipeline.runtime import (
    LiveModel,
    ModelGateway,
    PipelineFailure,
    completion_limit,
    model_calls,
)


@pytest.mark.parametrize("role", ["topic", "script_segment"])
async def test_deepseek_env_drives_real_structured_http_request(tmp_path, role):
    """Use the real LangChain adapter/SDK; replace only the external HTTP boundary."""
    env_file = tmp_path / ".env"
    env_file.write_text(
        "LLM_PROVIDER=deepseek\nDEEPSEEK_API_KEY=fixture-only\nDEEPSEEK_MODEL=deepseek-flash\n",
        encoding="utf-8",
    )
    settings = Settings(_env_file=env_file, llm_mode="real", retry_delay_seconds=0)
    output = {
        "title": "科技内容测试",
        "target_audience": "普通观众",
        "expected_heat": "medium",
        "heat_basis": "模型估计",
        "recommendation_reason": "解释具体变化与适用场景",
        "core_idea": "演示操作步骤",
        "source_ids": ["test-1"],
    }
    schema, payload, context = TopicDraft, {"category": "科技"}, None
    invalid_output, maximum = {"title": output["title"]}, 1800
    if role == "script_segment":
        schema, payload, context = (
            ScriptSegment,
            {"duration_seconds": 60},
            {
                "target_duration_seconds": 60,
            },
        )
        output = {
            "shots": [
                {
                    "shot_number": 1,
                    "visual": "录屏",
                    "dialogue": "演示",
                    "duration_seconds": 60,
                    "bgm": "无",
                    "transition": "直切",
                    "purpose": "示例",
                }
            ],
            "exit_context": "延续同一个录屏界面",
            "factual_source_ids": ["test-1"],
        }
        invalid_output = {**output, "shots": [dict(output["shots"][0], duration_seconds=59)]}
        maximum = 2600
    requests = []

    def handler(request):
        requests.append(request)
        assert request.url.host == "api.deepseek.com"
        assert request.headers["authorization"] == "Bearer fixture-only"
        body = json.loads(request.content)
        assert body["model"] == "deepseek-flash"
        if role == "topic":
            assert body["tools"][0]["function"]["name"] == schema.__name__
        else:
            assert body["response_format"] == {"type": "json_object"} and "tools" not in body
        assert body["thinking"] == {"type": "disabled"}
        repair = role == "script_segment" and len(requests) > 1
        assert body["max_tokens"] == (640 if repair else maximum)
        arguments = output if len(requests) > 1 else invalid_output
        if repair:
            assert "镜头合计 59 秒，目标 60 秒" in body["messages"][-1]["content"]
            arguments = {"duration_updates": [{"local_index": 1, "duration_seconds": 60}]}
        message = {"role": "assistant", "content": json.dumps(arguments)}
        if role == "topic":
            message.update(
                content="",
                tool_calls=[
                    {
                        "id": "call-fixture",
                        "type": "function",
                        "function": {"name": schema.__name__, "arguments": json.dumps(arguments)},
                    }
                ],
            )
        return httpx.Response(
            200,
            json={
                "id": "fixture-completion",
                "object": "chat.completion",
                "created": 1,
                "model": "deepseek-flash",
                "usage": {
                    "prompt_tokens": 200,
                    "completion_tokens": 30,
                    "total_tokens": 230,
                    "completion_tokens_details": {"reasoning_tokens": 3},
                },
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": "tool_calls" if role == "topic" else "stop",
                        "message": message,
                    }
                ],
            },
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        backend = LiveModel(settings, http_async_client=client)
        entries = []
        token = model_calls.set(entries)
        budget = RunBudget(settings)
        budget_token = run_budget.set(budget)
        try:
            result, attempts = await ModelGateway(backend, settings).generate(
                role, schema, payload, validation_context=context
            )
        finally:
            run_budget.reset(budget_token)
            model_calls.reset(token)
    assert result.model_dump(include=set(output)) == output
    assert attempts == len(requests) == 2
    assert [row["outcome"] for row in entries] == ["schema_error", "ok"]
    assert [row["total_tokens"] for row in entries] == [230, 230]
    assert [row["reasoning_tokens"] for row in entries] == [3, 3]
    assert budget.report().reported_tokens == 460
    assert [row["model"] for row in entries] == ["deepseek-flash", "deepseek-flash"]
    assert backend.mode == "real"


async def test_deepseek_authentication_failure_never_uses_another_provider(settings):
    settings = settings.model_copy(
        update={
            "llm_provider": "deepseek",
            "deepseek_api_key": SecretStr("fixture-only"),
            "openai_api_key": SecretStr("must-not-be-used"),
        }
    )
    calls = []

    def handler(request):
        calls.append(request)
        assert request.url.host == "api.deepseek.com"
        return httpx.Response(
            401,
            json={
                "error": {
                    "message": "private provider body",
                    "type": "authentication_error",
                    "code": 401,
                }
            },
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        gateway = ModelGateway(LiveModel(settings, http_async_client=client), settings)
        with pytest.raises(PipelineFailure) as caught:
            await gateway.generate("topic", TopicDraft, {"category": "科技"})
    assert len(calls) == caught.value.error.attempts == 1
    assert caught.value.error.kind == "model"
    assert "HTTP 401" in caught.value.error.message
    assert "private provider body" not in caught.value.error.message


@pytest.mark.parametrize("role,maximum", [("review", 2100), ("review_long", 2300)])
async def test_review_validates_deepseek_json_output_without_tools(settings, role, maximum):
    settings = settings.model_copy(
        update={"llm_provider": "deepseek", "deepseek_api_key": SecretStr("fixture-only")}
    )
    dimensions = ["relevance", "structure", "logic", "pacing", "audience", "facts_safety"]
    response = {
        "dimensions": [{"dimension": key, "score": 4, "reason": "核验完成"} for key in dimensions],
        "issues": ["镜头7的数字缺乏依据"],
        "suggestions": [],
        "overall_reason": "有一处待修",
    }
    if role == "review_long":
        response["issue_locations"] = [{"issue_number": 1, "scope": "local", "shot_numbers": [7]}]
    schema = LongReviewAssessment if role == "review_long" else ReviewAssessment
    requested = []

    def handler(request):
        body = json.loads(request.content)
        assert body["response_format"] == {"type": "json_object"}
        assert "tools" not in body
        assert body["thinking"] == {"type": "disabled"} and body["max_tokens"] == maximum
        requested.append(body)
        answer = response
        if len(requested) == 1:
            answer = {
                **response,
                "dimensions": [
                    {**response["dimensions"][0], "score_note": "unexpected"},
                    *response["dimensions"][1:],
                ],
            }
        else:
            assert "不添加额外键" in body["messages"][-1]["content"]
        return httpx.Response(
            200,
            json={
                "id": "test",
                "object": "chat.completion",
                "created": 1,
                "model": "deepseek-flash",
                "usage": {"prompt_tokens": 200, "completion_tokens": 50, "total_tokens": 250},
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": "stop",
                        "message": {"role": "assistant", "content": json.dumps(answer)},
                    }
                ],
            },
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        gateway = ModelGateway(LiveModel(settings, http_async_client=client), settings)
        budget = RunBudget(settings)
        budget_token = run_budget.set(budget)
        try:
            result, attempts = await gateway.generate(role, schema, {})
        finally:
            run_budget.reset(budget_token)
    assert attempts == len(requested) == 2 and budget.report().reported_tokens == 500
    assert result.issues == response["issues"]
    if role == "review_long":
        assert result.issue_locations[0].shot_numbers == [7]


@pytest.mark.parametrize(("with_usage", "truncations"), [(True, 1), (False, 1), (True, 2)])
async def test_sdk_completion_length_settles_before_a_compact_retry(
    settings, with_usage, truncations
):
    settings = settings.model_copy(
        update={
            "llm_provider": "deepseek",
            "deepseek_api_key": SecretStr("fixture-only"),
        }
    )
    requests = []
    answer = {
        "dimensions": [
            {"dimension": name, "score": 4, "reason": "核验完成"}
            for name in ("relevance", "structure", "logic", "pacing", "audience", "facts_safety")
        ],
        "issues": [],
        "suggestions": [],
        "overall_reason": "通过",
    }

    def handler(request):
        body = json.loads(request.content)
        requests.append(body)
        truncated = len(requests) <= truncations
        response = {
            "id": "test",
            "object": "chat.completion",
            "created": 1,
            "model": "deepseek-flash",
            "choices": [
                {
                    "index": 0,
                    "finish_reason": "length" if truncated else "stop",
                    "message": {
                        "role": "assistant",
                        "content": ('{"dimensions":[' if truncated else json.dumps(answer)),
                    },
                }
            ],
        }
        if not truncated:
            response["usage"] = {"prompt_tokens": 200, "completion_tokens": 50, "total_tokens": 250}
        elif with_usage:
            maximum = body["max_tokens"]
            response["usage"] = {
                "prompt_tokens": 200,
                "completion_tokens": maximum,
                "total_tokens": 200 + maximum,
                "completion_tokens_details": {"reasoning_tokens": 300},
            }
        return httpx.Response(200, json=response)

    payload = {"script": {"shots": [{}] * 6}, "prior_blockers": [{"id": "ISSUE-001"}]}
    calls = []
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        budget = RunBudget(settings)
        ledger_token = run_budget.set(budget)
        calls_token = model_calls.set(calls)
        try:
            result, attempts = await ModelGateway(
                LiveModel(settings, http_async_client=client), settings
            ).generate("review", ReviewAssessment, payload)
        finally:
            model_calls.reset(calls_token)
            run_budget.reset(ledger_token)
    cap = completion_limit("review", payload)
    assert result.overall_reason == "通过" and attempts == truncations + 1
    assert requests[0]["max_tokens"] == cap == 3040
    assert requests[1]["max_tokens"] == cap
    if truncations == 2:
        assert requests[2]["max_tokens"] == cap + 700
    assert "output_recovery" in requests[1]["messages"][-1]["content"]
    assert calls[0]["outcome"] == "output_truncated_error" and calls[0]["finish_reason"] == "length"
    assert calls[1]["retry_kind"] == "output_truncated"
    report = budget.report()
    assert report.reported_tokens == ((cap + 200) * truncations + 250 if with_usage else 250)
    assert report.unreported_calls == (0 if with_usage else 1)
    assert report.unreported_reserved_tokens == (0 if with_usage else calls[0]["reserved_tokens"])
    assert report.reserved_tokens == 0
    assert calls[0]["reasoning_tokens"] == (300 if with_usage else None)


async def test_api_timeout_is_bounded_and_keeps_unknown_usage(settings):
    settings = settings.model_copy(
        update={
            "llm_provider": "deepseek",
            "deepseek_api_key": SecretStr("fixture-only"),
            "max_model_attempts": 2,
        }
    )

    def handler(request):
        raise httpx.ReadTimeout("private connection", request=request)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        gateway = ModelGateway(LiveModel(settings, http_async_client=client), settings)
        budget = RunBudget(settings)
        token = run_budget.set(budget)
        try:
            with pytest.raises(PipelineFailure) as failure:
                await gateway.generate("review", ReviewAssessment, {})
        finally:
            run_budget.reset(token)
    assert failure.value.error.kind == "model" and failure.value.error.attempts == 2
    assert "private connection" not in failure.value.error.message
    report = budget.report()
    assert report.unreported_calls == 2 and report.unreported_reserved_tokens > 0
    assert report.reported_tokens is None and report.reserved_tokens == 0


async def test_context_limit_is_distinct_and_not_retried(settings):
    settings = settings.model_copy(
        update={
            "llm_provider": "deepseek",
            "deepseek_api_key": SecretStr("fixture-only"),
        }
    )

    def handler(request):
        return httpx.Response(
            400,
            json={"error": {"code": "context_length_exceeded", "message": "private request body"}},
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        gateway = ModelGateway(LiveModel(settings, http_async_client=client), settings)
        with pytest.raises(PipelineFailure) as failure:
            await gateway.generate("review", ReviewAssessment, {})
    assert failure.value.error.kind == "context_limit"
    assert failure.value.error.attempts == 1
    assert "private request body" not in failure.value.error.message


def test_deepseek_missing_key_does_not_use_openai_credential(settings):
    settings = settings.model_copy(
        update={
            "llm_provider": "deepseek",
            "deepseek_api_key": None,
            "openai_api_key": SecretStr("must-not-be-used"),
        }
    )
    with pytest.raises(ValueError, match="DEEPSEEK_API_KEY"):
        LiveModel(settings)
