import json

import httpx
import pytest
from pydantic import SecretStr

from content_pipeline.budget import RunBudget, run_budget
from content_pipeline.config import Settings
from content_pipeline.models import ScriptSegment, TopicDraft
from content_pipeline.runtime import LiveModel, ModelGateway, PipelineFailure, model_calls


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
        maximum = 3140
    requests = []

    def handler(request):
        requests.append(request)
        assert request.url.host == "api.deepseek.com"
        assert request.headers["authorization"] == "Bearer fixture-only"
        body = json.loads(request.content)
        assert body["model"] == "deepseek-flash"
        assert body["tools"][0]["function"]["name"] == schema.__name__
        assert body["thinking"] == {"type": "disabled"}
        assert body["max_tokens"] == maximum
        arguments = output if len(requests) > 1 else invalid_output
        return httpx.Response(
            200,
            json={
                "id": "fixture-completion",
                "object": "chat.completion",
                "created": 1,
                "model": "deepseek-flash",
                "usage": {"prompt_tokens": 200, "completion_tokens": 30, "total_tokens": 230},
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": "tool_calls",
                        "message": {
                            "role": "assistant",
                            "content": "",
                            "tool_calls": [
                                {
                                    "id": "call-fixture",
                                    "type": "function",
                                    "function": {
                                        "name": schema.__name__,
                                        "arguments": json.dumps(arguments),
                                    },
                                }
                            ],
                        },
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
