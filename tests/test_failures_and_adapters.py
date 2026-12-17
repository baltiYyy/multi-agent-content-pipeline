import json

import httpx
import pytest
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda
from openai import AuthenticationError
from pydantic import SecretStr

from content_pipeline.agents import TopicAgent
from content_pipeline.mock import MockModel
from content_pipeline.models import ContentRequest, TopicDraft
from content_pipeline.runtime import LiveModel, ModelGateway
from content_pipeline.search import MockSearch, SearchService, TavilySearch
from content_pipeline.workflow import ContentPipeline


async def test_search_transport_failure_is_bounded(settings):
    class BrokenSearch(MockSearch):
        calls = 0

        async def search(self, category, query):
            self.calls += 1
            raise httpx.ConnectError("simulated outage, private body")

    provider = BrokenSearch()
    result = await ContentPipeline(settings, search_provider=provider).run(
        ContentRequest(category="汽车"),
    )
    assert result["status"] == "failed"
    queries = result["search_trace"].queries
    assert len(queries) == 3 and all(query.attempts == 2 for query in queries)
    assert provider.calls == result["execution"]["budget"]["search_calls"] == 6
    assert result["errors"][0].kind == "tool"
    assert "private body" not in result["errors"][0].message
    assert result["topic"] is None


@pytest.mark.parametrize("role", ["topic", "script", "review", "distribution"])
async def test_invalid_model_output_is_bounded(settings, role):
    class InvalidModel(MockModel):
        calls = 0

        async def ainvoke(self, called_role, schema, payload):
            if called_role == role:
                self.calls += 1
                return {"unexpected": "field"}
            return await super().ainvoke(called_role, schema, payload)

    backend = InvalidModel()
    state = await ContentPipeline(settings, backend=backend).run(ContentRequest(category="科技"))
    assert state["status"] == "failed"
    assert all(error.kind == "schema" and error.attempts == 3 for error in state["errors"])
    assert backend.calls == (9 if role == "distribution" else 3)
    assert state["distribution"] is None


async def test_invalid_source_reference_fails_business_boundary(settings):
    class InventedSource(MockModel):
        def output(self, role, payload):
            result = super().output(role, payload)
            if role == "topic":
                result["source_ids"] = ["invented"]
            return result

    state = await ContentPipeline(settings, backend=InventedSource()).run(
        ContentRequest(category="科技"),
    )
    assert state["status"] == "failed"
    assert state["errors"][0].kind == "schema"
    assert state["errors"][0].attempts == 3
    assert state["execution"]["calls"][-1]["validation_errors"][0]["field"] == "source_ids"


async def test_model_transient_error_recovers(settings):
    class Transient(MockModel):
        calls = 0

        async def ainvoke(self, role, schema, payload):
            if role == "topic":
                self.calls += 1
                if self.calls == 1:
                    raise httpx.ConnectError("outage")
            return await super().ainvoke(role, schema, payload)

    state = await ContentPipeline(settings, backend=Transient()).run(
        ContentRequest(category="科技")
    )
    assert state["status"] == "succeeded"
    assert next(e for e in state["events"] if e.node == "topic").attempts == 2
    assert not state["errors"]


async def test_authentication_error_does_not_retry(settings):
    class Unauthorized(MockModel):
        calls = 0

        async def ainvoke(self, role, schema, payload):
            self.calls += 1
            response = httpx.Response(401, request=httpx.Request("POST", "https://example.invalid"))
            raise AuthenticationError("sensitive body", response=response, body=None)

    backend = Unauthorized()
    state = await ContentPipeline(settings, backend=backend).run(ContentRequest(category="科技"))
    assert state["status"] == "failed" and backend.calls == 1
    assert state["errors"][0].kind == "model"
    assert "sensitive" not in state["errors"][0].message


async def test_schema_feedback_retries_invalid_script(settings):
    class BadTiming(MockModel):
        calls = 0
        received_feedback = False

        async def ainvoke(self, role, schema, payload):
            if role == "script":
                self.calls += 1
                if self.calls == 1:
                    result = self.output(role, payload)
                    result["shots"][0]["duration_seconds"] += 1
                    return result
                self.received_feedback = "validation_feedback" in payload
            return await super().ainvoke(role, schema, payload)

    backend = BadTiming()
    state = await ContentPipeline(settings, backend=backend).run(ContentRequest(category="美食"))
    assert state["status"] == "succeeded" and backend.received_feedback
    assert len(state["scripts"]) == 1 and state["review_attempts"] == 1
    assert next(e for e in state["events"] if e.node == "script").attempts == 2


@pytest.mark.parametrize("status_code,expected_attempts", [(401, 1), (402, 1), (429, 2), (500, 2)])
async def test_real_search_http_error_policy(settings, status_code, expected_attempts):
    from pydantic import SecretStr

    settings = settings.model_copy(update={"tavily_api_key": SecretStr("test-only")})
    calls = []

    def handler(request):
        calls.append(request)
        return httpx.Response(status_code, json={"error": "simulated"})

    provider = TavilySearch(settings, httpx.MockTransport(handler))
    state = await ContentPipeline(settings, search_provider=provider).run(
        ContentRequest(category="科技"),
    )
    assert state["status"] == "failed"
    queries = state["search_trace"].queries
    assert all(query.attempts == expected_attempts for query in queries)
    assert len(calls) == expected_attempts * len(queries)
    assert state["topic"] is None


@pytest.mark.parametrize("results,expected_attempts", [([], 2), ([{"title": "missing fields"}], 1)])
async def test_empty_or_malformed_search_response(settings, results, expected_attempts):
    from pydantic import SecretStr

    settings = settings.model_copy(update={"tavily_api_key": SecretStr("test-only")})
    provider = TavilySearch(
        settings,
        httpx.MockTransport(
            lambda _: httpx.Response(200, json={"results": results}),
        ),
    )
    state = await ContentPipeline(settings, search_provider=provider).run(
        ContentRequest(category="科技"),
    )
    assert state["status"] == "failed"
    assert state["errors"][0].attempts == expected_attempts


async def test_tavily_request_mapping_without_live_network(settings):
    from pydantic import SecretStr

    settings = settings.model_copy(
        update={
            "tavily_api_key": SecretStr("test-only"),
            "tavily_include_domains": ["aws.amazon.com"],
        }
    )

    def handler(request):
        assert request.headers["Authorization"] == "Bearer test-only"
        body = json.loads(request.content)
        assert body["time_range"] == "week" and body["topic"] == "news"
        assert body["include_domains"] == ["aws.amazon.com"]
        assert body["include_raw_content"] == "markdown"
        assert body["search_depth"] == "advanced"
        return httpx.Response(
            200,
            json={
                "results": [
                    {
                        "title": "合成 HTTP 测试数据",
                        "url": "https://example.invalid/transport-fixture",
                        "content": "仅导航栏与网站目录",
                        "raw_content": (
                            "Cookie 设置与偏好\n登录控制台\n\n"
                            "官方文章正文：AI协作平台承接执行、交接和审批流程。\n\n"
                            "Privacy Policy\n关注我们并注册获取更多无关网站内容。"
                        ),
                        "published_date": "2026-11-01",
                    }
                ]
            },
        )

    service = SearchService(TavilySearch(settings, httpx.MockTransport(handler)), settings)
    bundle, attempts = await service.search("科技", "科技新闻")
    assert attempts == 1 and bundle.provider == "tavily"
    assert bundle.mode == "real" and bundle.sources[0].is_mock is False
    assert bundle.sources[0].published_at == "2026-11-01"
    assert bundle.sources[0].snippet.startswith("官方文章正文")
    assert "Cookie" not in bundle.sources[0].snippet
    assert "无关网站内容" not in bundle.sources[0].snippet


async def test_live_model_structured_adapter_without_api(monkeypatch, settings):
    from pydantic import SecretStr

    settings = settings.model_copy(update={"openai_api_key": SecretStr("test-only")})
    payload = {
        "request": ContentRequest(category="科技"),
        "search": await MockSearch().search("科技", "科技新闻"),
    }
    output = MockModel().output(
        "topic",
        {
            "request": payload["request"].model_dump(),
            "search": payload["search"].model_dump(),
        },
    )

    class FakeChat:
        def __init__(self, **kwargs):
            assert kwargs["max_retries"] == 0
            assert kwargs["timeout"] == settings.timeout_seconds

        def with_structured_output(self, schema, method, include_raw, max_tokens):
            assert schema is TopicDraft and method == "json_schema" and include_raw
            assert max_tokens == 1800
            return RunnableLambda(
                lambda _: {
                    "parsed": schema.model_validate(output),
                    "raw": AIMessage(content=""),
                    "parsing_error": None,
                }
            )

    monkeypatch.setattr("content_pipeline.runtime.ChatOpenAI", FakeChat)
    gateway = ModelGateway(LiveModel(settings), settings)
    value, attempts = await gateway.generate("topic", TopicDraft, payload)
    assert value.title == output["title"] and attempts == 1


def test_missing_real_credentials_fail_before_network(settings):
    with pytest.raises(ValueError, match="OPENAI_API_KEY"):
        LiveModel(settings.model_copy(update={"openai_api_key": None}))
    with pytest.raises(ValueError, match="TAVILY_API_KEY"):
        TavilySearch(settings.model_copy(update={"tavily_api_key": None}))


async def test_news_query_excludes_script_production_instructions(settings):
    settings = settings.model_copy(update={"tavily_api_key": SecretStr("test-only")})
    queries = []

    def handler(request):
        query = json.loads(request.content)["query"]
        queries.append(query)
        return httpx.Response(
            200,
            json={
                "results": [
                    {
                        "title": "科技新闻测试来源",
                        "url": "https://example.invalid/news",
                        "content": "人工智能和消费科技相关新闻测试素材",
                    }
                ]
            },
        )

    agent = TopicAgent(
        ModelGateway(MockModel(), settings),
        SearchService(TavilySearch(settings, httpx.MockTransport(handler)), settings),
    )
    brief = "制作60秒分镜，使用BGM并根据审核反馈修改，禁止编造功能。"
    topic, _ = await agent.run(ContentRequest(category="科技", brief=brief), "test-run")
    assert topic.source_ids == ["tavily-1"]
    assert "科技" in queries[0]
    assert brief not in queries[0]
    assert "分镜" not in queries[0] and "BGM" not in queries[0]
