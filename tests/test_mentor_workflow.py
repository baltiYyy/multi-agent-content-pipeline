import asyncio
from datetime import timedelta

import pytest
from langchain_core.messages import AIMessage
from pydantic import ValidationError

from content_pipeline.mock import MockModel
from content_pipeline.models import ContentRequest, SearchPlan, utc_now
from content_pipeline.runtime import ModelReply
from content_pipeline.search import MockSearch
from content_pipeline.workflow import ContentPipeline


async def test_review_assigns_and_script_completes_versioned_revision(settings):
    pipeline = ContentPipeline(settings, mock_scenario="reject_once")
    state = await pipeline.run(ContentRequest(category="科技"))

    assert state["status"] == "succeeded"
    (task,) = state["revision_tasks"]
    assert (task.requested_by, task.review_attempt, task.base_revision) == ("review", 1, 1)
    assert task.result_revision == state["script"].revision == 2
    assert state["reviews"][0].script_revision == task.base_revision
    assert state["reviews"][1].script_revision == task.result_revision


async def test_complementary_searches_are_merged_ranked_and_capped(settings):
    class RecordedSearch(MockSearch):
        queries = []

        async def search(self, category, query):
            self.queries.append(query)
            bundle = await super().search(category, query)
            first = bundle.sources[0]
            bundle.sources.extend(
                [
                    first.model_copy(
                        update={
                            "source_id": "duplicate",
                            "url": str(first.url) + "?utm_source=test",
                        }
                    ),
                    first.model_copy(
                        update={
                            "source_id": "unrelated",
                            "url": "https://example.invalid/unrelated",
                            "title": "Snowfall in Iceland",
                            "snippet": "The island saw historic snowfall last winter.",
                            "provider_score": 0.01,
                        }
                    ),
                ]
            )
            return bundle

    provider = RecordedSearch()
    state = await ContentPipeline(
        settings.model_copy(update={"search_top_n": 2}), search_provider=provider
    ).run(ContentRequest(category="科技", brief="讲解 AI 的真实用途"))

    assert state["status"] == "succeeded"
    assert 3 <= len(provider.queries) == len(set(provider.queries)) <= 5
    assert len(state["search_plan"].intents) == len(provider.queries)
    audit = state["search_trace"]
    assert audit.duplicates == sum(query.returned for query in audit.queries) - len(audit.ranking)
    assert audit.duplicates >= len(provider.queries)
    assert len(state["topic"].search.sources) == 2
    ranked = [source for source in audit.ranking if source.selected_source_id]
    assert [source.score for source in ranked] == sorted(
        (source.score for source in ranked), reverse=True
    )
    assert all("utm_source" not in str(source.url) for source in ranked)
    assert any(
        "unrelated" in str(source.url) and not source.selected_source_id for source in audit.ranking
    )


async def test_failed_human_decision_preserves_better_earlier_rejected_script(settings):
    class ContrastingReviews(MockModel):
        def output(self, role, payload):
            output = super().output(role, payload)
            if role == "review":
                revision = payload["script"]["revision"]
                output["issues"] = ["镜头问题，需人工复核"]
                output["suggestions"] = [f"修改第 {revision} 版的字幕"]
                for dimension in output["dimensions"]:
                    dimension["score"] = (
                        (5 if revision == 1 else 1)
                        if (dimension["dimension"] == "facts_safety")
                        else (3 if revision == 1 else 5)
                    )
            return output

    pipeline = ContentPipeline(
        settings.model_copy(update={"max_review_attempts": 2, "max_human_revisions": 0}),
        backend=ContrastingReviews(),
    )
    state = await pipeline.run(ContentRequest(category="科技"))
    assert state["status"] == "awaiting_human"
    result = await pipeline.resume(
        state["run_id"], {"action": "revise", "reviewer": "QA", "feedback": "验证"}
    )
    assert result["status"] == "failed"
    candidate = result["best_candidate"]
    assert candidate.status == "NOT_APPROVED"
    assert candidate.script_revision == candidate.review_attempt == 1
    assert result["distribution"] is None


async def test_reported_token_overshoot_stops_after_preserving_completed_script(settings):
    class MeteredModel(MockModel):
        mode = "real"

        async def ainvoke(self, role, schema, payload):
            reported = 42_000 if role == "script" else 600
            message = AIMessage(
                content="",
                usage_metadata={
                    "input_tokens": reported - 100,
                    "output_tokens": 100,
                    "total_tokens": reported,
                },
            )
            return ModelReply(self.output(role, payload), message, None)

    state = await ContentPipeline(
        settings.model_copy(update={"max_run_tokens": 40_000}), backend=MeteredModel()
    ).run(ContentRequest(category="科技"))
    budget = state["execution"]["budget"]
    assert (state["status"], budget["termination"]) == ("failed", "budget_tokens")
    assert budget["reported_tokens"] == 43_200
    assert state["script"] is not None and not state["reviews"]
    assert [row["task"] for row in state["execution"]["calls"]] == [
        "search_plan",
        "topic",
        "script",
    ]


async def test_time_budget_cancels_provider_and_preserves_search_checkpoint(settings):
    class BlockedTopic(MockModel):
        async def ainvoke(self, role, schema, payload):
            if role == "topic":
                await asyncio.sleep(10)
            return await super().ainvoke(role, schema, payload)

    pipeline = ContentPipeline(
        settings.model_copy(update={"max_run_seconds": 0.6}), backend=BlockedTopic()
    )
    state = await asyncio.wait_for(pipeline.run(ContentRequest(category="科技")), timeout=3)
    assert state["status"] == "failed"
    assert state["execution"]["budget"]["termination"] == "budget_time"
    assert state["search_bundle"].sources and state["topic"] is None
    assert state["execution"]["budget"]["reported_tokens"] is None


async def test_concurrent_search_respects_run_wide_request_limit(settings):
    state = await ContentPipeline(settings.model_copy(update={"max_search_calls": 2})).run(
        ContentRequest(category="科技")
    )
    assert state["status"] == "failed"
    assert state["execution"]["budget"]["termination"] == "budget_search"
    assert state["execution"]["budget"]["search_calls"] == 2
    assert sum(query.attempts for query in state["search_trace"].queries) == 2
    assert state["search_bundle"].sources and state["topic"] is None


def test_search_plan_rejects_repeated_queries_across_different_facets():
    with pytest.raises(ValidationError, match="唯一"):
        SearchPlan.model_validate(
            {
                "intents": [
                    {"kind": "announcement", "query": "Device AI 2026", "reason": "公告"},
                    {"kind": "technical_docs", "query": "ai device 2026!", "reason": "说明"},
                    {"kind": "implementation", "query": "产品实测与应用", "reason": "案例"},
                ]
            }
        )


async def test_real_mode_platform_requests_overlap_under_resource_reservations(settings):
    class MeteredParallel(MockModel):
        mode = "real"

        def __init__(self):
            super().__init__()
            self.started = 0
            self.all_started = asyncio.Event()

        async def ainvoke(self, role, schema, payload):
            if role == "distribution":
                self.started += 1
                if self.started == 3:
                    self.all_started.set()
                await asyncio.wait_for(self.all_started.wait(), timeout=3)
            message = AIMessage(
                content="",
                usage_metadata={
                    "input_tokens": 750,
                    "output_tokens": 250,
                    "total_tokens": 1000,
                },
            )
            return ModelReply(self.output(role, payload), message, None)

    backend = MeteredParallel()
    state = await ContentPipeline(settings, backend=backend).run(ContentRequest(category="科技"))
    assert state["status"] == "succeeded"
    assert backend.started == len(state["distribution"].plans) == 3
    assert state["execution"]["budget"]["reported_tokens"] == 7_000


async def test_last_week_brief_keeps_fresh_primary_evidence_and_old_background(settings):
    class DatedSearch(MockSearch):
        async def search(self, category, query):
            bundle = await super().search(category, query)
            older = bundle.sources[0].model_copy(
                update={
                    "is_mock": False,
                    "published_at": (utc_now() - timedelta(days=40)).isoformat(),
                    "url": "https://aws.amazon.com/cn/what-is/company-guide",
                }
            )
            if "近期产品发布" not in query:
                return bundle.model_copy(update={"mode": "real", "sources": [older]})
            recent = bundle.sources[1].model_copy(
                update={
                    "is_mock": False,
                    "published_at": (utc_now() - timedelta(days=1)).isoformat(),
                }
            )
            return bundle.model_copy(update={"mode": "real", "sources": [older, recent]})

    state = await ContentPipeline(settings, search_provider=DatedSearch()).run(
        ContentRequest(category="科技", brief="解读最近一周科技新闻，只引用明确来源")
    )
    assert state["status"] == "succeeded"
    bundle = state["topic"].search
    assert len(bundle.sources) == 2
    assert bundle.news_anchor_source_ids == [state["topic"].source_ids[0]]
    assert "近期产品发布" in bundle.sources[0].title
    assert state["search_trace"].ranking[-1].source_type == "technical_docs"
