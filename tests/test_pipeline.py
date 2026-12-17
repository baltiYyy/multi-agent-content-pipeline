import asyncio

import httpx
import pytest
from pydantic import ValidationError

from content_pipeline.evaluation import evaluate
from content_pipeline.mock import MockModel
from content_pipeline.models import ContentRequest
from content_pipeline.run_data import public_state
from content_pipeline.runtime import json_data
from content_pipeline.workflow import ContentPipeline


class RecordingModel(MockModel):
    def __init__(self, scenario="pass"):
        super().__init__(scenario)
        self.calls = []

    async def ainvoke(self, role, schema, payload):
        self.calls.append((role, payload))
        return await super().ainvoke(role, schema, payload)


async def test_full_pipeline_state_and_requested_platforms(settings):
    pipeline = ContentPipeline(settings)
    state = await pipeline.run(ContentRequest(category="科技", platforms=["小红书"]))
    assert state["status"] == "succeeded"
    assert state["review_attempts"] == 1
    assert state["reviews"][-1].status == "PASS"
    assert state["distribution"].published is False
    assert [p.platform for p in state["distribution"].plans] == ["小红书"]
    assert "platform_plans" not in public_state(state)
    assert state["topic"].run_id == state["script"].run_id == state["run_id"]
    assert [e.node for e in state["events"]][:5] == [
        "topic.plan",
        "topic.search",
        "topic",
        "script",
        "review",
    ]
    with pytest.raises(ValueError, match="已存在"):
        await pipeline.run(ContentRequest(category="科技"), run_id=state["run_id"])


async def test_reject_then_revise_preserves_feedback(settings):
    backend = RecordingModel("reject_once")
    progress = []
    state = await ContentPipeline(settings, backend=backend).run(
        ContentRequest(category="美食"), notify=lambda node, event: progress.append((node, event))
    )
    assert state["status"] == "succeeded"
    assert state["review_attempts"] == 2
    assert [r.status for r in state["reviews"]] == ["REJECT", "PASS"]
    assert [s.revision for s in state["scripts"]] == [1, 2]
    calls = [payload for role, payload in backend.calls if role == "script"]
    feedback = calls[1]["review_feedback"]
    assert feedback["issues"] == state["reviews"][0].issues
    assert feedback["blockers"][0]["id"] == state["reviews"][0].issue_changes[0].issue_id
    assert "suggestions" not in feedback
    assert calls[1]["previous_script"]["shots"] == [
        shot.model_dump() for shot in state["scripts"][0].shots
    ]
    assert state["scripts"][0].shots[0].visual != state["script"].shots[0].visual
    assert all(s.title == state["topic"].title for s in state["scripts"])
    assert progress.count(("review", "running")) == 2
    assert progress.index(("review", "REJECT")) < progress.index(("review", "PASS"))
    audit = state["execution"]["calls"]
    assert len(audit) == len(backend.calls) == 9
    assert all(call["total_tokens"] is None for call in audit)
    assert {call["platform"] for call in audit if call["agent"] == "distribution"} == {
        "抖音",
        "小红书",
        "Bilibili",
    }


async def test_downstream_context_only_includes_selected_evidence(settings):
    from content_pipeline.search import MockSearch

    class TwoSources(MockSearch):
        async def search(self, category, query):
            bundle = await super().search(category, query)
            bundle.sources.append(
                bundle.sources[0].model_copy(
                    update={
                        "source_id": "unused-evidence",
                        "url": "https://example.invalid/mock/candidate",
                        "title": "科技 近期产品发布 技术用法 实际应用",
                        "snippet": "第二篇科技相关文章，只有选题读取全文。",
                        "provider_score": 0.98,
                    }
                )
            )
            return bundle

    backend = RecordingModel()
    result = await ContentPipeline(settings, backend=backend, search_provider=TwoSources()).run(
        ContentRequest(category="科技")
    )
    assert result["status"] == "succeeded"
    topic_payload = next(payload for role, payload in backend.calls if role == "topic")
    assert "/mock/candidate" in json_data(topic_payload)
    chosen = result["topic"].source_ids[0]
    chosen_source = next(s for s in result["topic"].search.sources if s.source_id == chosen)
    unused = next(s for s in result["topic"].search.sources if s.source_id != chosen)
    for role, payload in backend.calls[2:]:
        assert str(unused.url) not in json_data(payload)
        if role in {"script", "review"}:
            assert payload["evidence"][0]["excerpt"] == chosen_source.snippet
        else:
            assert "excerpt" not in payload["sources"][0]
            assert payload["sources"][0]["source_id"] == chosen


async def test_optional_advice_does_not_force_unnecessary_script_revisions(settings):
    class AdvisoryReview(MockModel):
        def output(self, role, payload):
            assessment = super().output(role, payload)
            if role == "review":
                assessment["suggestions"] = ["可选优化：片尾可再留一秒停顿。"]
                assessment["overall_reason"] = "六维均达标，没有阻断问题，仅提供可选建议。"
            return assessment

    state = await ContentPipeline(settings, backend=AdvisoryReview()).run(
        ContentRequest(category="科技"),
    )
    assert state["status"] == "succeeded"
    assert state["review_attempts"] == 1
    assert state["reviews"][-1].status == "PASS"
    assert state["reviews"][-1].suggestions == ["可选优化：片尾可再留一秒停顿。"]


@pytest.mark.parametrize("blocker", ["low_score", "rule_violation"])
async def test_advisory_support_still_rejects_scores_and_rule_violations(settings, blocker):
    class BlockedReview(MockModel):
        def output(self, role, payload):
            output = super().output(role, payload)
            if role == "script" and blocker == "rule_violation":
                output["title"] = "偏离原选题的标题"
            if role == "review":
                output["suggestions"] = ["可选优化：增加片尾停顿。"]
                if blocker == "low_score":
                    output["dimensions"][0]["score"] = 2
            return output

    settings = settings.model_copy(update={"on_review_limit": "fail"})
    result = await ContentPipeline(settings, backend=BlockedReview()).run(
        ContentRequest(category="科技"),
    )
    assert result["status"] == "failed"
    assert result["review_attempts"] == 2
    assert result["review_stop_reason"] == "review_stalled"
    assert all(r.status == "REJECT" for r in result["reviews"])
    assert result["distribution"] is None


@pytest.mark.parametrize("limit", [1, 2, 3])
async def test_exact_review_limit_failure(settings, limit):
    settings = settings.model_copy(update={"on_review_limit": "fail", "max_review_attempts": limit})
    state = await ContentPipeline(settings, backend=MockModel("always_reject")).run(
        ContentRequest(category="旅行"),
    )
    assert state["status"] == "failed"
    assert len(state["scripts"]) == state["review_attempts"] == limit
    assert state["errors"][0].kind == "review_limit"
    assert state["distribution"] is None


async def paused_pipeline(settings, backend=None):
    pipeline = ContentPipeline(settings, backend=backend or MockModel("always_reject"))
    state = await pipeline.run(ContentRequest(category="时尚"))
    assert state["status"] == "awaiting_human"
    assert state["__interrupt__"][0].value["review_history"][-1]["status"] == "REJECT"
    assert len(state["reviews"]) == settings.max_review_attempts
    assert state["distribution"] is None
    return pipeline, state


@pytest.mark.parametrize("action,expected", [("approve", "succeeded"), ("abort", "cancelled")])
async def test_human_resume_approve_or_abort(settings, action, expected):
    pipeline, state = await paused_pipeline(settings)
    with pytest.raises(ValidationError):
        await pipeline.resume(state["run_id"], {"action": "revise", "reviewer": "mentor"})
    final = await pipeline.resume(state["run_id"], {"action": action, "reviewer": "mentor"})
    assert final["status"] == expected
    assert len(final["human_decisions"]) == 1
    assert final["reviews"][-1].status == "REJECT"  # Human override never rewrites history.
    if action == "approve":
        assert final["distribution"].approval == "human_override"
    else:
        assert final["distribution"] is None
    with pytest.raises(ValueError, match="可恢复"):
        await pipeline.resume(state["run_id"], {"action": "approve", "reviewer": "mentor"})


async def test_human_revise_reenters_review_and_succeeds(settings):
    class AfterHuman(RecordingModel):
        def output(self, role, payload):
            if role == "review" and payload["script"]["revision"] > 3:
                return MockModel().output(role, payload)
            return super().output(role, payload)

    backend = AfterHuman("always_reject")
    pipeline, state = await paused_pipeline(settings, backend)
    result = await pipeline.resume(
        state["run_id"],
        {
            "action": "revise",
            "reviewer": "mentor",
            "feedback": "请展示操作前后对比",
        },
    )
    assert result["status"] == "succeeded"
    assert result["review_attempts"] == 4 and result["review_in_cycle"] == 1
    assert result["human_revisions"] == 1
    scripts = [data for role, data in backend.calls if role == "script"]
    assert scripts[-1]["human_feedback"] == "请展示操作前后对比"


async def test_human_extra_round_limit(settings):
    pipeline, state = await paused_pipeline(settings)
    decision = {"action": "revise", "reviewer": "mentor", "feedback": "增加演示"}
    state = await pipeline.resume(state["run_id"], decision)
    assert state["status"] == "awaiting_human"
    assert state["review_attempts"] == 6
    result = await pipeline.resume(state["run_id"], decision)
    assert result["status"] == "failed"
    assert result["errors"][-1].kind == "human_limit"


async def test_human_cannot_override_deterministic_rule_failure(settings):
    class OffTopic(MockModel):
        def output(self, role, payload):
            data = super().output(role, payload)
            if role == "script":
                data["title"] = "偏题标题"
            return data

    pipeline = ContentPipeline(settings, backend=OffTopic())
    state = await pipeline.run(ContentRequest(category="科技"))
    assert state["status"] == "awaiting_human"
    assert state["review_stop_reason"] == "review_stalled"
    result = await pipeline.resume(state["run_id"], {"action": "approve", "reviewer": "mentor"})
    assert result["status"] == "failed"
    assert result["errors"][-1].kind == "schema"


async def test_parallel_distribution_actually_overlaps(settings):
    class BarrierModel(MockModel):
        def __init__(self):
            super().__init__()
            self.active = 0
            self.all_started = asyncio.Event()

        async def ainvoke(self, role, schema, payload):
            if role == "distribution":
                self.active += 1
                if self.active == 3:
                    self.all_started.set()
                await asyncio.wait_for(self.all_started.wait(), timeout=5)
            return await super().ainvoke(role, schema, payload)

    backend = BarrierModel()
    state = await ContentPipeline(settings, backend=backend).run(ContentRequest(category="游戏"))
    assert state["status"] == "succeeded"
    assert len(state["distribution"].plans) == backend.active == 3


async def test_partial_distribution_failure_is_not_success(settings):
    class BrokenPlatform(MockModel):
        async def ainvoke(self, role, schema, payload):
            if role == "distribution" and payload["platform"] == "小红书":
                raise httpx.ConnectError("simulated outage")
            return await super().ainvoke(role, schema, payload)

    state = await ContentPipeline(settings, backend=BrokenPlatform()).run(
        ContentRequest(category="教育"),
    )
    assert state["status"] == "failed"
    assert state["distribution"] is None
    assert len(state["platform_plans"]) == 2
    assert len(public_state(state)["platform_plans"]) == 2
    assert state["errors"][0].attempts == 3
    assert state["errors"][0].node == "distribution.小红书"


async def test_all_ten_categories(settings):
    report = await evaluate(settings)
    assert report["total"] == report["succeeded"] == 10
    assert report["all_mechanical_checks_passed"]
    assert all(c["duration_seconds"] == 60 and c["shot_count"] == 6 for c in report["cases"])
