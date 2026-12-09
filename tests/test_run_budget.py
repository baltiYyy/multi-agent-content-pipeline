import asyncio
import json

import pytest
from langchain_core.messages import AIMessage

from content_pipeline.budget import BudgetExceeded, RunBudget
from content_pipeline.deliverables import candidate_files
from content_pipeline.mock import MockModel
from content_pipeline.models import ContentRequest
from content_pipeline.run_data import load_run, public_state
from content_pipeline.runtime import ModelReply, json_data
from content_pipeline.workflow import ContentPipeline


class MeteredModel(MockModel):
    mode = "real"

    def __init__(self, total, scenario="pass"):
        super().__init__(scenario)
        self.total = total
        self.invocations = []

    async def ainvoke(self, role, schema, payload):
        self.invocations.append((role, payload))
        total = self.total(role)
        await asyncio.sleep(0)
        message = AIMessage(
            content="",
            usage_metadata={"input_tokens": total - 50, "output_tokens": 50, "total_tokens": total},
        )
        return ModelReply(self.output(role, payload), message, None)


async def test_budget_blocked_second_review_keeps_rejected_candidate_and_new_draft(settings):
    model = MeteredModel(lambda role: 8_000 if role == "script" else 500, "reject_once")
    progress = []
    pipeline = ContentPipeline(
        settings.model_copy(update={"max_run_tokens": 20_000}), backend=model
    )
    state = await pipeline.run(
        ContentRequest(category="科技"), notify=lambda node, event: progress.append((node, event))
    )

    assert state["status"] == "failed"
    assert [s.revision for s in state["scripts"]] == [1, 2]
    assert [r.status for r in state["reviews"]] == ["REJECT"]
    assert state["best_candidate"].script_revision == 1
    assert state["distribution"] is None
    assert ("review", "budget_tokens") in progress
    assert ("review", "failed") not in progress
    assert [role for role, _ in model.invocations] == [
        "search_plan",
        "topic",
        "script",
        "review",
        "script",
    ]
    budget = state["execution"]["budget"]
    assert budget["reported_tokens"] == 17_500
    assert budget["reserved_tokens"] == 0
    assert budget["remaining_tokens"] == 2_500
    assert budget["token_block"]["node"] == "review"
    assert budget["token_block"]["required_tokens"] > budget["remaining_tokens"]
    record = load_run(json_data(public_state(state)).encode())
    bundle = candidate_files(record)
    candidate = json.loads(bundle["candidate_NOT_APPROVED.json"])
    assert candidate["script"]["revision"] == candidate["review"]["attempt"] == 1
    assert "NOT_APPROVED" in bundle["candidate_NOT_APPROVED.md"].decode()


async def test_reservations_wait_for_release_and_settle_once(settings):
    budget = RunBudget(settings.model_copy(update={"max_run_tokens": 1_000}))
    first = await budget.reserve_model("distribution", 1, 200, 400)
    queued = asyncio.create_task(budget.reserve_model("distribution", 1, 200, 400))
    await asyncio.sleep(0)
    assert not queued.done() and budget.report().reserved_tokens == 600

    await budget.settle_model(first, 220, node="distribution", dispatched=True)
    second = await asyncio.wait_for(queued, timeout=1)
    await budget.settle_model(first, 220, node="distribution", dispatched=True)
    assert budget.report().reported_tokens == 220
    assert budget.report().remaining_tokens == 180

    await budget.settle_model(second, None, node="distribution", dispatched=True)
    await budget.settle_model(second, None, node="distribution", dispatched=True)
    result = budget.report()
    assert (result.reported_tokens, result.unreported_reserved_tokens, result.unreported_calls) == (
        220,
        600,
        1,
    )
    assert (result.reserved_tokens, result.peak_reserved_tokens, result.remaining_tokens) == (
        0,
        600,
        180,
    )


async def test_exact_limit_and_unsent_reservation(settings):
    budget = RunBudget(settings.model_copy(update={"max_run_tokens": 900}))
    first = await budget.reserve_model("review", 1, 300, 600)
    await budget.settle_model(first, None, node="review", dispatched=False)
    assert budget.report().remaining_tokens == 900
    assert budget.report().unreported_calls == 0
    second = await budget.reserve_model("review", 1, 300, 600)
    await budget.settle_model(second, 900, node="review", dispatched=True)
    assert budget.report().remaining_tokens == 0
    assert budget.report().termination is None
    with pytest.raises(BudgetExceeded) as raised:
        await budget.reserve_model("review", 1, 300, 600)
    assert raised.value.error.attempts == 0
    assert budget.report().token_block.required_tokens == 556


async def test_human_resume_keeps_cumulative_token_usage_and_only_current_feedback(settings):
    model = MeteredModel(lambda role: 500, "reject_once")
    pipeline = ContentPipeline(
        settings.model_copy(update={"max_review_attempts": 1}), backend=model
    )
    paused = await pipeline.run(ContentRequest(category="科技"))
    assert paused["status"] == "awaiting_human"
    assert paused["execution"]["budget"]["reported_tokens"] == 2_000
    final = await pipeline.resume(
        paused["run_id"], {"action": "revise", "reviewer": "QA", "feedback": "改用录屏"}
    )
    assert final["status"] == "succeeded"
    assert final["execution"]["budget"]["reported_tokens"] == 4_500
    assert final["execution"]["budget"]["reserved_tokens"] == 0
    assert sum(c["total_tokens"] for c in final["execution"]["calls"]) == 4_500
    review_payloads = [data for role, data in model.invocations if role == "review"]
    assert [payload["script"]["revision"] for payload in review_payloads] == [1, 2]
    assert all("previous_script" not in data and "reviews" not in data for data in review_payloads)
    assert all("title" not in data["script"] for data in review_payloads)
    assert all("factual_source_ids" in data["script"] for data in review_payloads)
    assert all("total_duration_seconds" not in data["script"] for data in review_payloads)
