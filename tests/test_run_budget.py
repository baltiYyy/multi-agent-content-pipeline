import asyncio
import json

import pytest
from langchain_core.messages import AIMessage
from pydantic import ValidationError

from content_pipeline import runtime
from content_pipeline.budget import BudgetExceeded, RunBudget
from content_pipeline.cli import execute, parser
from content_pipeline.config import Settings
from content_pipeline.deliverables import candidate_files
from content_pipeline.mock import MockModel
from content_pipeline.models import ContentRequest
from content_pipeline.run_data import load_run, public_state
from content_pipeline.runtime import ModelReply, json_data
from content_pipeline.workflow import ContentPipeline
from scripts.replay_run_budgets import replay, schema_retry_usage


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


@pytest.mark.parametrize(
    "duration,tokens,seconds",
    [
        (15, 99_500, 353),
        (60, 99_500, 353),
        (90, 99_500, 353),
        (91, 118_500, 383),
        (120, 118_500, 383),
        (180, 127_500, 401),
        (300, 162_500, 485),
        (600, 363_500, 926),
        (900, 458_500, 1130),
        (1800, 859_500, 1994),
    ],
)
def test_chapter_budget_values(settings, duration, tokens, seconds):
    report = RunBudget(settings, duration_seconds=duration).report()
    assert (report.max_tokens, report.max_seconds) == (tokens, seconds)
    assert (report.recommended_tokens, report.recommended_seconds) == (tokens, seconds)


async def test_cli_overrides_environment_but_keeps_configured_recommendation(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("RUN_BUDGET_FORMULA", '{"base_tokens":20000,"base_seconds":90}')
    monkeypatch.setenv("MAX_RUN_SECONDS", "380")
    monkeypatch.setenv("MAX_RUN_TOKENS", "90000")
    output = tmp_path / "long_cli.json"
    args = parser().parse_args(
        [
            "run",
            "--category",
            "教育",
            "--duration",
            "180",
            "--llm-mode",
            "mock",
            "--search-mode",
            "mock",
            "--max-run-tokens",
            "95000",
            "--output",
            str(output),
        ]
    )
    assert await execute(args) == 0
    budget = load_run(output.read_bytes())["execution"]["budget"]
    assert (budget["max_tokens"], budget["max_seconds"]) == (95_000, 380)
    assert (budget["recommended_tokens"], budget["recommended_seconds"]) == (110_000, 450)
    assert budget["recommendation"]["method"] == "legacy_linear"


def test_budget_remains_finite_and_reports_configured_video_limit(settings):
    with pytest.raises(ValidationError):
        Settings(_env_file=None, max_run_seconds=float("inf"))
    with pytest.raises(ValidationError):
        Settings(_env_file=None, run_budget_formula={"tokens": {"segment": 0}})
    for duration in range(15, 1800):
        first, second = map(settings.recommended_budget, (duration, duration + 1))
        assert second.tokens >= first.tokens
        assert second.seconds >= first.seconds


def test_stage_configuration_uses_platforms_and_preserves_partial_time_defaults(settings):
    settings = Settings(
        _env_file=None,
        run_budget_formula={"seconds": {"platform": 30}, "tokens": {"platform": 3000}},
    )
    one = settings.recommended_budget(600, 1)
    three = settings.recommended_budget(600, 3)
    assert three.tokens - one.tokens == 6000
    assert three.seconds - one.seconds == 60
    assert one.plan.estimated_chapters == 10 and one.plan.estimated_outline_batches == 2
    assert one.plan.estimated_review_windows == 4 and one.plan.extrapolated
    assert one.plan.seconds_by_stage["fixed"] == 150
    assert sum(one.plan.tokens_by_stage.values()) == one.tokens
    assert sum(one.plan.seconds_by_stage.values()) == one.seconds


async def test_budget_replay_distinguishes_charges_from_reservations(settings):
    call = {
        "task": "review",
        "input_token_estimate": 4800,
        "output_token_limit": 2100,
        "total_tokens": 39767,
    }
    block = {
        "node": "review",
        "attempt": 2,
        "input_estimate": 4987,
        "minimum_output": 256,
        "planned_output_limit": 2100,
    }
    old = await replay(
        settings, 60, [call], block=block, historical={"max_tokens": 45_000, "max_seconds": 180}
    )
    new = await replay(settings, 60, [call], block=block)
    assert old["result"] == "blocked" and old["remaining_tokens"] == 5233
    assert old["token_block"]["required_tokens"] == 5243
    assert new["result"] == "recorded_calls_fit" and new["remaining_tokens"] == 59733
    assert new["next_request_reserved"] == 7087
    assert new["reported_tokens"] == old["reported_tokens"] == 39767


def test_schema_retry_budget_audit_uses_cause_and_attempt_sequence():
    calls = [
        {"task": "review", "attempt": 1, "outcome": "schema_error", "total_tokens": 2_000},
        {"task": "review", "attempt": 2, "outcome": "ok", "total_tokens": 3_000},
        {"task": "review", "attempt": 1, "outcome": "model_error", "total_tokens": None},
        {"task": "review", "attempt": 2, "outcome": "ok", "total_tokens": 4_000},
        {"task": "script", "attempt": 2, "retry_kind": "schema", "total_tokens": 5_000},
    ]
    totals = schema_retry_usage(calls)
    assert totals["calls"] == 2 and totals["total_tokens"] == 8_000


async def test_180_second_budget_allows_segments_without_extra_calls(settings, monkeypatch):
    estimate = runtime.estimate_input
    monkeypatch.setattr(
        runtime,
        "estimate_input",
        lambda role, schema, payload: (
            14_120 if role == "script_segment" else estimate(role, schema, payload)
        ),
    )
    usage = {"search_plan": 820, "topic": 6304, "script_outline": 12967, "script_segment": 7700}
    request = ContentRequest(category="教育", duration_seconds=180)
    limits = settings.model_copy(update={"max_run_tokens": 45_000})
    preview = []
    blocked = await ContentPipeline(
        limits, backend=MeteredModel(lambda role: usage.get(role, 4000))
    ).run(request)
    state = await ContentPipeline(
        settings, backend=MeteredModel(lambda role: usage.get(role, 4000))
    ).run(request, budget_preview=lambda report, node, held: preview.append((report, node, held)))

    assert blocked["status"] == "failed"
    assert blocked["topic"] is not None
    assert blocked["distribution"] is None and not blocked["scripts"]
    record = load_run(json_data(public_state(blocked)).encode())
    partial = record["partial_script"]
    assert record["delivery"]["completed_chapters"] == [1, 2]
    assert record["delivery"]["unfinished_chapters"] == [3]
    assert not record["delivery"]["chapter_count_estimated"]
    assert partial["status"] == "INCOMPLETE" and len(partial["chapters"]) == 2
    assert partial["total_duration_seconds"] < partial["target_duration_seconds"] == 180
    stopped = blocked["execution"]["budget"]
    assert stopped["token_block"]["node"] == "script_segment"
    assert stopped["remaining_tokens"] == 9509 and stopped["reserved_tokens"] == 0
    assert stopped["token_block"]["required_tokens"] == 14_376
    assert stopped["token_block"]["planned_output_limit"] == runtime.completion_limit(
        "script_segment", {"duration_seconds": state["script"].chapters[2].planned_seconds}
    )
    assert state["status"] == "succeeded"
    calls = state["execution"]["calls"]
    assert [call["task"] for call in calls][:7] == [
        "search_plan",
        "topic",
        "script_outline",
        "script_segment",
        "script_segment",
        "script_segment",
        "review_long",
    ]
    assert len(calls) == 10
    assert len(preview) == len(calls)
    assert all(
        node == call["task"] and held == call["reserved_tokens"] <= report.remaining_tokens
        for (report, node, held), call in zip(preview, calls, strict=True)
    )


async def test_resume_keeps_chosen_long_budget(settings):
    pipeline = ContentPipeline(
        settings.model_copy(update={"max_run_seconds": 200, "max_review_attempts": 1}),
        mock_scenario="reject_once",
    )
    initial = await pipeline.run(ContentRequest(category="教育", duration_seconds=180))
    assert initial["status"] == "awaiting_human"
    initial_limits = initial["execution"]["budget"]
    pipeline.settings.max_run_seconds = 190
    resumed = await pipeline.resume(initial["run_id"], {"action": "approve", "reviewer": "QA"})
    assert resumed["status"] == "succeeded"
    limits = resumed["execution"]["budget"]
    assert (limits["max_tokens"], limits["max_seconds"]) == (127_500, 200)
    assert limits["recommended_seconds"] == 401
    assert limits["elapsed_seconds"] >= initial_limits["elapsed_seconds"]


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
    assert record["delivery"]["draft"] == {
        "revision": 2,
        "review_status": "UNREVIEWED",
        "review_attempt": None,
    }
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
