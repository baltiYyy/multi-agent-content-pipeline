import json

import pytest

from content_pipeline.config import Settings
from content_pipeline.deliverables import candidate_files
from content_pipeline.mock import MockModel
from content_pipeline.models import ContentRequest
from content_pipeline.run_data import load_run, public_state
from content_pipeline.runtime import json_data
from content_pipeline.workflow import ContentPipeline

ISSUE = "镜头1宣称显著节电，但缺少可核验的测试证据。"
REPHRASED = "第1镜头声称显著节电，但没有可查证的测试依据支撑。"
OTHER = "镜头1宣称支持离线推理，但缺少可核验的测试证据。"
SECONDARY = "开场尚未交代比较对象。"


class ReviewSequence(MockModel):
    def __init__(self, rounds, *, invalid_first=False):
        super().__init__("pass")
        self.rounds = rounds
        self.invalid_first = invalid_first
        self.segment_calls = []

    def output(self, role, payload):
        result = super().output(role, payload)
        if role == "script_segment":
            self.segment_calls.append(payload["chapter_index"])
        if role not in {"review", "review_long"}:
            return result
        revision = payload["script"]["revision"]
        issues, facts_score = self.rounds[min(revision, len(self.rounds)) - 1]
        result["issues"] = issues
        result["critical_issues"] = issues[:1]
        for item in result["dimensions"]:
            if item["dimension"] == "facts_safety":
                item["score"] = facts_score
        if role == "review_long" and issues:
            result["issue_locations"] = [
                {"issue_number": i, "scope": "local", "shot_numbers": [1]}
                for i in range(1, len(issues) + 1)
            ]
        if self.invalid_first and revision == 1 and not payload.get("validation_feedback"):
            result["dimensions"].pop()
        return result


@pytest.mark.parametrize(
    ("duration", "expected"),
    [
        (15, 5),
        (60, 5),
        (90, 5),
        (91, 6),
        (120, 6),
        (180, 6),
        (300, 8),
        (600, 11),
        (900, 12),
        (1800, 12),
    ],
)
def test_duration_review_limits(duration, expected):
    settings = Settings(_env_file=None, review_budget_formula={})
    assert settings.recommended_budget(duration).review_attempts == expected


def test_review_formula_and_override_precedence(monkeypatch):
    monkeypatch.setenv(
        "REVIEW_BUDGET_FORMULA", '{"base_attempts":2,"seconds_per_attempt":60,"maximum_attempts":7}'
    )
    monkeypatch.setenv("MAX_REVIEW_ATTEMPTS", "6")
    settings = Settings(_env_file=None)
    recommendation = settings.recommended_budget(120)
    assert recommendation.review_attempts == 4
    assert settings.recommended_budget(1800).review_attempts == 7
    assert settings.effective_budget(recommendation).review_attempts == 6
    assert settings.effective_budget(recommendation, review_attempts=2).review_attempts == 2
    assert (
        Settings(_env_file=None, max_review_attempts=3)
        .effective_budget(recommendation)
        .review_attempts
        == 3
    )


async def test_maximum_recommendation_is_finite_and_reachable(settings):
    pipeline = ContentPipeline(
        settings.model_copy(update={"max_review_attempts": None, "on_review_limit": "fail"}),
        mock_scenario="always_reject",
    )
    state = await pipeline.run(ContentRequest(category="科技", duration_seconds=900))
    assert state["status"] == "failed"
    assert state["review_stop_reason"] == "review_limit"
    assert state["review_attempts"] == state["review_in_cycle"] == 12
    assert len(state["revision_tasks"]) == 11
    assert len(state["scripts"]) == 12
    assert state["execution"]["budget"]["max_review_attempts"] == 12


async def test_stalled_local_review_keeps_best_and_resumes_with_a_new_cycle(settings):
    model = ReviewSequence([([ISSUE], 3), ([REPHRASED], 2), ([ISSUE], 2), ([], 4)])
    pipeline = ContentPipeline(
        settings.model_copy(update={"max_review_attempts": 6}), backend=model
    )
    state = await pipeline.run(ContentRequest(category="科技", duration_seconds=120))
    assert state["status"] == "awaiting_human"
    assert state["review_stop_reason"] == "review_stalled"
    assert state["review_attempts"] == state["review_in_cycle"] == 2
    assert state["__interrupt__"][0].value["reason_code"] == "review_stalled"
    assert state["distribution"] is None
    assert model.segment_calls == [1, 2, 1]
    original, revised = state["scripts"]
    first_unchanged = original.chapters[1].first_shot - 1
    assert original.shots[first_unchanged:] == revised.shots[first_unchanged:]
    record = load_run(json_data(public_state(state)).encode())
    assert record["best_candidate"]["script_revision"] == 1
    files = candidate_files(record)
    data = json.loads(next(body for name, body in files.items() if name.endswith(".json")))
    assert data["script"]["revision"] == data["review"]["script_revision"] == 1
    assert any(b"NOT_APPROVED" in body for name, body in files.items() if name.endswith(".md"))

    resumed = await pipeline.resume(
        state["run_id"], {"action": "revise", "reviewer": "mentor", "feedback": "核实节电数据"}
    )
    assert resumed["status"] == "succeeded"
    assert resumed["review_stop_reason"] is None
    assert resumed["review_attempts"] == 4
    assert resumed["review_in_cycle"] == 2
    assert resumed["human_revisions"] == 1
    assert resumed["execution"]["budget"]["max_review_attempts"] == 6
    assert resumed["best_candidate"] is None
    assert [task.requested_by for task in resumed["revision_tasks"]] == [
        "review",
        "human",
        "review",
    ]


@pytest.mark.parametrize(
    "rounds",
    [
        [([ISSUE, SECONDARY], 2), ([REPHRASED], 2), ([], 4)],
        [([ISSUE], 3), ([OTHER], 2), ([], 4)],
    ],
)
async def test_improvement_or_different_issue_allows_more_revisions(settings, rounds):
    state = await ContentPipeline(settings, backend=ReviewSequence(rounds)).run(
        ContentRequest(category="科技", duration_seconds=120)
    )
    assert state["status"] == "succeeded"
    assert state["review_attempts"] == 3
    assert state["review_stop_reason"] is None
    assert [review.status for review in state["reviews"]] == ["REJECT", "REJECT", "PASS"]


async def test_score_improvement_without_blocker_change_still_stalls(settings):
    pipeline = ContentPipeline(settings, backend=ReviewSequence([([ISSUE], 2), ([REPHRASED], 3)]))
    state = await pipeline.run(ContentRequest(category="科技", duration_seconds=120))
    assert state["review_stop_reason"] == "review_stalled"
    assert state["review_attempts"] == 2


async def test_failed_review_policy_distinguishes_stall_and_keeps_candidate(settings):
    pipeline = ContentPipeline(
        settings.model_copy(update={"on_review_limit": "fail"}),
        backend=ReviewSequence([([ISSUE], 2), ([ISSUE], 2)]),
    )
    state = await pipeline.run(ContentRequest(category="科技"))
    assert state["status"] == "failed"
    assert state["errors"][0].kind == state["review_stop_reason"] == "review_stalled"
    assert state["best_candidate"].status == "NOT_APPROVED"
    assert state["review_attempts"] == 2
    assert len(state["revision_tasks"]) == 1


async def test_short_review_recognizes_rephrased_shot_reference(settings):
    pipeline = ContentPipeline(settings, backend=ReviewSequence([([ISSUE], 2), ([REPHRASED], 2)]))
    state = await pipeline.run(ContentRequest(category="科技"))
    assert state["status"] == "awaiting_human"
    assert state["review_stop_reason"] == "review_stalled"
    assert state["review_attempts"] == 2


async def test_model_schema_retry_does_not_increment_review_count(settings):
    model = ReviewSequence([([], 4)], invalid_first=True)
    pipeline = ContentPipeline(
        settings.model_copy(update={"max_review_attempts": 1}), backend=model
    )
    state = await pipeline.run(ContentRequest(category="科技"))
    assert state["status"] == "succeeded"
    assert state["review_attempts"] == state["review_in_cycle"] == 1
    assert not state["revision_tasks"]
    calls = [call for call in state["execution"]["calls"] if call["task"] == "review"]
    assert [(call["outcome"], call["retry_kind"]) for call in calls] == [
        ("schema_error", None),
        ("ok", "schema"),
    ]
