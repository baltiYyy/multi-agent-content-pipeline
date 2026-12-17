import pytest

from content_pipeline.mock import MockModel
from content_pipeline.models import ContentRequest
from content_pipeline.review_issues import is_current_resolution
from content_pipeline.workflow import ContentPipeline


class GradedModel(MockModel):
    def __init__(self, rounds, *, verify=True):
        super().__init__()
        self.rounds = rounds
        self.verify = verify
        self.edits = []

    def output(self, role, payload):
        result = super().output(role, payload)
        if role == "script_segment" and payload.get("previous_shots"):
            self.edits.append(payload["chapter_index"])
            result["shots"] = [dict(shot) for shot in payload["previous_shots"]]
            result["shots"][0]["dialogue"] = "此处为演示示意。"
        if role not in {"review", "review_long"}:
            return result
        version = payload["script"]["revision"]
        rows = self.rounds[min(version, len(self.rounds)) - 1]
        result["issues"] = [text for _, _, text in rows]
        result["issue_grades"] = [
            {
                "issue_number": i,
                "severity": severity,
                "kind": kind,
                "evidence": "检查镜头和来源原文",
            }
            for i, (severity, kind, _) in enumerate(rows, 1)
        ]
        result["issue_locations"] = [
            {"issue_number": i, "scope": "local", "shot_numbers": [1]}
            for i in range(1, len(rows) + 1)
        ]
        if not self.verify:
            result["verified_resolutions"] = []
        return result


async def test_minor_passes_and_is_exported_as_suggestion(settings):
    note = "片尾措辞可更自然。"
    state = await ContentPipeline(settings, backend=GradedModel([[("Minor", "style", note)]])).run(
        ContentRequest(category="科技", duration_seconds=120)
    )
    review = state["reviews"][0]
    assert state["status"] == "succeeded"
    assert not state["revision_tasks"] and review.issues == []
    assert note in review.suggestions
    assert review.issue_changes[0].severity == "Minor" and not review.issue_changes[0].blocking


@pytest.mark.parametrize("severity", ["Critical", "Major"])
async def test_blocker_overrides_high_scores_and_requires_verification(settings, severity):
    model = GradedModel([[(severity, "facts", "镜头1没有来源支持。")], []], verify=False)
    state = await ContentPipeline(settings, backend=model).run(
        ContentRequest(category="科技", duration_seconds=120)
    )
    assert state["status"] == "awaiting_human" and state["review_stop_reason"] == "review_stalled"
    original, next_review = state["reviews"]
    assert next_review.issue_changes[0].issue_id == original.issue_changes[0].issue_id
    assert next_review.issue_changes[0].state == "OPEN"
    assert "未核验" in next_review.issue_changes[0].evidence


async def test_local_repair_preserves_unrelated_shots_and_can_detect_regression(settings):
    old = ("Major", "facts", "镜头1没有来源支持。")
    new = ("Critical", "safety", "镜头1存在严重安全风险。")
    model = GradedModel([[old], [new], [old, new], []])
    configured = settings.model_copy(update={"max_review_attempts": 5})
    state = await ContentPipeline(configured, backend=model).run(
        ContentRequest(category="科技", duration_seconds=120)
    )
    assert state["status"] == "succeeded"
    first, second, third, fourth = state["reviews"]
    original = first.issue_changes[0]
    assert any(
        i.issue_id == original.issue_id and i.state == "RESOLVED" for i in second.issue_changes
    )
    new_issue = next(i for i in second.issue_changes if i.severity == "Critical")
    assert new_issue.first_revision == 2 and new_issue.blocking
    assert any(
        i.issue_id == original.issue_id and i.state == "REGRESSED" for i in third.issue_changes
    )
    assert all(i.state == "RESOLVED" for i in fourth.issue_changes)
    assert model.edits == [1, 1, 1]
    assert state["scripts"][0].shots[1:] == state["scripts"][1].shots[1:]


async def test_resolution_requires_verbatim_current_target_quote(settings):
    pipeline = ContentPipeline(
        settings,
        backend=GradedModel([[("Major", "facts", "镜头1没有来源支持。")], []]),
    )
    state = await pipeline.run(ContentRequest(category="科技", duration_seconds=120))
    script = state["scripts"][1]
    target = state["reviews"][0].issue_changes[0]
    assert is_current_resolution(
        "已改为「此处为演示示意。」，明确了适用边界", script, target.locations
    )
    assert not is_current_resolution("已经修复，现已符合要求", script, target.locations)
    assert not is_current_resolution(
        f"引用「{script.shots[1].dialogue}」", script, target.locations
    )
