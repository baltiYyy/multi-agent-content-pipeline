import json

import pytest

from content_pipeline.mock import MockModel
from content_pipeline.models import ContentRequest, ScriptSegment
from content_pipeline.runtime import ModelGateway, PipelineFailure, model_calls
from content_pipeline.workflow import ContentPipeline


def chapter_payload():
    return {
        "shots": [
            {
                "shot_number": number,
                "visual": "录屏画面",
                "dialogue": "展示操作",
                "duration_seconds": seconds,
                "bgm": "无",
                "transition": "直切",
                "purpose": "演示",
            }
            for number, seconds in [(8, 24), (9, 36)]
        ],
        "exit_context": "保留演示画面给下一章",
        "factual_source_ids": ["tavily-1"],
    }


@pytest.mark.parametrize("alias", ["via", "evidence"])
async def test_replay_observed_extra_field_shape_preserves_citations(settings, alias):
    class AnnotatedChapter(MockModel):
        async def ainvoke(self, role, schema, payload):
            output = chapter_payload()
            output["shots"][0][alias] = "tavily-1"
            output["total_duration_seconds"] = 59
            fence = chr(96) * 3
            return fence + "json\n" + json.dumps(output) + "\n" + fence

    result, attempts = await ModelGateway(AnnotatedChapter(), settings).generate(
        "script_segment",
        ScriptSegment,
        {"duration_seconds": 60},
        validation_context={"target_duration_seconds": 60, "source_ids": ["tavily-1"]},
    )
    assert attempts == 1
    assert [shot.shot_number for shot in result.shots] == [1, 2]
    assert result.total_duration_seconds == 60 and result.factual_source_ids == ["tavily-1"]


async def test_chapter_retry_keeps_specific_error_when_parts_are_missing(settings):
    class MissingExit(MockModel):
        async def ainvoke(self, role, schema, payload):
            output = chapter_payload()
            if "validation_feedback" in payload:
                assert "exit_context：缺少必填字段" in payload["validation_feedback"]
                assert "factual_source_ids：缺少必填字段" in payload["validation_feedback"]
            else:
                del output["exit_context"]
                del output["factual_source_ids"]
            return output

    result, attempts = await ModelGateway(MissingExit(), settings).generate(
        "script_segment",
        ScriptSegment,
        {"duration_seconds": 60},
        validation_context={"target_duration_seconds": 60, "source_ids": ["tavily-1"]},
    )
    assert attempts == 2 and result.exit_context


async def test_retry_only_adjusts_duration_and_keeps_good_shot_data(settings):
    responses = []

    class Timing(MockModel):
        async def ainvoke(self, role, schema, payload):
            responses.append(role)
            if role == "script_segment_timing":
                assert "镜头合计 59 秒，目标 60 秒" in payload["validation_feedback"]
                assert "visual" not in payload["shots"][0] and "evidence" not in payload
                return {"duration_updates": [{"local_index": 1, "duration_seconds": 24}]}
            output = chapter_payload()
            output["shots"][0]["duration_seconds"] = 23
            return output

    result, attempts = await ModelGateway(Timing(), settings).generate(
        "script_segment",
        ScriptSegment,
        {"duration_seconds": 60},
        validation_context={"target_duration_seconds": 60},
    )
    assert attempts == 2 and responses == ["script_segment", "script_segment_timing"]
    assert result.total_duration_seconds == 60
    assert result.shots[0].visual == "录屏画面" and result.factual_source_ids == ["tavily-1"]


async def test_unknown_reference_and_sensitive_extra_field_still_fail_safely(settings):
    class UnknownSources(MockModel):
        async def ainvoke(self, role, schema, payload):
            output = chapter_payload()
            output["factual_source_ids"] = ["unknown-9"]
            output["shots"][0]["private-credential-placeholder"] = "value-ignored"
            output["shots"][0]["via"] = "unknown-9"
            return output

    calls = []
    token = model_calls.set(calls)
    try:
        with pytest.raises(PipelineFailure) as error:
            await ModelGateway(UnknownSources(), settings).generate(
                "script_segment",
                ScriptSegment,
                {"duration_seconds": 60},
                validation_context={"target_duration_seconds": 60, "source_ids": ["tavily-1"]},
            )
    finally:
        model_calls.reset(token)
    assert error.value.error.attempts == 3
    assert len(calls) == 3 and all(c["outcome"] == "schema_error" for c in calls)
    serialized = json.dumps(calls, ensure_ascii=False)
    assert "private-credential-placeholder" not in serialized and "value-ignored" not in serialized
    assert "shots.0.via" in serialized


async def test_third_rejection_waits_and_only_explicit_human_revision_starts_new_cycle(settings):
    pipeline = ContentPipeline(settings, mock_scenario="always_reject")
    first = await pipeline.run(ContentRequest(category="科技", duration_seconds=120))
    assert first["status"] == "awaiting_human"
    assert first["review_in_cycle"] == first["review_attempts"] == len(first["scripts"]) == 3
    assert len(first["revision_tasks"]) == 2
    assert {task.requested_by for task in first["revision_tasks"]} == {"review"}
    after = await pipeline.resume(
        first["run_id"], {"action": "revise", "reviewer": "QA", "feedback": "清楚标记演示边界"}
    )
    assert after["status"] == "awaiting_human" and after["review_attempts"] == 6
    assert after["human_revisions"] == 1 and after["review_in_cycle"] == 3
    assert after["revision_tasks"][2].requested_by == "human"
    assert after["revision_tasks"][2].result_revision == 4
    assert after["best_candidate"] is not None
