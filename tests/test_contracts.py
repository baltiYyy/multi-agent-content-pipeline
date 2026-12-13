import pytest
from pydantic import ValidationError

from content_pipeline.agents import check_script_rules
from content_pipeline.models import ContentRequest, HumanDecision, ScriptDraft, Shot, TopicResult
from content_pipeline.workflow import ContentPipeline


@pytest.mark.parametrize(
    "changes",
    [
        {"category": " "},
        {"duration_seconds": 0},
        {"duration_seconds": 301},
        {"platforms": []},
        {"platforms": ["抖音", "抖音"]},
        {"platforms": ["未知平台"]},
        {"invented_field": True},
    ],
)
def test_invalid_request(changes):
    with pytest.raises(ValidationError):
        ContentRequest.model_validate({"category": "科技", **changes})


def test_required_shot_fields():
    with pytest.raises(ValidationError):
        Shot.model_validate({"shot_number": 1, "visual": "演示"})


async def test_cross_field_validation_and_deterministic_rules(settings):
    state = await ContentPipeline(settings).run(ContentRequest(category="科技"))
    script = state["script"].model_dump()
    script["shots"][0]["duration_seconds"] += 1
    with pytest.raises(ValidationError, match="合计必须"):
        ScriptDraft.model_validate(
            {k: v for k, v in script.items() if k in ScriptDraft.model_fields},
            context={"target_duration_seconds": 60},
        )
    script = state["script"].model_dump()
    script["shots"][0]["shot_number"] = 2
    with pytest.raises(ValidationError, match="连续递增"):
        ScriptDraft.model_validate(
            {k: v for k, v in script.items() if k in ScriptDraft.model_fields},
            context={"target_duration_seconds": 60},
        )
    topic = state["topic"].model_dump()
    topic["source_ids"] = ["fabricated"]
    with pytest.raises(ValidationError, match="搜索结果以外"):
        TopicResult.model_validate(topic)
    changed = state["script"].model_copy(update={"title": "偏题", "factual_source_ids": ["bad"]})
    issues = check_script_rules(changed, state["topic"], settings)
    assert any("偏离" in item for item in issues)
    assert any("来源" in item for item in issues)


def test_human_revision_requires_feedback():
    with pytest.raises(ValidationError):
        HumanDecision(action="revise", reviewer="mentor")
