"""Reproducible ten-category runs. Mechanical checks do not imply semantic quality."""

from datetime import UTC, datetime

from .agents import check_script_rules
from .config import Settings
from .models import ContentRequest
from .run_data import public_state
from .search import MOCK_ANGLES
from .workflow import ContentPipeline


async def evaluate(settings: Settings) -> dict:
    pipeline = ContentPipeline(settings)
    cases = []
    for category in MOCK_ANGLES:
        state = await pipeline.run(ContentRequest(category=category))
        topic, script = state["topic"], state["script"]
        checks = {
            "schema_valid": topic is not None and script is not None,
            "category_keyword_present": bool(
                topic and category in (topic.title + topic.core_idea + topic.recommendation_reason)
            ),
            "recommendation_has_reason": bool(topic and len(topic.recommendation_reason) >= 15),
            "source_ids_valid": bool(
                topic
                and set(topic.source_ids).issubset({s.source_id for s in topic.search.sources})
            ),
            "mock_sources_explicit": bool(
                topic
                and all(s.is_mock == (topic.search.mode == "mock") for s in topic.search.sources)
            ),
            "duration_sum_matches": bool(
                script
                and sum(shot.duration_seconds for shot in script.shots)
                == script.total_duration_seconds
            ),
            "script_rules_pass": bool(script and not check_script_rules(script, topic, settings)),
            "end_to_end_succeeded": state["status"] == "succeeded",
        }
        cases.append(
            {
                "category": category,
                "status": state["status"],
                "checks": checks,
                "duration_seconds": script.total_duration_seconds if script else None,
                "shot_count": len(script.shots) if script else 0,
                "review_attempts": state["review_attempts"],
                "semantic_quality": "未进行独立人工质量评估",
                "hotspot_fabrication_check": (
                    "静态模拟来源已标记；只验证引用与元数据，不声称真实热点。"
                    if settings.search_mode == "mock"
                    else "引用 ID 与返回来源匹配；新闻真实性与模型断言仍需人工核查。"
                ),
                "result": public_state(state),
            }
        )
    return {
        "generated_at": datetime.now(UTC),
        "llm_mode": settings.llm_mode,
        "search_mode": settings.search_mode,
        "scope": "实际执行的协议、流程及机械质量检查；Mock 不证明真实生成质量。",
        "total": len(cases),
        "succeeded": sum(c["status"] == "succeeded" for c in cases),
        "all_mechanical_checks_passed": all(all(c["checks"].values()) for c in cases),
        "cases": cases,
    }
