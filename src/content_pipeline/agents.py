"""Business decisions live here; routing and counters live in workflow.py."""

from .config import Settings
from .models import (
    ContentRequest,
    Platform,
    PlatformDraft,
    PlatformPlan,
    ReviewAssessment,
    ReviewResult,
    ScriptDraft,
    ScriptResult,
    Source,
    TopicDraft,
    TopicResult,
    TraceEvent,
)
from .runtime import ModelGateway
from .search import SearchService


def source_context(source: Source, *, include_passage: bool = True) -> dict:
    context = source.model_dump(mode="json", exclude={"retrieved_at", "raw_characters"})
    passage = context.pop("snippet")
    if include_passage:
        context["excerpt"] = passage
    return context


def cited_context(topic: TopicResult) -> list[dict]:
    return [
        source_context(source)
        for source in topic.search.sources
        if source.source_id in topic.source_ids
    ]


def script_context(script: ScriptResult) -> dict:
    return script.model_dump(exclude={"run_id", "schema_version", "created_at", "generation_mode"})


class TopicAgent:
    def __init__(self, model: ModelGateway, search: SearchService):
        self.model, self.search = model, search

    async def run(self, request: ContentRequest, run_id: str):
        # Production instructions belong in the model prompt, not in the news query.
        focus = " 人工智能 AI 消费电子" if request.category == "科技" else ""
        bundle, tool_attempts = await self.search.search(
            request.category,
            f"{request.category}{focus} 官方发布 最新新闻",
        )
        draft, attempts = await self.model.generate(
            "topic",
            TopicDraft,
            {
                "request": request.model_dump(exclude={"platforms"}),
                "search": {
                    "mode": bundle.mode,
                    "sources": [source_context(source) for source in bundle.sources],
                },
            },
        )
        # Use a second validated boundary to prevent invented source references.
        topic = TopicResult(
            **draft.model_dump(),
            run_id=run_id,
            category=request.category,
            recommended_duration_seconds=request.duration_seconds,
            search=bundle,
            generation_mode=self.model.mode,
        )
        return topic, [
            TraceEvent(
                node="topic.search",
                action="completed",
                attempts=tool_attempts,
                detail=f"{bundle.provider}/{bundle.mode}",
            ),
            TraceEvent(node="topic", action="completed", attempts=attempts),
        ]


class ScriptAgent:
    def __init__(self, model: ModelGateway):
        self.model = model

    async def run(self, state):
        topic = state["topic"]
        payload = {
            "brief": state["request"].brief,
            "topic": topic.model_dump(
                include={
                    "title",
                    "target_audience",
                    "category",
                    "core_idea",
                    "recommended_duration_seconds",
                    "source_ids",
                }
            ),
            "evidence": cited_context(topic),
        }
        if previous := state["script"]:
            payload["previous_script"] = script_context(previous)
            # The previous review concerns the current script; earlier feedback stays in the log.
            if state["reviews"]:
                latest = state["reviews"][-1]
                payload["review_feedback"] = {
                    "issues": list(dict.fromkeys(latest.issues)),
                    "suggestions": [
                        text
                        for text in dict.fromkeys(latest.suggestions)
                        if text not in latest.issues
                    ],
                }
        if state["human_feedback"]:
            payload["human_feedback"] = state["human_feedback"]
        draft, attempts = await self.model.generate(
            "script",
            ScriptDraft,
            payload,
        )
        return ScriptResult(
            **draft.model_dump(),
            run_id=state["run_id"],
            revision=len(state["scripts"]) + 1,
            generation_mode=self.model.mode,
        ), attempts


def check_script_rules(script: ScriptResult, topic: TopicResult, settings: Settings) -> list[str]:
    issues = []
    if script.title != topic.title or script.target_audience != topic.target_audience:
        issues.append("脚本标题或受众偏离原选题，请保留原始选题。")
    if script.total_duration_seconds != topic.recommended_duration_seconds:
        issues.append("总时长与创作需求不一致。")
    if not set(script.factual_source_ids).issubset(set(topic.source_ids)):
        issues.append("脚本引用了选题之外的来源。")
    for shot in script.shots:
        if (
            not settings.minimum_shot_seconds
            <= shot.duration_seconds
            <= settings.maximum_shot_seconds
        ):
            issues.append(f"镜头{shot.shot_number}时长超出配置的节奏范围。")
        if len(shot.dialogue) > shot.duration_seconds * 6:
            issues.append(f"镜头{shot.shot_number}口播过密，需减少台词或调整时长。")
    return issues


class ReviewAgent:
    def __init__(self, model: ModelGateway, settings: Settings):
        self.model, self.settings = model, settings

    async def run(self, state):
        topic, script = state["topic"], state["script"]
        rules = check_script_rules(script, topic, self.settings)
        assessment, attempts = await self.model.generate(
            "review",
            ReviewAssessment,
            {
                "brief": state["request"].brief,
                "topic": topic.model_dump(
                    include={
                        "title",
                        "target_audience",
                        "core_idea",
                        "recommended_duration_seconds",
                    }
                ),
                "script": script_context(script),
                "evidence": cited_context(topic),
                "rule_issues": rules,
                "threshold": self.settings.review_min_score,
            },
        )
        issues = assessment.issues + rules
        suggestions = list(assessment.suggestions) + rules
        low_scores = [
            d.dimension for d in assessment.dimensions if d.score < self.settings.review_min_score
        ]
        if low_scores and not suggestions:
            suggestions.append("改善以下低分维度并补充具体说明：" + ", ".join(low_scores))
        # Suggestions can be advisory on an otherwise valid script. Block on actual
        # issues, deterministic violations or a score below the configured threshold.
        rejected = bool(issues or low_scores)
        return ReviewResult(
            **assessment.model_dump(exclude={"issues", "suggestions"}),
            issues=issues,
            suggestions=suggestions,
            rule_issues=rules,
            run_id=state["run_id"],
            attempt=state["review_attempts"] + 1,
            script_revision=state["script"].revision,
            status="REJECT" if rejected else "PASS",
            evaluation_mode=self.model.mode,
        ), attempts


class DistributionAgent:
    def __init__(self, model: ModelGateway):
        self.model = model

    async def run(self, state, platform: Platform):
        topic, script = state["topic"], state["script"]
        cues = script.model_dump(
            include={
                "title": True,
                "target_audience": True,
                "total_duration_seconds": True,
                "hook": True,
                "ending": True,
                "factual_source_ids": True,
                "shots": {"__all__": {"shot_number", "visual", "dialogue", "duration_seconds"}},
            }
        )
        draft, attempts = await self.model.generate(
            "distribution",
            PlatformDraft,
            {
                "category": topic.category,
                "approved_script": cues,
                "sources": [
                    source_context(source, include_passage=False)
                    for source in topic.search.sources
                    if source.source_id in script.factual_source_ids
                ],
                "platform": platform,
            },
        )
        return PlatformPlan(
            **draft.model_dump(),
            platform=platform,
            generation_mode=self.model.mode,
        ), attempts
