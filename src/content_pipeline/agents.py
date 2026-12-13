"""Business decisions live here; routing and counters live in workflow.py."""

import asyncio
from math import ceil

from .budget import BudgetExceeded
from .config import Settings
from .models import (
    Approval,
    ContentRequest,
    DistributionResult,
    ErrorInfo,
    IntentSearchResult,
    Platform,
    PlatformDraft,
    PlatformPlan,
    RejectedCandidate,
    ReviewAssessment,
    ReviewResult,
    ScriptChapter,
    ScriptDraft,
    ScriptOutline,
    ScriptResult,
    ScriptSegment,
    SearchBundle,
    SearchPlan,
    SearchTrace,
    Source,
    TopicDraft,
    TopicResult,
    TraceEvent,
    utc_now,
)
from .retrieval import rank_sources
from .runtime import PipelineFailure, StructuredModel
from .search import SearchService


def source_context(source: Source, *, include_passage: bool = True) -> dict:
    context = source.model_dump(
        mode="json", exclude={"retrieved_at", "raw_characters", "provider_score"}
    )
    passage = context.pop("snippet")
    if context.get("source_type") is None:
        context.pop("source_type", None)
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
    def __init__(self, model: StructuredModel, search: SearchService):
        self.model, self.search = model, search

    async def plan(self, request: ContentRequest) -> tuple[SearchPlan, int]:
        context = request.model_dump(include={"category", "brief"})
        context["current_date_utc"] = utc_now().date().isoformat()
        intents = self.search.settings.source_policy.category(request.category).intents
        context["intent_kinds"] = {key: rule.label for key, rule in intents.items()}
        return await self.model.generate(
            "search_plan", SearchPlan, context, validation_context={"allowed_intents": intents}
        )

    async def retrieve(self, request: ContentRequest, plan: SearchPlan):
        slots = asyncio.Semaphore(3)
        intents = self.search.settings.source_policy.category(request.category).intents

        async def query(intent):
            try:
                async with slots:
                    bundle, attempts = await self.search.search(
                        request.category, intent.query, kind=intent.kind
                    )
            except (PipelineFailure, BudgetExceeded) as exc:
                return None, IntentSearchResult(
                    kind=intent.kind,
                    label=intents[intent.kind].label,
                    status="failed",
                    attempts=exc.error.attempts,
                    returned=0,
                    error=exc.error,
                )
            return bundle, IntentSearchResult(
                kind=intent.kind,
                label=intents[intent.kind].label,
                status="completed",
                attempts=attempts,
                returned=len(bundle.sources),
            )

        results = await asyncio.gather(*(query(intent) for intent in plan.intents))
        top_n = self.search.settings.search_top_n
        bundle, ranking, duplicates = rank_sources(
            [
                (intent, result)
                for intent, (result, _) in zip(plan.intents, results, strict=True)
                if result is not None
            ],
            request,
            top_n,
            self.search.settings.source_policy,
        )
        return bundle, SearchTrace(
            top_n=top_n,
            queries=[trace for _, trace in results],
            duplicates=duplicates,
            ranking=ranking,
        )

    @staticmethod
    def search_error(bundle, trace: SearchTrace) -> ErrorInfo | None:
        errors = [query.error for query in trace.queries if query.error is not None]
        if budget := next((error for error in errors if error.kind.startswith("budget_")), None):
            return budget
        if bundle is not None:
            if bundle.news_anchor_source_ids == []:
                return ErrorInfo(
                    node="topic.search",
                    kind="tool",
                    attempts=sum(q.attempts for q in trace.queries),
                    message="检索到背景资料，但没有符合近一周日期要求的新闻主来源。",
                )
            return None
        if errors:
            return errors[0]
        return ErrorInfo(
            node="topic.search", kind="tool", attempts=1, message="未检索到与意图相关的可用来源。"
        )

    async def select(self, request: ContentRequest, run_id: str, bundle: SearchBundle):
        draft, attempts = await self.model.generate(
            "topic",
            TopicDraft,
            {
                "request": request.model_dump(exclude={"platforms"}),
                "search": {
                    "mode": bundle.mode,
                    "sources": [source_context(source) for source in bundle.sources],
                    **(
                        {"news_anchor_source_ids": bundle.news_anchor_source_ids}
                        if bundle.news_anchor_source_ids
                        else {}
                    ),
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
        return topic, attempts

    async def run(self, request: ContentRequest, run_id: str):
        plan, plan_attempts = await self.plan(request)
        bundle, trace = await self.retrieve(request, plan)
        if error := self.search_error(bundle, trace):
            raise PipelineFailure(error)
        topic, attempts = await self.select(request, run_id, bundle)
        return topic, [
            TraceEvent(node="topic.plan", action="completed", attempts=plan_attempts),
            TraceEvent(
                node="topic.search",
                action="completed",
                attempts=sum(query.attempts for query in trace.queries),
                detail=f"{bundle.provider}/{bundle.mode}",
            ),
            TraceEvent(node="topic", action="completed", attempts=attempts),
        ]


class ScriptAgent:
    def __init__(self, model: StructuredModel):
        self.model = model

    async def run(
        self,
        brief: str,
        topic: TopicResult,
        revision: int,
        *,
        previous: ScriptResult | None = None,
        feedback: ReviewResult | None = None,
        human_feedback: str = "",
    ):
        payload = {
            "brief": brief,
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
        if feedback is not None:
            payload["review_feedback"] = {
                "issues": list(dict.fromkeys(feedback.issues)),
                "suggestions": [
                    text
                    for text in dict.fromkeys(feedback.suggestions)
                    if text not in feedback.issues
                ],
            }
        if human_feedback:
            payload["human_feedback"] = human_feedback
        target = topic.recommended_duration_seconds
        chapters, continuity = [], ""
        if target > 90:
            draft, chapters, continuity, attempts = await self._long_script(
                payload, target, previous
            )
        else:
            if previous is not None:
                payload["previous_script"] = script_context(previous)
            draft, attempts = await self.model.generate(
                "script",
                ScriptDraft,
                payload,
                validation_context={"target_duration_seconds": target},
            )
        return ScriptResult(
            **draft.model_dump(),
            run_id=topic.run_id,
            revision=revision,
            generation_mode=self.model.mode,
            target_duration_seconds=target,
            chapters=chapters,
            continuity=continuity,
        ), attempts

    async def _long_script(self, payload, target, previous):
        count = ceil(target / 60)
        base, remainder = divmod(target, count)
        chapter_seconds = [base + (index < remainder) for index in range(count)]
        outline_payload = {**payload, "chapter_seconds": chapter_seconds}
        if previous is not None:
            outline_payload["previous_outline"] = [
                chapter.model_dump(include={"title", "goal"}) for chapter in previous.chapters
            ]
            if previous.continuity:
                outline_payload["previous_continuity"] = previous.continuity
        outline, attempts = await self.model.generate(
            "script_outline",
            ScriptOutline,
            outline_payload,
            validation_context={"chapter_count": count},
        )
        chapters, shots, citations = [], [], []
        elapsed = 0
        for index, (chapter, seconds) in enumerate(
            zip(outline.chapters, chapter_seconds, strict=True)
        ):
            segment_payload = {
                **payload,
                "chapter_index": index + 1,
                "chapter_count": count,
                "chapter": chapter.model_dump(),
                "continuity": outline.continuity,
                "previous_exit": chapters[-1].exit_context if chapters else "",
                "next_goal": outline.chapters[index + 1].goal if index + 1 < count else "",
                "start_seconds": elapsed,
                "duration_seconds": seconds,
            }
            if previous is not None:
                # Match by time so scripts with a different number of shots still work.
                in_range, cursor = [], 0
                for shot in previous.shots:
                    end = cursor + shot.duration_seconds
                    if cursor < elapsed + seconds and end > elapsed:
                        in_range.append(shot.model_dump())
                    cursor = end
                segment_payload["previous_shots"] = in_range
            segment, used = await self.model.generate(
                "script_segment",
                ScriptSegment,
                segment_payload,
                validation_context={"target_duration_seconds": seconds},
            )
            attempts += used
            first_shot = len(shots) + 1
            for shot in segment.shots:
                shots.append(shot.model_copy(update={"shot_number": len(shots) + 1}))
            chapters.append(
                ScriptChapter(
                    **chapter.model_dump(),
                    first_shot=first_shot,
                    last_shot=len(shots),
                    exit_context=segment.exit_context,
                )
            )
            citations.extend(segment.factual_source_ids)
            elapsed += seconds
        topic = payload["topic"]
        draft = ScriptDraft(
            title=topic["title"],
            target_audience=topic["target_audience"],
            hook=shots[0].dialogue,
            ending=shots[-1].dialogue,
            shots=shots,
            factual_source_ids=list(dict.fromkeys(citations)),
        )
        return draft, chapters, outline.continuity, attempts


def check_script_rules(script: ScriptResult, topic: TopicResult, settings: Settings) -> list[str]:
    issues = []
    if script.title != topic.title or script.target_audience != topic.target_audience:
        issues.append("脚本标题或受众偏离原选题，请保留原始选题。")
    target = topic.recommended_duration_seconds
    if script.total_duration_seconds != target or script.target_duration_seconds not in (
        None,
        target,
    ):
        issues.append("总时长与创作需求不一致。")
    if not set(script.factual_source_ids).issubset(set(topic.source_ids)):
        issues.append("脚本引用了选题之外的来源。")
    allowed = topic.search.allowed_source_types or settings.source_policy.allowed(
        topic.category, is_mock=topic.search.mode == "mock"
    )
    for source in topic.search.sources:
        if source.source_id not in script.factual_source_ids:
            continue
        kind = source.source_type or settings.source_policy.classify(
            topic.category, str(source.url), is_mock=source.is_mock
        )
        if kind not in allowed:
            issues.append(f"来源 {source.source_id} 的类型不在品类白名单中。")
    for shot in script.shots:
        if len(shot.dialogue) > shot.duration_seconds * 6:
            issues.append(f"镜头{shot.shot_number}口播过密，需减少台词或调整时长。")
    return issues


def best_rejected_candidate(
    scripts: list[ScriptResult],
    reviews: list[ReviewResult],
    threshold: int,
) -> RejectedCandidate | None:
    versions = {script.revision for script in scripts}
    rejected = [r for r in reviews if r.status == "REJECT" and r.script_revision in versions]
    if not rejected:
        return None

    def priority(review):
        scores = {dimension.dimension: dimension.score for dimension in review.dimensions}
        return (
            not review.critical_issues
            and not review.rule_issues
            and scores["facts_safety"] >= threshold,
            scores["facts_safety"],
            -len(set(review.critical_issues + review.rule_issues)),
            -len(set(review.issues)),
            sum(scores[key] for key in ("relevance", "structure", "logic", "pacing", "audience")),
            -review.attempt,
        )

    review = max(rejected, key=priority)
    risks = list(dict.fromkeys(review.critical_issues + review.rule_issues + review.issues))
    risks.extend(
        f"{d.dimension} {d.score}/5：{d.reason}" for d in review.dimensions if d.score < threshold
    )
    return RejectedCandidate(
        script_revision=review.script_revision,
        review_attempt=review.attempt,
        unresolved_risks=risks,
    )


class ReviewAgent:
    def __init__(self, model: StructuredModel, settings: Settings):
        self.model, self.settings = model, settings

    async def run(self, brief: str, topic: TopicResult, script: ScriptResult, attempt: int):
        rules = check_script_rules(script, topic, self.settings)
        current_script = script_context(script)
        # Matching metadata is already in topic; discrepant values are still material to Review.
        for key, expected in (
            ("title", topic.title),
            ("target_audience", topic.target_audience),
            ("total_duration_seconds", topic.recommended_duration_seconds),
            ("target_duration_seconds", topic.recommended_duration_seconds),
        ):
            if current_script[key] == expected:
                del current_script[key]
        if not script.chapters:
            current_script.pop("chapters")
            current_script.pop("continuity")
        for key, dialogue in (
            ("hook", script.shots[0].dialogue),
            ("ending", script.shots[-1].dialogue),
        ):
            if current_script[key] == dialogue:
                del current_script[key]
        assessment, attempts = await self.model.generate(
            "review",
            ReviewAssessment,
            {
                "brief": brief,
                "topic": topic.model_dump(
                    include={
                        "title",
                        "target_audience",
                        "core_idea",
                        "recommended_duration_seconds",
                    }
                ),
                "script": current_script,
                "evidence": cited_context(topic),
                "source_types": topic.search.allowed_source_types,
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
            run_id=script.run_id,
            attempt=attempt,
            script_revision=script.revision,
            status="REJECT" if rejected else "PASS",
            evaluation_mode=self.model.mode,
        ), attempts


class DistributionAgent:
    def __init__(self, model: StructuredModel):
        self.model = model

    @staticmethod
    def assemble(
        run_id: str,
        platforms: list[Platform],
        plans: list[PlatformPlan],
        approval: Approval,
    ) -> DistributionResult:
        by_platform = {plan.platform: plan for plan in plans}
        if len(plans) != len(platforms) or set(by_platform) != set(platforms):
            raise RuntimeError("平台分发汇合不完整，这是工作流配置错误")
        return DistributionResult(
            run_id=run_id, approval=approval, plans=[by_platform[p] for p in platforms]
        )

    async def run(self, topic: TopicResult, script: ScriptResult, platform: Platform):
        cues = script.model_dump(
            include={
                "title": True,
                "target_audience": True,
                "total_duration_seconds": True,
                "hook": True,
                "ending": True,
                "factual_source_ids": True,
                "shots": {"__all__": {"shot_number", "visual", "dialogue", "duration_seconds"}},
                "chapters": {"__all__": {"title", "first_shot", "last_shot"}},
            }
        )
        if script.chapters:
            # The narration and chapter boundaries suffice for platform copy.
            for shot in cues["shots"]:
                shot.pop("visual")
        else:
            cues.pop("chapters")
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
