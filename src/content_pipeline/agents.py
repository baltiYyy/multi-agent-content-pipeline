"""Business decisions live here; routing and counters live in workflow.py."""

import asyncio
import re
from collections.abc import Callable
from math import ceil

from .budget import BudgetExceeded
from .config import Settings
from .evidence import focus_excerpt
from .models import (
    Approval,
    ChapterOutline,
    ContentRequest,
    DistributionResult,
    ErrorInfo,
    IntentSearchResult,
    LongReviewAssessment,
    PartialScript,
    Platform,
    PlatformDraft,
    PlatformPlan,
    RejectedCandidate,
    ReviewAssessment,
    ReviewLocation,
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

OUTLINE_BATCH_CHAPTERS = 8
REVIEW_WINDOW_SECONDS = 300
REVIEW_WINDOW_CHARACTERS = 24_000


def allocate_chapter_seconds(total: int, chapters: list[ChapterOutline]) -> list[int]:
    # Give every section a stable share and distribute the remaining half by
    # content weight. This avoids very short sections or unbounded model calls.
    count = len(chapters)
    minimum = total // (2 * count)
    remaining = total - minimum * count
    weights = sum(chapter.duration_weight for chapter in chapters)
    shares = [divmod(remaining * chapter.duration_weight, weights) for chapter in chapters]
    assigned = [minimum + whole for whole, _ in shares]
    order = sorted(range(count), key=lambda index: -shares[index][1])
    for index in order[: total - sum(assigned)]:
        assigned[index] += 1
    return assigned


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
            validation_context={
                "source_ids": [source.source_id for source in bundle.sources],
                "news_anchor_source_ids": bundle.news_anchor_source_ids,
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


def bounded_evidence(evidence: list[dict], query: str, limit: int) -> list[dict]:
    return [
        {**source, "excerpt": focus_excerpt(source["excerpt"], query, limit)} for source in evidence
    ]


def revision_scope(
    previous: ScriptResult, feedback: ReviewResult | None
) -> dict[int, list[str]] | None:
    """Map all blocking issues by chapter; an incomplete mapping requires a full revision."""
    if feedback is None or not feedback.issues or not previous.chapters:
        return None
    by_issue: dict[int, set[int]] = {}
    for location in feedback.issue_locations:
        if location.scope == "global":
            return None
        chapters = set(location.chapter_numbers)
        for shot_number in location.shot_numbers:
            chapters.update(
                number
                for number, chapter in enumerate(previous.chapters, 1)
                if chapter.first_shot <= shot_number <= chapter.last_shot
            )
        if chapters and chapters <= set(range(1, len(previous.chapters) + 1)):
            by_issue.setdefault(location.issue_number, set()).update(chapters)
    if set(by_issue) != set(range(1, len(feedback.issues) + 1)):
        return None
    by_chapter: dict[int, list[str]] = {}
    for number, issue in enumerate(feedback.issues, 1):
        for chapter in sorted(by_issue[number]):
            by_chapter.setdefault(chapter, []).append(issue)
    return by_chapter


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
        on_chapter: Callable[[PartialScript], None] | None = None,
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
                payload,
                target,
                previous,
                feedback if not human_feedback else None,
                revision,
                on_chapter,
            )
        else:
            if previous is not None:
                payload["previous_script"] = previous.model_dump(
                    include={"shots", "hook", "ending", "factual_source_ids"}
                )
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

    async def _plan_long_script(self, shared, evidence, count, previous):
        batches, remainder = divmod(count, OUTLINE_BATCH_CHAPTERS)
        batch_sizes = [OUTLINE_BATCH_CHAPTERS] * batches + ([remainder] if remainder else [])
        chapters, continuity, attempts = [], "", 0
        for size in batch_sizes:
            start = len(chapters)
            payload = {
                **shared,
                "chapter_count": size,
                "first_chapter": start + 1,
                "total_chapters": count,
                "continuity": continuity,
                "previous_goal": chapters[-1].goal if chapters else "",
                "evidence": bounded_evidence(
                    evidence, f"{shared['brief']} {shared['topic']['core_idea']}", 900
                ),
            }
            if previous is not None:
                payload["previous_outline"] = [
                    chapter.model_dump(include={"title", "goal"})
                    for chapter in previous.chapters[start : start + size]
                ]
                payload["previous_continuity"] = previous.continuity
            batch, used = await self.model.generate(
                "script_outline", ScriptOutline, payload, validation_context={"chapter_count": size}
            )
            attempts += used
            continuity = continuity or batch.continuity
            chapters.extend(batch.chapters)
        return ScriptOutline(chapters=chapters, continuity=continuity), attempts

    async def _long_script(self, payload, target, previous, feedback, revision, on_chapter):
        count = ceil(target / 60)
        shared = {key: value for key, value in payload.items() if key != "evidence"}
        evidence, topic = payload["evidence"], shared["topic"]
        focus = revision_scope(previous, feedback) if previous is not None else None
        if focus is not None and not previous.continuity:
            focus = None
        old_chapters = (
            [previous.shots[c.first_shot - 1 : c.last_shot] for c in previous.chapters]
            if previous is not None
            else []
        )
        if focus is not None:
            outline, attempts = (
                ScriptOutline(
                    chapters=[
                        c.model_dump(include={"title", "goal", "duration_weight"})
                        for c in previous.chapters
                    ],
                    continuity=previous.continuity,
                ),
                0,
            )
            chapter_seconds = [
                sum(shot.duration_seconds for shot in shots) for shots in old_chapters
            ]
            count = len(outline.chapters)
        else:
            outline, attempts = await self._plan_long_script(shared, evidence, count, previous)
            chapter_seconds = allocate_chapter_seconds(target, outline.chapters)
        chapters, shots, citations = [], [], []
        elapsed = 0
        segment_topic = {key: value for key, value in topic.items() if key != "core_idea"}
        for index, (chapter, seconds) in enumerate(
            zip(outline.chapters, chapter_seconds, strict=True), 1
        ):
            prior_shots = old_chapters[index - 1] if index <= len(old_chapters) else []
            if focus is not None and index not in focus:
                saved = previous.chapters[index - 1]
                updated_shots = prior_shots
                exit_context = saved.exit_context
                chapter_citations = (
                    saved.factual_source_ids
                    if saved.factual_source_ids is not None
                    else previous.factual_source_ids
                )
            else:
                segment_payload = {
                    **shared,
                    "topic": segment_topic,
                    "chapter_index": index,
                    "chapter_count": count,
                    "chapter": chapter.model_dump(),
                    "continuity": outline.continuity,
                    "previous_exit": chapters[-1].exit_context if chapters else "",
                    "next_goal": outline.chapters[index].goal if index < count else "",
                    "start_seconds": elapsed,
                    "duration_seconds": seconds,
                }
                query = f"{chapter.title} {chapter.goal}"
                if previous is not None:
                    segment_payload["previous_shots"] = [s.model_dump() for s in prior_shots]
                    query += " " + " ".join(s.dialogue for s in prior_shots)
                if focus is not None:
                    segment_payload["review_feedback"] = {"issues": focus[index]}
                    query += " " + " ".join(focus[index])
                    segment_payload["next_entry"] = (
                        previous.shots[previous.chapters[index].first_shot - 1].dialogue
                        if index < count and index + 1 not in focus
                        else ""
                    )
                segment_payload["evidence"] = bounded_evidence(evidence, query, 750)
                segment, used = await self.model.generate(
                    "script_segment",
                    ScriptSegment,
                    segment_payload,
                    validation_context={
                        "target_duration_seconds": seconds,
                        "source_ids": topic["source_ids"],
                    },
                )
                attempts += used
                updated_shots = segment.shots
                exit_context = segment.exit_context
                chapter_citations = segment.factual_source_ids
            first_shot = len(shots) + 1
            for shot in updated_shots:
                shots.append(shot.model_copy(update={"shot_number": len(shots) + 1}))
            chapters.append(
                ScriptChapter(
                    **chapter.model_dump(),
                    planned_seconds=seconds,
                    first_shot=first_shot,
                    last_shot=len(shots),
                    exit_context=exit_context,
                    factual_source_ids=chapter_citations,
                )
            )
            citations.extend(chapter_citations)
            elapsed += seconds
            if on_chapter is not None and elapsed < target:
                # The completed prefix is safe to export, but cannot enter Review or Distribution.
                on_chapter(
                    PartialScript(
                        title=topic["title"],
                        target_audience=topic["target_audience"],
                        hook=shots[0].dialogue,
                        ending=shots[-1].dialogue,
                        shots=shots,
                        factual_source_ids=list(dict.fromkeys(citations)),
                        revision=revision,
                        target_duration_seconds=target,
                        chapters=chapters,
                    )
                )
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


def review_locations(assessment: ReviewAssessment, script: ScriptResult, rules: list[str]):
    locations = []
    for location in getattr(assessment, "issue_locations", []):
        if (
            location.issue_number <= len(assessment.issues)
            and all(n <= len(script.shots) for n in location.shot_numbers)
            and all(n <= len(script.chapters) for n in location.chapter_numbers)
        ):
            locations.append(location)
    if script.chapters:
        for number, issue in enumerate(rules, len(assessment.issues) + 1):
            shot = re.match(r"镜头(\d+)口播过密", issue)
            if shot:
                locations.append(
                    ReviewLocation(issue_number=number, scope="local", shot_numbers=[int(shot[1])])
                )
            else:
                locations.append(ReviewLocation(issue_number=number, scope="global"))
    return locations


def uses_review_windows(script: ScriptResult, shots: list[dict]) -> bool:
    return bool(script.chapters) and (
        script.total_duration_seconds > REVIEW_WINDOW_SECONDS
        or sum(shot_review_size(shot) for shot in shots) > REVIEW_WINDOW_CHARACTERS
    )


def shot_review_size(shot: dict) -> int:
    return sum(len(str(value)) for value in shot.values())


def review_windows(shots: list[dict]):
    window, seconds, characters = [], 0, 0
    for shot in shots:
        duration, size = shot["duration_seconds"], shot_review_size(shot)
        if window and (
            seconds + duration > 180 or characters + size > REVIEW_WINDOW_CHARACTERS // 2
        ):
            yield window
            window, seconds, characters = [], 0, 0
        window.append(shot)
        seconds += duration
        characters += size
    if window:
        yield window


def chapter_overview(script: ScriptResult) -> list[dict]:
    # Keep one entry for every chapter. The per-entry text budget shrinks as count grows.
    limit = min(160, 3600 // len(script.chapters))
    return [
        {
            "number": index,
            "title": chapter.title[:limit],
            "goal": chapter.goal[:limit],
            "first_shot": chapter.first_shot,
            "last_shot": chapter.last_shot,
            "entry": script.shots[chapter.first_shot - 1].dialogue[: limit // 2],
            "exit": chapter.exit_context[: limit // 2],
            "source_ids": chapter.factual_source_ids,
        }
        for index, chapter in enumerate(script.chapters, 1)
    ]


def merge_window_reviews(assessments, threshold: int) -> LongReviewAssessment:
    dimensions, issues, critical, suggestions, locations = {}, [], [], [], []
    for assessment, chapter_scope, shot_scope in assessments:
        for dimension in assessment.dimensions:
            current = dimensions.get(dimension.dimension)
            if current is None or dimension.score < current.score:
                dimensions[dimension.dimension] = dimension
        findings = list(assessment.issues)
        if not findings:
            findings = [
                f"{item.dimension}：{item.reason}"
                for item in assessment.dimensions
                if item.score < threshold
            ]
        for number, issue in enumerate(findings, 1):
            issues.append(issue)
            if issue in assessment.critical_issues:
                critical.append(issue)
            matches = [
                item
                for item in assessment.issue_locations
                if item.issue_number == number
                and all(shot in shot_scope for shot in item.shot_numbers)
                and (not chapter_scope or set(item.chapter_numbers) <= set(chapter_scope))
            ]
            located = [
                item
                for item in matches
                if item.scope == "global" or item.shot_numbers or item.chapter_numbers
            ]
            if located:
                locations.extend(
                    item.model_copy(update={"issue_number": len(issues)}) for item in located
                )
            elif chapter_scope:
                locations.append(
                    ReviewLocation(
                        issue_number=len(issues), scope="local", chapter_numbers=chapter_scope
                    )
                )
            else:
                locations.append(ReviewLocation(issue_number=len(issues), scope="global"))
        suggestions.extend(assessment.suggestions)
    return LongReviewAssessment(
        dimensions=list(dimensions.values()),
        issues=issues,
        critical_issues=critical,
        suggestions=list(dict.fromkeys(suggestions)),
        issue_locations=locations,
        overall_reason=f"已汇总 {len(assessments) - 1} 个审核窗口和一次全片一致性检查。",
    )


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
        evidence = cited_context(topic)
        if script.chapters:
            for shot in current_script["shots"]:
                # BGM and transition rarely determine a factual or narration issue.
                for key in ("bgm", "transition"):
                    shot.pop(key)
            for chapter in current_script["chapters"]:
                chapter.pop("exit_context")
            if not uses_review_windows(script, current_script["shots"]):
                spoken_and_visual = " ".join(
                    f"{shot.dialogue} {shot.visual}" for shot in script.shots
                )
                evidence = bounded_evidence(evidence, f"{brief} {spoken_and_visual}", 1600)
        request = {
            "brief": brief,
            "topic": topic.model_dump(
                include={"title", "target_audience", "core_idea", "recommended_duration_seconds"}
            ),
            "script": current_script,
            "evidence": evidence,
            "source_types": topic.search.allowed_source_types,
            "rule_issues": rules,
            "threshold": self.settings.review_min_score,
        }
        if uses_review_windows(script, current_script["shots"]):
            assessment, attempts = await self._review_windows(request, script, evidence)
        else:
            assessment, attempts = await self.model.generate(
                "review_long" if script.chapters else "review",
                LongReviewAssessment if script.chapters else ReviewAssessment,
                request,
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
            **assessment.model_dump(exclude={"issues", "suggestions", "issue_locations"}),
            issues=issues,
            suggestions=suggestions,
            rule_issues=rules,
            run_id=script.run_id,
            attempt=attempt,
            script_revision=script.revision,
            status="REJECT" if rejected else "PASS",
            evaluation_mode=self.model.mode,
            issue_locations=review_locations(assessment, script, rules),
        ), attempts

    async def _review_windows(self, request, script, full_evidence):
        assessments, attempts = [], 0
        chapters = request["script"]["chapters"]
        for window in review_windows(request["script"]["shots"]):
            first, last = window[0]["shot_number"], window[-1]["shot_number"]
            scope = [
                index
                for index, chapter in enumerate(chapters, 1)
                if first <= chapter["last_shot"] and last >= chapter["first_shot"]
            ]
            subscript = {
                "revision": script.revision,
                "shots": window,
                "chapters": [{"number": index, **chapters[index - 1]} for index in scope],
                "continuity": script.continuity,
            }
            query = " ".join(f"{shot['dialogue']} {shot['visual']}" for shot in window)
            assessment, used = await self.model.generate(
                "review_long",
                LongReviewAssessment,
                {
                    **request,
                    "script": subscript,
                    "evidence": bounded_evidence(full_evidence, query, 1600),
                    "rule_issues": [],
                    "review_scope": "window",
                },
            )
            assessments.append((assessment, scope, range(first, last + 1)))
            attempts += used
        overview = {
            "revision": script.revision,
            "continuity": script.continuity,
            "hook": script.hook[:180],
            "ending": script.ending[:180],
            "chapters": chapter_overview(script),
        }
        assessment, used = await self.model.generate(
            "review_long",
            LongReviewAssessment,
            {
                **request,
                "script": overview,
                "evidence": bounded_evidence(full_evidence, request["brief"], 900),
                "rule_issues": [],
                "review_scope": "global_consistency",
            },
        )
        assessments.append((assessment, [], range(1, len(script.shots) + 1)))
        return merge_window_reviews(assessments, self.settings.review_min_score), attempts + used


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
            if uses_review_windows(script, cues["shots"]):
                cues.pop("shots")
                cues["chapters"] = chapter_overview(script)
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
