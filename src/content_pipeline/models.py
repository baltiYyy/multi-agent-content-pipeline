"""Validated business contracts. Models never supply workflow IDs or source metadata."""

from __future__ import annotations

import operator
import re
import unicodedata
from datetime import UTC, datetime
from typing import Annotated, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    HttpUrl,
    ModelWrapValidatorHandler,
    StringConstraints,
    ValidationInfo,
    computed_field,
    field_serializer,
    model_validator,
)
from pydantic_core import PydanticCustomError
from typing_extensions import TypedDict

from .config import MIN_VIDEO_SECONDS, BudgetPlan
from .source_policy import Kind

Platform = Literal["抖音", "小红书", "Bilibili"]
Status = Literal["running", "awaiting_human", "succeeded", "failed", "cancelled"]
BudgetKind = Literal["budget_tokens", "budget_time", "budget_search"]
Approval = Literal["automated", "human_override"]
Text = Annotated[str, Field(min_length=1)]


def utc_now() -> datetime:
    return datetime.now(UTC)


class Contract(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


class ContentRequest(Contract):
    category: Text
    brief: Text = "制作面向普通观众的实用短视频，区分事实与观点。"
    audience: Text = "对该品类感兴趣的普通观众"
    duration_seconds: int = Field(default=60, ge=MIN_VIDEO_SECONDS)
    platforms: list[Platform] = Field(default_factory=lambda: ["抖音", "小红书", "Bilibili"])

    @model_validator(mode="after")
    def unique_platforms(self) -> ContentRequest:
        if not self.platforms or len(set(self.platforms)) != len(self.platforms):
            raise ValueError("platforms 必须非空且不可重复")
        return self


class SearchInput(Contract):
    category: Text
    query: Text
    kind: str = ""


class SearchIntent(Contract):
    kind: Kind
    query: str = Field(min_length=4, max_length=160)
    reason: str = Field(min_length=1, max_length=160)


class SearchPlan(Contract):
    intents: list[SearchIntent] = Field(min_length=3, max_length=5)

    @model_validator(mode="after")
    def complementary_intents(self, info: ValidationInfo) -> SearchPlan:
        kinds = {intent.kind for intent in self.intents}
        queries = {
            tuple(sorted(re.findall(r"[^\W_]+", unicodedata.normalize("NFKC", i.query).casefold())))
            for i in self.intents
        }
        if (
            allowed := (info.context or {}).get("allowed_intents")
        ) is not None and not kinds <= set(allowed):
            raise ValueError("检索意图超出品类配置")
        if len(kinds) != len(self.intents) or len(queries) != len(self.intents):
            raise ValueError("检索意图类型与规范化查询均须唯一")
        return self


class Source(Contract):
    source_id: Text
    title: Text
    url: HttpUrl
    snippet: Text
    published_at: str | None = None
    retrieved_at: datetime = Field(default_factory=utc_now)
    is_mock: bool
    raw_characters: int | None = Field(default=None, ge=0)
    provider_score: float | None = Field(default=None, ge=0, le=1)
    source_type: Kind | None = None

    @field_serializer("url")
    def serialize_url(self, value: HttpUrl) -> str:
        # LangGraph's msgpack checkpoint serializer requires plain URL strings.
        return str(value)


class SearchBundle(Contract):
    query: Text
    provider: Text
    mode: Literal["mock", "real"]
    searched_at: datetime = Field(default_factory=utc_now)
    sources: list[Source] = Field(min_length=1)
    news_anchor_source_ids: list[str] | None = None
    allowed_source_types: tuple[Kind, ...] | None = None

    @model_validator(mode="after")
    def provenance(self) -> SearchBundle:
        ids = [item.source_id for item in self.sources]
        if len(ids) != len(set(ids)):
            raise ValueError("重复 source_id")
        if self.news_anchor_source_ids is not None and not set(
            self.news_anchor_source_ids
        ).issubset(ids):
            raise ValueError("新闻主引用必须来自入选来源")
        if any(item.is_mock != (self.mode == "mock") for item in self.sources):
            raise ValueError("来源的模拟标记与搜索模式不一致")
        if self.allowed_source_types is not None and any(
            item.source_type not in self.allowed_source_types
            or (item.source_type == "mock") != item.is_mock
            for item in self.sources
        ):
            raise ValueError("来源类型不在品类白名单内")
        return self


class TopicDraft(Contract):
    title: Text
    target_audience: Text
    expected_heat: Literal["low", "medium", "high"]
    heat_basis: Text = Field(description="模型传播潜力估计依据，不是平台实测热度")
    recommendation_reason: Text
    core_idea: Text
    source_ids: list[Text] = Field(min_length=1)

    @model_validator(mode="after")
    def available_sources(self, info: ValidationInfo) -> TopicDraft:
        context = info.context or {}
        allowed = context.get("source_ids")
        if allowed is not None and not set(self.source_ids) <= set(allowed):
            raise PydanticCustomError("topic_source_ids", "选题引用须来自本轮检索返回的来源 ID")
        anchors = context.get("news_anchor_source_ids")
        if anchors is not None and self.source_ids[0] not in anchors:
            raise PydanticCustomError(
                "topic_source_anchor", "首条引用须来自 news_anchor_source_ids"
            )
        return self


class TopicResult(TopicDraft):
    run_id: Text
    schema_version: Literal["1.0"] = "1.0"
    created_at: datetime = Field(default_factory=utc_now)
    category: Text
    recommended_duration_seconds: int = Field(ge=MIN_VIDEO_SECONDS)
    heat_is_estimate: Literal[True] = True
    search: SearchBundle
    generation_mode: Literal["mock", "real"]

    @model_validator(mode="after")
    def cited_sources_exist(self) -> TopicResult:
        if not set(self.source_ids).issubset({s.source_id for s in self.search.sources}):
            raise ValueError("选题引用了搜索结果以外的 source_id")
        anchors = self.search.news_anchor_source_ids
        if anchors is not None and self.source_ids[0] not in anchors:
            raise ValueError("最近一周新闻任务的主引用必须来自有效发布日期的新闻来源")
        return self


class Shot(Contract):
    shot_number: int = Field(ge=1)
    visual: Text
    dialogue: Text
    duration_seconds: int = Field(ge=1)
    bgm: Text
    transition: Text
    purpose: Text


class ShotSequence(Contract):
    shots: list[Shot] = Field(min_length=1)

    @computed_field
    @property
    def total_duration_seconds(self) -> int:
        return sum(shot.duration_seconds for shot in self.shots)

    @model_validator(mode="wrap")
    @classmethod
    def accept_legacy_total(cls, value, handler: ModelWrapValidatorHandler, info: ValidationInfo):
        reported = None
        if isinstance(value, dict) and "total_duration_seconds" in value:
            value = dict(value)
            reported = value.pop("total_duration_seconds")
            if type(reported) is not int:
                raise ValueError("总时长必须为整数")
        draft = handler(value)
        if reported is not None and reported != draft.total_duration_seconds:
            raise PydanticCustomError(
                "reported_duration_mismatch",
                "镜头合计 {actual} 秒，记录总时长 {target} 秒",
                {"actual": draft.total_duration_seconds, "target": reported},
            )
        target = (info.context or {}).get("target_duration_seconds")
        if target is not None and target != draft.total_duration_seconds:
            raise PydanticCustomError(
                "target_duration_mismatch",
                "镜头合计 {actual} 秒，目标 {target} 秒",
                {"actual": draft.total_duration_seconds, "target": target},
            )
        return draft

    @model_validator(mode="after")
    def continuous_shot_numbers(self) -> ShotSequence:
        if [s.shot_number for s in self.shots] != list(range(1, len(self.shots) + 1)):
            raise PydanticCustomError("shot_sequence", "镜头号必须从 1 开始连续递增")
        return self


class ScriptDraft(ShotSequence):
    title: Text
    target_audience: Text
    hook: Text
    ending: Text
    factual_source_ids: list[Text]


class ChapterOutline(Contract):
    title: str = Field(min_length=1, max_length=80)
    goal: str = Field(min_length=1, max_length=240)
    duration_weight: int = Field(default=3, ge=1, le=5)


class ScriptOutline(Contract):
    continuity: str = Field(min_length=1, max_length=360)
    chapters: list[ChapterOutline] = Field(min_length=1)

    @model_validator(mode="after")
    def chapter_count(self, info: ValidationInfo) -> ScriptOutline:
        count = (info.context or {}).get("chapter_count")
        if count is not None and len(self.chapters) != count:
            raise PydanticCustomError(
                "chapter_count_mismatch",
                "大纲返回 {actual} 段，目标 {target} 段",
                {"actual": len(self.chapters), "target": count},
            )
        return self


class ScriptSegment(ShotSequence):
    exit_context: str = Field(min_length=1, max_length=260)
    factual_source_ids: list[Text]

    @model_validator(mode="after")
    def bounded_generated_chapter(self, info: ValidationInfo) -> ScriptSegment:
        context = info.context or {}
        allowed = context.get("source_ids")
        if allowed is not None and not set(self.factual_source_ids) <= set(allowed):
            raise PydanticCustomError("source_ids_invalid", "引用须来自本章 evidence 提供的来源 ID")
        if (
            sum(len(shot.visual) + len(shot.dialogue) + len(shot.purpose) for shot in self.shots)
            > 10_000
        ):
            raise PydanticCustomError(
                "chapter_text_limit", "单章镜头文字超过 10,000 字符，请精简画面和口播"
            )
        if previous := context.get("previous_shots"):
            first = context["first_previous_shot"]
            editable = context["editable_shots"]
            if len(self.shots) != len(previous) or any(
                new.model_dump(exclude={"shot_number"}) != old.model_dump(exclude={"shot_number"})
                for index, (old, new) in enumerate(zip(previous, self.shots, strict=True), first)
                if index not in editable
            ):
                raise PydanticCustomError(
                    "unrelated_shots_changed",
                    "仅改动审核指定的原始镜头 {allowed}，保持镜头数量和其余镜头字段不变",
                    {"allowed": ", ".join(map(str, sorted(editable)))},
                )
        return self


class ScriptChapter(ChapterOutline):
    first_shot: int = Field(ge=1)
    last_shot: int = Field(ge=1)
    exit_context: str = Field(min_length=1, max_length=260)
    factual_source_ids: list[Text] | None = None
    planned_seconds: int | None = Field(default=None, gt=0)


class ScriptResult(ScriptDraft):
    run_id: Text
    schema_version: Literal["1.0"] = "1.0"
    created_at: datetime = Field(default_factory=utc_now)
    revision: int = Field(ge=1)
    generation_mode: Literal["mock", "real"]
    target_duration_seconds: int | None = Field(default=None, ge=MIN_VIDEO_SECONDS)
    chapters: list[ScriptChapter] = Field(default_factory=list)
    continuity: str = ""

    @model_validator(mode="after")
    def chapter_coverage(self) -> ScriptResult:
        if (
            self.target_duration_seconds is not None
            and self.target_duration_seconds != self.total_duration_seconds
        ):
            raise ValueError("实际总时长必须等于目标时长")
        next_shot = 1
        for chapter in self.chapters:
            if chapter.first_shot != next_shot or chapter.last_shot < next_shot:
                raise ValueError("分段镜头范围必须连续")
            if chapter.planned_seconds is not None and chapter.planned_seconds != sum(
                shot.duration_seconds
                for shot in self.shots[chapter.first_shot - 1 : chapter.last_shot]
            ):
                raise ValueError("分段实际时长须与规划一致")
            next_shot = chapter.last_shot + 1
        if self.chapters and next_shot != len(self.shots) + 1:
            raise ValueError("分段范围必须覆盖所有镜头")
        return self


class PartialScript(ScriptDraft):
    status: Literal["INCOMPLETE"] = "INCOMPLETE"
    revision: int = Field(ge=1)
    target_duration_seconds: int = Field(ge=MIN_VIDEO_SECONDS)
    chapters: list[ScriptChapter] = Field(min_length=1)
    planned_chapter_count: int | None = Field(default=None, gt=0)

    @model_validator(mode="after")
    def incomplete_prefix(self) -> PartialScript:
        if (
            self.planned_chapter_count is not None
            and len(self.chapters) >= self.planned_chapter_count
        ):
            raise ValueError("未完成分镜的章节数量须小于计划")
        if self.total_duration_seconds >= self.target_duration_seconds:
            raise ValueError("未完成分镜的实际时长须小于目标")
        next_shot = 1
        for chapter in self.chapters:
            if chapter.first_shot != next_shot or chapter.last_shot < next_shot:
                raise ValueError("未完成分镜的章节范围不连续")
            next_shot = chapter.last_shot + 1
        if next_shot != len(self.shots) + 1:
            raise ValueError("未完成分镜的章节须覆盖全部已生成镜头")
        return self


class ReviewDimension(Contract):
    dimension: Literal["relevance", "structure", "logic", "pacing", "audience", "facts_safety"]
    score: int = Field(ge=0, le=5)
    reason: Text


IssueSeverity = Literal["Critical", "Major", "Minor"]
IssueKind = Literal["facts", "safety", "sources", "brief", "logic", "production", "style", "other"]


class IssueGrade(Contract):
    issue_number: int = Field(ge=1)
    severity: IssueSeverity
    kind: IssueKind
    evidence: Annotated[str, StringConstraints(strip_whitespace=True, min_length=4, max_length=400)]
    prior_id: str | None = None


class IssueResolution(Contract):
    issue_id: Text
    evidence: Annotated[str, StringConstraints(strip_whitespace=True, min_length=6, max_length=400)]


class ReviewAssessment(Contract):
    dimensions: list[ReviewDimension] = Field(min_length=6, max_length=6)
    issues: list[Text]
    critical_issues: list[Text] = Field(default_factory=list)
    suggestions: list[Text]
    overall_reason: Text
    issue_grades: list[IssueGrade] | None = None
    verified_resolutions: list[IssueResolution] = Field(default_factory=list)

    @model_validator(mode="after")
    def all_dimensions(self, info: ValidationInfo) -> ReviewAssessment:
        if len({d.dimension for d in self.dimensions}) != 6:
            raise ValueError("审核维度必须完整且不可重复")
        if not set(self.critical_issues).issubset(self.issues):
            raise ValueError("严重问题必须逐字对应问题清单")
        if self.issue_grades is not None:
            numbers = [grade.issue_number for grade in self.issue_grades]
            if sorted(numbers) != list(range(1, len(self.issues) + 1)):
                raise ValueError("issue_grades 须与 issues 逐项对应，每个编号只出现一次")
            for grade in self.issue_grades:
                if (
                    self.issues[grade.issue_number - 1] in self.critical_issues
                    and grade.severity != "Critical"
                ):
                    raise ValueError("critical_issues 的等级必须为 Critical")
        known = (info.context or {}).get("prior_issue_ids")
        if self.issue_grades is None and self.issues and (info.context or {}).get("graded"):
            raise ValueError("实际审核须用 issue_grades 对每个问题分级并提供证据")
        resolved = [item.issue_id for item in self.verified_resolutions]
        if len(set(resolved)) != len(resolved):
            raise ValueError("同一问题只能提交一条核验结论")
        if known is not None and not set(resolved).issubset(known):
            raise ValueError("核验结论须引用本次提供的 prior_blockers ID")
        if known is not None and any(
            grade.prior_id and grade.prior_id not in known for grade in self.issue_grades or []
        ):
            raise ValueError("prior_id 须引用本次提供的 prior_blockers ID")
        return self


class ReviewLocation(Contract):
    issue_number: int = Field(ge=1)
    scope: Literal["local", "global"]
    shot_numbers: list[Annotated[int, Field(ge=1)]] = Field(default_factory=list)
    chapter_numbers: list[Annotated[int, Field(ge=1)]] = Field(default_factory=list)


class LongReviewAssessment(ReviewAssessment):
    issue_locations: list[ReviewLocation] = Field(default_factory=list)


class TrackedIssue(Contract):
    issue_id: Text
    kind: IssueKind
    severity: IssueSeverity
    description: Text
    evidence: str = ""
    first_revision: int = Field(ge=1)
    state: Literal["OPEN", "RESOLVED", "REGRESSED"]
    blocking: bool
    locations: list[ReviewLocation] = Field(default_factory=list)
    match_scope: list[str] = Field(default_factory=list)
    deterministic: bool = False


class ReviewResult(LongReviewAssessment):
    run_id: Text
    schema_version: Literal["1.0"] = "1.0"
    created_at: datetime = Field(default_factory=utc_now)
    attempt: int = Field(ge=1)
    script_revision: int = Field(ge=1)
    status: Literal["PASS", "REJECT"]
    rule_issues: list[str]
    evaluation_mode: Literal["mock", "real"]
    issue_changes: list[TrackedIssue] = Field(default_factory=list)
    graded: bool = False


class PlatformDraft(Contract):
    title: Text
    description: Text
    tags: list[Text] = Field(min_length=1, max_length=10)
    publishing_advice: Text
    content_format: Text


class PlatformPlan(PlatformDraft):
    platform: Platform
    generation_mode: Literal["mock", "real"]


class DistributionResult(Contract):
    run_id: Text
    schema_version: Literal["1.0"] = "1.0"
    created_at: datetime = Field(default_factory=utc_now)
    mode: Literal["plan_only"] = "plan_only"
    published: Literal[False] = False
    approval: Approval
    plans: list[PlatformPlan] = Field(min_length=1)


class HumanDecision(Contract):
    action: Literal["approve", "revise", "abort"]
    reviewer: Text
    feedback: str = ""

    @model_validator(mode="after")
    def feedback_for_revision(self) -> HumanDecision:
        if self.action == "revise" and not self.feedback:
            raise ValueError("人工要求修改时必须提供 feedback")
        return self


class HumanRecord(HumanDecision):
    created_at: datetime = Field(default_factory=utc_now)
    script_revision: int = Field(ge=1)


class RevisionTask(Contract):
    requested_by: Literal["review", "human"]
    review_attempt: int = Field(ge=1)
    base_revision: int = Field(ge=1)
    human_decision_index: int | None = Field(default=None, ge=0)
    result_revision: int | None = Field(default=None, ge=2)

    @model_validator(mode="after")
    def valid_handoff(self) -> RevisionTask:
        if (self.requested_by == "human") != (self.human_decision_index is not None):
            raise ValueError("人工改稿任务必须关联人工决策")
        if self.result_revision is not None and self.result_revision != self.base_revision + 1:
            raise ValueError("改稿后必须产生下一个连续版本")
        return self


class RejectedCandidate(Contract):
    status: Literal["NOT_APPROVED"] = "NOT_APPROVED"
    script_revision: int = Field(ge=1)
    review_attempt: int = Field(ge=1)
    unresolved_risks: list[str]


ReviewStop = Literal["review_limit", "review_stalled"]
ExecutionFailure = Literal["model", "schema", "tool", "output_truncated", "context_limit"]


class ErrorInfo(Contract):
    node: Text
    kind: ExecutionFailure | Literal["human_limit"] | ReviewStop | BudgetKind
    message: Text
    attempts: int = Field(ge=0)
    created_at: datetime = Field(default_factory=utc_now)


class IntentSearchResult(Contract):
    kind: Kind
    label: Text | None = None
    status: Literal["completed", "failed"]
    attempts: int = Field(ge=0)
    returned: int = Field(ge=0)
    error: ErrorInfo | None = None


class RankedSource(Contract):
    title: Text
    url: HttpUrl
    published_at: str | None = None
    source_type: Kind
    source_label: Text | None = None
    intent_kinds: list[str]
    score: float
    relevance: float
    freshness: float
    evidence_quality: float
    provider_score: float | None = None
    reason: Text
    selected_source_id: str | None = None

    @field_serializer("url")
    def serialize_url(self, value: HttpUrl) -> str:
        return str(value)


class SearchTrace(Contract):
    top_n: int = Field(ge=1)
    queries: list[IntentSearchResult]
    duplicates: int = Field(ge=0)
    ranking: list[RankedSource]


class TokenBudgetBlock(Contract):
    node: Text
    attempt: int = Field(ge=1)
    remaining_tokens: int = Field(ge=0)
    input_estimate: int = Field(ge=0)
    minimum_output: int = Field(ge=1)
    planned_output_limit: int | None = Field(default=None, ge=1)
    input_estimate_basis: str | None = None
    base_input_estimate: int | None = Field(default=None, ge=0)
    required_tokens: int = Field(ge=1)


class BudgetReport(Contract):
    max_tokens: int = Field(gt=0)
    max_seconds: float = Field(gt=0)
    recommended_tokens: int | None = Field(default=None, gt=0)
    recommended_seconds: float | None = Field(default=None, gt=0)
    recommendation: BudgetPlan | None = None
    max_search_calls: int = Field(gt=0)
    max_review_attempts: int = Field(gt=0)
    recommended_review_attempts: int | None = Field(default=None, gt=0)
    reported_tokens: int | None = Field(default=None, ge=0)
    unreported_calls: int = Field(ge=0)
    unreported_reserved_tokens: int = Field(default=0, ge=0)
    reserved_tokens: int | None = Field(default=None, ge=0)
    peak_reserved_tokens: int | None = Field(default=None, ge=0)
    remaining_tokens: int | None = Field(default=None, ge=0)
    termination_node: str | None = None
    token_block: TokenBudgetBlock | None = None
    search_calls: int = Field(ge=0)
    elapsed_seconds: float = Field(ge=0)
    termination: BudgetKind | None = None


ScriptApproval = Literal["APPROVED", "NOT_APPROVED", "UNREVIEWED"]
BudgetStop = Literal["token_preflight", "token_reported_over_limit", "time_exhausted"]
DeliveryStep = Literal["search_plan", "search", "topic", "script", "review", "distribution"]


class DraftDelivery(Contract):
    revision: int = Field(ge=1)
    review_status: ScriptApproval
    review_attempt: int | None = Field(default=None, ge=1)


class BudgetDelivery(Contract):
    status: Literal["INCOMPLETE"] = "INCOMPLETE"
    reason: BudgetStop | ExecutionFailure | Literal["budget_search"]
    node: Text
    completed: list[DeliveryStep]
    unfinished: list[DeliveryStep]
    target_duration_seconds: int = Field(ge=MIN_VIDEO_SECONDS)
    reported_tokens: int | None = Field(default=None, ge=0)
    remaining_tokens: int | None = Field(default=None, ge=0)
    draft: DraftDelivery | None = None
    best_candidate: RejectedCandidate | None = None
    partial_revision: int | None = Field(default=None, ge=1)
    partial_review_status: Literal["UNREVIEWED"] | None = None
    completed_chapters: list[int] = Field(default_factory=list)
    unfinished_chapters: list[int] = Field(default_factory=list)
    chapter_count_estimated: bool = False
    completed_platforms: list[Platform]
    unfinished_platforms: list[Platform]


class TraceEvent(Contract):
    node: Text
    action: Text
    attempts: int = Field(default=1, ge=0)
    detail: str = ""
    created_at: datetime = Field(default_factory=utc_now)


class PipelineState(TypedDict):
    schema_version: str
    run_id: str
    started_at: datetime
    request: ContentRequest
    search_plan: SearchPlan | None
    search_bundle: SearchBundle | None
    search_trace: SearchTrace | None
    status: Status
    topic: TopicResult | None
    script: ScriptResult | None
    scripts: list[ScriptResult]
    partial_script: PartialScript | None
    reviews: list[ReviewResult]
    review_attempts: int
    review_in_cycle: int
    review_limit: int
    review_stop_reason: ReviewStop | None
    human_revisions: int
    revision_tasks: list[RevisionTask]
    best_candidate: RejectedCandidate | None
    human_decisions: list[HumanRecord]
    approval: Approval
    distribution: DistributionResult | None
    platform_plans: Annotated[list[PlatformPlan], operator.add]
    errors: Annotated[list[ErrorInfo], operator.add]
    events: Annotated[list[TraceEvent], operator.add]
