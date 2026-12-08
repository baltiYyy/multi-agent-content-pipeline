"""Validated business contracts. Models never supply workflow IDs or source metadata."""

from __future__ import annotations

import operator
from datetime import UTC, datetime
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, HttpUrl, field_serializer, model_validator
from typing_extensions import TypedDict

Platform = Literal["抖音", "小红书", "Bilibili"]
Status = Literal["running", "awaiting_human", "succeeded", "failed", "cancelled"]
Text = Annotated[str, Field(min_length=1)]


def utc_now() -> datetime:
    return datetime.now(UTC)


class Contract(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


class ContentRequest(Contract):
    category: Text
    brief: Text = "制作面向普通观众的实用短视频，区分事实与观点。"
    audience: Text = "对该品类感兴趣的普通观众"
    duration_seconds: int = Field(default=60, ge=15, le=300)
    platforms: list[Platform] = Field(default_factory=lambda: ["抖音", "小红书", "Bilibili"])

    @model_validator(mode="after")
    def unique_platforms(self) -> ContentRequest:
        if not self.platforms or len(set(self.platforms)) != len(self.platforms):
            raise ValueError("platforms 必须非空且不可重复")
        return self


class SearchInput(Contract):
    category: Text
    query: Text


class Source(Contract):
    source_id: Text
    title: Text
    url: HttpUrl
    snippet: Text
    published_at: str | None = None
    retrieved_at: datetime = Field(default_factory=utc_now)
    is_mock: bool
    raw_characters: int | None = Field(default=None, ge=0)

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

    @model_validator(mode="after")
    def provenance(self) -> SearchBundle:
        ids = [item.source_id for item in self.sources]
        if len(ids) != len(set(ids)):
            raise ValueError("重复 source_id")
        if any(item.is_mock != (self.mode == "mock") for item in self.sources):
            raise ValueError("来源的模拟标记与搜索模式不一致")
        return self


class TopicDraft(Contract):
    title: Text
    target_audience: Text
    expected_heat: Literal["low", "medium", "high"]
    heat_basis: Text = Field(description="模型传播潜力估计依据，不是平台实测热度")
    recommendation_reason: Text
    core_idea: Text
    source_ids: list[Text] = Field(min_length=1)


class TopicResult(TopicDraft):
    run_id: Text
    schema_version: Literal["1.0"] = "1.0"
    created_at: datetime = Field(default_factory=utc_now)
    category: Text
    recommended_duration_seconds: int = Field(ge=15, le=300)
    heat_is_estimate: Literal[True] = True
    search: SearchBundle
    generation_mode: Literal["mock", "real"]

    @model_validator(mode="after")
    def cited_sources_exist(self) -> TopicResult:
        if not set(self.source_ids).issubset({s.source_id for s in self.search.sources}):
            raise ValueError("选题引用了搜索结果以外的 source_id")
        return self


class Shot(Contract):
    shot_number: int = Field(ge=1)
    visual: Text
    dialogue: Text
    duration_seconds: int = Field(ge=1, le=60)
    bgm: Text
    transition: Text
    purpose: Text


class ScriptDraft(Contract):
    title: Text
    target_audience: Text
    total_duration_seconds: int = Field(ge=15, le=300)
    hook: Text
    ending: Text
    shots: list[Shot] = Field(min_length=3, max_length=30)
    factual_source_ids: list[Text]

    @model_validator(mode="after")
    def timing_and_sequence(self) -> ScriptDraft:
        if sum(s.duration_seconds for s in self.shots) != self.total_duration_seconds:
            raise ValueError("镜头时长之和必须等于总时长")
        if [s.shot_number for s in self.shots] != list(range(1, len(self.shots) + 1)):
            raise ValueError("镜头号必须从 1 开始连续递增")
        return self


class ScriptResult(ScriptDraft):
    run_id: Text
    schema_version: Literal["1.0"] = "1.0"
    created_at: datetime = Field(default_factory=utc_now)
    revision: int = Field(ge=1)
    generation_mode: Literal["mock", "real"]


class ReviewDimension(Contract):
    dimension: Literal["relevance", "structure", "logic", "pacing", "audience", "facts_safety"]
    score: int = Field(ge=0, le=5)
    reason: Text


class ReviewAssessment(Contract):
    dimensions: list[ReviewDimension] = Field(min_length=6, max_length=6)
    issues: list[Text]
    suggestions: list[Text]
    overall_reason: Text

    @model_validator(mode="after")
    def all_dimensions(self) -> ReviewAssessment:
        if len({d.dimension for d in self.dimensions}) != 6:
            raise ValueError("审核维度必须完整且不可重复")
        return self


class ReviewResult(ReviewAssessment):
    run_id: Text
    schema_version: Literal["1.0"] = "1.0"
    created_at: datetime = Field(default_factory=utc_now)
    attempt: int = Field(ge=1)
    script_revision: int = Field(ge=1)
    status: Literal["PASS", "REJECT"]
    rule_issues: list[str]
    evaluation_mode: Literal["mock", "real"]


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
    approval: Literal["automated", "human_override"]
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


class ErrorInfo(Contract):
    node: Text
    kind: Literal["model", "schema", "tool", "review_limit", "human_limit"]
    message: Text
    attempts: int = Field(ge=1)
    created_at: datetime = Field(default_factory=utc_now)


class TraceEvent(Contract):
    node: Text
    action: Text
    attempts: int = Field(default=1, ge=1)
    detail: str = ""
    created_at: datetime = Field(default_factory=utc_now)


class PipelineState(TypedDict):
    schema_version: str
    run_id: str
    started_at: datetime
    request: ContentRequest
    status: Status
    topic: TopicResult | None
    script: ScriptResult | None
    scripts: list[ScriptResult]
    reviews: list[ReviewResult]
    review_attempts: int
    review_in_cycle: int
    human_revisions: int
    human_feedback: str
    human_decisions: list[HumanRecord]
    approval: Literal["automated", "human_override"]
    distribution: DistributionResult | None
    platform_plans: Annotated[list[PlatformPlan], operator.add]
    errors: Annotated[list[ErrorInfo], operator.add]
    events: Annotated[list[TraceEvent], operator.add]
