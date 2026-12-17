from dataclasses import dataclass
from math import ceil
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from .planning import (
    OUTLINE_BATCH_CHAPTERS,
    REVIEW_WINDOW_SECONDS,
    REVIEW_WINDOW_THRESHOLD_SECONDS,
    chapter_count,
)
from .source_policy import SourcePolicy, default_source_policy

MIN_VIDEO_SECONDS = 15
MAX_REVIEW_ATTEMPTS = 30


class VideoDurationError(ValueError):
    """A new request exceeds the product limit."""


class LegacyRunBudgetFormula(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    minimum_tokens: int = Field(default=60_000, gt=0)
    base_tokens: int = Field(default=60_000, ge=0)
    tokens_per_video_second: int = Field(default=500, gt=0)
    minimum_seconds: int = Field(default=180, gt=0)
    base_seconds: int = Field(default=180, ge=0)
    seconds_per_video_second: int = Field(default=2, gt=0)


class StageCosts(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    fixed: int = Field(default=14_000, gt=0)
    outline_batch: int = Field(default=8_000, ge=0)
    short_script: int = Field(default=8_000, gt=0)
    segment: int = Field(default=9_000, gt=0)
    single_review: int = Field(default=14_000, gt=0)
    review_window: int = Field(default=11_000, gt=0)
    global_review: int = Field(default=8_000, ge=0)
    local_revision: int = Field(default=6_500, gt=0)
    platform: int = Field(default=2_500, ge=0)
    retry_base: int = Field(default=12_000, ge=0)
    retry_per_revision_unit: int = Field(default=4_000, ge=0)
    minimum: int = Field(default=60_000, gt=0)


def default_time_costs() -> StageCosts:
    return StageCosts(
        fixed=150,
        outline_batch=12,
        short_script=22,
        segment=18,
        single_review=25,
        review_window=22,
        global_review=18,
        local_revision=18,
        platform=9,
        retry_base=35,
        retry_per_revision_unit=12,
        minimum=180,
    )


class RunBudgetFormula(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    tokens: StageCosts = Field(default_factory=StageCosts)
    seconds: StageCosts = Field(default_factory=default_time_costs)
    planned_revision_rounds: int = Field(default=2, ge=0, le=MAX_REVIEW_ATTEMPTS - 1)
    chapters_per_revision_unit: int = Field(default=3, gt=0)

    @field_validator("seconds", mode="before")
    @classmethod
    def time_defaults(cls, values):
        if isinstance(values, dict):
            return {**default_time_costs().model_dump(), **values}
        return values


class BudgetPlan(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    method: Literal["chapter_costs", "legacy_linear"] = "chapter_costs"
    estimated_chapters: int = Field(ge=0)
    estimated_outline_batches: int = Field(ge=0)
    estimated_review_windows: int = Field(ge=0)
    platforms: int = Field(ge=1, le=3)
    extrapolated: bool
    tokens_by_stage: dict[str, int] = Field(default_factory=dict)
    seconds_by_stage: dict[str, int] = Field(default_factory=dict)

    @property
    def estimated_review_calls(self) -> int:
        return self.estimated_review_windows + 1


class ReviewBudgetFormula(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    base_attempts: int = Field(default=4, ge=1, le=MAX_REVIEW_ATTEMPTS)
    seconds_per_attempt: int = Field(default=90, gt=0)
    maximum_attempts: int = Field(default=12, ge=1, le=MAX_REVIEW_ATTEMPTS)


@dataclass(frozen=True)
class RunLimits:
    tokens: int
    seconds: float
    review_attempts: int
    plan: BudgetPlan


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore", case_sensitive=False)

    llm_mode: Literal["mock", "real"] = "mock"
    search_mode: Literal["mock", "tavily"] = "mock"
    llm_provider: Literal["openai", "deepseek"] = "openai"
    deepseek_api_key: SecretStr | None = None
    deepseek_model: str = "deepseek-flash"
    deepseek_base_url: str = "https://api.deepseek.com"
    openai_api_key: SecretStr | None = None
    openai_model: str = "gpt-4o-mini"
    openai_base_url: str | None = None
    structured_output_method: Literal["auto", "json_schema", "function_calling"] = "auto"
    tavily_api_key: SecretStr | None = None
    tavily_include_domains: list[str] = Field(default_factory=list)
    source_policy: SourcePolicy = Field(default_factory=default_source_policy)
    token_history_dir: Path = Path("runs")
    token_calibration_enabled: bool = True
    search_top_n: int = Field(default=3, ge=1, le=5)
    max_video_seconds: int = Field(default=1800, ge=MIN_VIDEO_SECONDS)
    run_budget_formula: RunBudgetFormula | LegacyRunBudgetFormula = Field(
        default_factory=RunBudgetFormula
    )
    max_run_tokens: int | None = Field(default=None, ge=1)
    max_run_seconds: float | None = Field(default=None, gt=0, allow_inf_nan=False)
    max_search_calls: int = Field(default=8, ge=1, le=50)
    max_model_attempts: int = Field(default=3, ge=1, le=5)
    max_tool_attempts: int = Field(default=2, ge=1, le=5)
    retry_delay_seconds: float = Field(default=0.25, ge=0, le=10)
    timeout_seconds: float = Field(default=45, gt=0, le=300)
    review_budget_formula: ReviewBudgetFormula = Field(default_factory=ReviewBudgetFormula)
    max_review_attempts: int | None = Field(default=None, ge=1, le=MAX_REVIEW_ATTEMPTS)
    review_min_score: int = Field(default=3, ge=1, le=5)
    on_review_limit: Literal["human", "fail"] = "human"
    max_human_revisions: int = Field(default=1, ge=0, le=3)

    def recommended_budget(self, duration_seconds: int, platform_count: int = 3) -> RunLimits:
        if not MIN_VIDEO_SECONDS <= duration_seconds <= self.max_video_seconds:
            raise VideoDurationError(
                f"目标视频时长须在 {MIN_VIDEO_SECONDS}–{self.max_video_seconds} 秒之间。"
            )
        if not 1 <= platform_count <= 3:
            raise ValueError("预算推荐需要 1–3 个目标平台。")
        review = self.review_budget_formula
        review_limit = min(
            review.maximum_attempts,
            review.base_attempts + ceil(duration_seconds / review.seconds_per_attempt),
        )
        chapters = chapter_count(duration_seconds)
        batches = ceil(chapters / OUTLINE_BATCH_CHAPTERS)
        windows = (
            ceil(duration_seconds / REVIEW_WINDOW_SECONDS)
            if duration_seconds > REVIEW_WINDOW_THRESHOLD_SECONDS
            else 0
        )
        plan = dict(
            estimated_chapters=chapters,
            estimated_outline_batches=batches,
            estimated_review_windows=windows,
            platforms=platform_count,
            extrapolated=not 60 <= duration_seconds <= 180,
        )
        formula = self.run_budget_formula
        if isinstance(formula, LegacyRunBudgetFormula):
            return RunLimits(
                max(
                    formula.minimum_tokens,
                    formula.base_tokens + duration_seconds * formula.tokens_per_video_second,
                ),
                max(
                    formula.minimum_seconds,
                    formula.base_seconds + duration_seconds * formula.seconds_per_video_second,
                ),
                review_limit,
                BudgetPlan(method="legacy_linear", **plan),
            )
        revision_units = ceil(chapters / formula.chapters_per_revision_unit)
        rounds = formula.planned_revision_rounds

        def stages(cost: StageCosts) -> dict[str, int]:
            review_cost = (
                windows * cost.review_window + cost.global_review
                if windows
                else (cost.single_review)
            )
            parts = {
                "fixed": cost.fixed,
                "outline": batches * cost.outline_batch,
                "script": chapters * cost.segment if chapters else cost.short_script,
                "review": review_cost,
                "revision_and_review": rounds
                * (
                    review_cost
                    + (revision_units * cost.local_revision if chapters else cost.short_script)
                ),
                "distribution": platform_count * cost.platform,
                "retry": cost.retry_base + revision_units * cost.retry_per_revision_unit,
            }
            parts["minimum_adjustment"] = max(0, cost.minimum - sum(parts.values()))
            return parts

        tokens, seconds = stages(formula.tokens), stages(formula.seconds)
        return RunLimits(
            sum(tokens.values()),
            sum(seconds.values()),
            review_limit,
            BudgetPlan(**plan, tokens_by_stage=tokens, seconds_by_stage=seconds),
        )

    def effective_budget(
        self,
        recommended: RunLimits,
        *,
        tokens: int | None = None,
        seconds: float | None = None,
        review_attempts: int | None = None,
    ) -> RunLimits:
        return RunLimits(
            tokens or self.max_run_tokens or recommended.tokens,
            seconds or self.max_run_seconds or recommended.seconds,
            review_attempts or self.max_review_attempts or recommended.review_attempts,
            recommended.plan,
        )
