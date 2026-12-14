from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

from .source_policy import SourcePolicy, default_source_policy

MIN_VIDEO_SECONDS = 15
MAX_REVIEW_ATTEMPTS = 30


class VideoDurationError(ValueError):
    """A new request exceeds the product limit."""


class RunBudgetFormula(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    minimum_tokens: int = Field(default=60_000, gt=0)
    base_tokens: int = Field(default=60_000, ge=0)
    tokens_per_video_second: int = Field(default=500, gt=0)
    minimum_seconds: int = Field(default=180, gt=0)
    base_seconds: int = Field(default=180, ge=0)
    seconds_per_video_second: int = Field(default=2, gt=0)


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
    run_budget_formula: RunBudgetFormula = Field(default_factory=RunBudgetFormula)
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

    def recommended_budget(self, duration_seconds: int) -> RunLimits:
        if not MIN_VIDEO_SECONDS <= duration_seconds <= self.max_video_seconds:
            raise VideoDurationError(
                f"目标视频时长须在 {MIN_VIDEO_SECONDS}–{self.max_video_seconds} 秒之间。"
            )
        formula = self.run_budget_formula
        review = self.review_budget_formula
        return RunLimits(
            max(
                formula.minimum_tokens,
                formula.base_tokens + duration_seconds * formula.tokens_per_video_second,
            ),
            max(
                formula.minimum_seconds,
                formula.base_seconds + duration_seconds * formula.seconds_per_video_second,
            ),
            min(
                review.maximum_attempts,
                review.base_attempts
                + (duration_seconds + review.seconds_per_attempt - 1) // review.seconds_per_attempt,
            ),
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
        )
