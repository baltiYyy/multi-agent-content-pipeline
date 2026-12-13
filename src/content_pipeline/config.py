from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

from .source_policy import SourcePolicy, default_source_policy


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
    max_run_tokens: int = Field(default=45_000, ge=1)
    max_run_seconds: float = Field(default=180, gt=0, le=3600)
    max_search_calls: int = Field(default=8, ge=1, le=50)
    max_model_attempts: int = Field(default=3, ge=1, le=5)
    max_tool_attempts: int = Field(default=2, ge=1, le=5)
    retry_delay_seconds: float = Field(default=0.25, ge=0, le=10)
    timeout_seconds: float = Field(default=45, gt=0, le=300)
    max_review_attempts: int = Field(default=3, ge=1, le=10)
    review_min_score: int = Field(default=3, ge=1, le=5)
    on_review_limit: Literal["human", "fail"] = "human"
    max_human_revisions: int = Field(default=1, ge=0, le=3)
