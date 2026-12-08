import pytest

from content_pipeline.config import Settings


@pytest.fixture
def settings():
    return Settings(
        _env_file=None,
        llm_mode="mock",
        search_mode="mock",
        retry_delay_seconds=0,
        max_model_attempts=3,
        max_tool_attempts=2,
        max_review_attempts=3,
        on_review_limit="human",
        max_human_revisions=1,
    )
