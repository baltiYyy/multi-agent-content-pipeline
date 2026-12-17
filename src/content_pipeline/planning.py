"""Shared workload thresholds for the agents and the pre-run budget."""

OUTLINE_BATCH_CHAPTERS = 8
REVIEW_WINDOW_THRESHOLD_SECONDS = 300
REVIEW_WINDOW_SECONDS = 180
REVIEW_WINDOW_CHARACTERS = 24_000


def chapter_count(duration_seconds: int) -> int:
    return (duration_seconds + 59) // 60 if duration_seconds > 90 else 0
