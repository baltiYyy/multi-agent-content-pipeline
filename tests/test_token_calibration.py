import asyncio
import json
from pathlib import Path

import pytest
from langchain_core.messages import AIMessage

from content_pipeline.calibration import ESTIMATOR, TokenCalibration
from content_pipeline.mock import MockModel
from content_pipeline.models import ContentRequest
from content_pipeline.runtime import ModelReply
from content_pipeline.workflow import ContentPipeline


def history(
    directory: Path,
    run_id: str,
    ratios: list[float],
    *,
    model="test-model",
    role="review",
    baseline=4000,
    legacy=False,
):
    calls = [
        {
            "call": index,
            "task": role,
            "model": model,
            "mode": "real",
            **(
                {}
                if legacy
                else {
                    "estimator_version": ESTIMATOR,
                    "base_input_token_estimate": baseline,
                }
            ),
            "input_token_estimate": baseline if legacy else baseline // 2,
            "input_tokens": round(baseline * ratio),
        }
        for index, ratio in enumerate(ratios, 1)
    ]
    snapshot = {
        "run_id": run_id,
        "execution": {"llm_mode": "real", "requested_model": model, "calls": calls},
    }
    path = directory / f"{run_id}.json"
    path.write_text(json.dumps(snapshot), encoding="utf-8")
    return path


@pytest.mark.parametrize(
    "ratios,factor",
    [([0.43, 0.47, 0.45, 1.95], 0.552), ([1.2, 1.1, 1.15, 0.31], 1.35)],
)
def test_over_and_underestimation_are_bounded_by_robust_history(tmp_path, ratios, factor):
    for index, ratio in enumerate(ratios):
        history(tmp_path, str(index), [ratio])
    history(tmp_path, "impossible", [20])
    calibration = TokenCalibration(tmp_path)
    estimate = calibration.estimate("test-model", "review", 4000)
    assert estimate.basis == "history" and estimate.samples == 4
    assert estimate.factor == pytest.approx(factor)
    assert estimate.tokens == pytest.approx(int(factor * 4000), abs=1)
    assert calibration.estimate("other-model", "review", 4000).tokens == 4000
    assert calibration.estimate("test-model", "script", 4000).tokens == 4000
    assert calibration.estimate("test-model", "review", 15000).tokens == 15000


def test_sparse_duplicates_and_old_byte_estimator_use_default(tmp_path):
    recent = history(tmp_path, "one-run", [0.45, 0.45, 0.45, 0.45])
    (tmp_path / "duplicate.json").write_bytes(recent.read_bytes())
    history(tmp_path, "byte", [0.24, 0.26, 0.25, 0.41], legacy=True)
    (tmp_path / "corrupt.json").write_bytes(b"{")
    estimate = TokenCalibration(tmp_path).estimate("test-model", "review", 4000)
    assert (estimate.basis, estimate.tokens, estimate.samples) == ("conservative_default", 4000, 0)
    history(tmp_path, "char", [0.44, 0.45, 0.46], legacy=True)
    estimate = TokenCalibration(tmp_path).estimate("test-model", "review", 4000)
    assert estimate.basis == "history" and estimate.samples == 7


def test_two_disagreeing_runs_keep_conservative_fallback(tmp_path):
    history(tmp_path, "one", [0.44, 0.45, 0.46])
    history(tmp_path, "two", [1.6, 1.7, 1.8])
    estimate = TokenCalibration(tmp_path).estimate("test-model", "review", 4000)
    assert (estimate.basis, estimate.tokens) == ("conservative_default", 4000)


async def test_gateway_calibrated_parallel_admission_preserves_exact_usage(tmp_path, settings):
    for index in range(3):
        history(tmp_path, str(index), [0.45], role="distribution", baseline=2500)

    class MeteredParallel(MockModel):
        mode = "real"
        name = "test-model"

        def __init__(self):
            super().__init__()
            self.started = 0
            self.overlapping = asyncio.Event()

        async def ainvoke(self, role, schema, payload):
            if role == "distribution":
                self.started += 1
                if self.started >= 2:
                    self.overlapping.set()
                await asyncio.wait_for(self.overlapping.wait(), timeout=2)
            message = AIMessage(
                content="",
                response_metadata={"model_name": self.name},
                usage_metadata={"input_tokens": 400, "output_tokens": 100, "total_tokens": 500},
            )
            return ModelReply(self.output(role, payload), message, None)

    state = await ContentPipeline(
        settings.model_copy(update={"token_history_dir": tmp_path, "max_run_tokens": 12_000}),
        backend=MeteredParallel(),
    ).run(ContentRequest(category="科技"))
    assert state["status"] == "succeeded"
    calls = state["execution"]["calls"]
    rows = [call for call in calls if call["task"] == "distribution"]
    assert len(rows) == 3
    assert {row["input_estimate_basis"] for row in rows} == {"history"}
    assert all(row["input_token_estimate"] < row["base_input_token_estimate"] for row in rows)
    assert all(row["input_tokens"] == 400 and row["total_tokens"] == 500 for row in calls)
    budget = state["execution"]["budget"]
    assert budget["reported_tokens"] == 3500
    assert budget["reserved_tokens"] == 0
    assert budget["peak_reserved_tokens"] <= 12000
    assert budget["remaining_tokens"] == 8500


async def test_underprediction_stops_subsequent_requests_after_actual_settlement(
    tmp_path, settings
):
    for index in range(3):
        history(tmp_path, str(index), [0.45], role="search_plan", baseline=2000)

    class UnexpectedUsage(MockModel):
        mode = "real"
        name = "test-model"

        async def ainvoke(self, role, schema, payload):
            assert role == "search_plan"
            message = AIMessage(
                content="",
                response_metadata={"model_name": self.name},
                usage_metadata={
                    "input_tokens": 5000,
                    "output_tokens": 100,
                    "total_tokens": 5100,
                },
            )
            return ModelReply(self.output(role, payload), message, None)

    state = await ContentPipeline(
        settings.model_copy(update={"token_history_dir": tmp_path, "max_run_tokens": 4000}),
        backend=UnexpectedUsage(),
    ).run(ContentRequest(category="科技"))
    assert state["status"] == "failed"
    budget = state["execution"]["budget"]
    assert budget["termination"] == "budget_tokens"
    assert budget["termination_node"] == "search_plan"
    assert budget["reported_tokens"] == 5100 and budget["remaining_tokens"] == 0
    assert budget["search_calls"] == 0
    assert len(state["execution"]["calls"]) == 1
