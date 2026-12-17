"""Portable run records shared by CLI, dashboard and verification."""

import json
from collections.abc import Mapping
from datetime import datetime
from pathlib import Path
from uuid import uuid4

from pydantic import NonNegativeInt, TypeAdapter

from .budget_delivery import budget_delivery
from .models import (
    BudgetDelivery,
    BudgetReport,
    ContentRequest,
    DistributionResult,
    ErrorInfo,
    HumanRecord,
    PartialScript,
    PlatformPlan,
    RejectedCandidate,
    ReviewResult,
    ReviewStop,
    RevisionTask,
    ScriptResult,
    SearchBundle,
    SearchPlan,
    SearchTrace,
    Status,
    TopicResult,
    TraceEvent,
)
from .runtime import json_data

AGENT_NAMES = {
    "topic": "Topic Agent",
    "script": "Script Agent",
    "review": "Review Agent",
    "distribution": "Distribution Agent",
}


def public_state(state: Mapping) -> dict:
    record = {key: value for key, value in state.items() if key != "__interrupt__"}
    # Successful exports hold the platform plans in distribution. Partial plans
    # still matter when a platform fails and there is no final DistributionResult.
    if record.get("distribution") is not None:
        record.pop("platform_plans", None)
    if record.get("topic") is not None:
        record.pop("search_bundle", None)
    record["interrupts"] = [item.value for item in state.get("__interrupt__", ())]
    return record


def save_run(path: Path, record: dict, *, replace: bool = True) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not replace:
        with path.open("x", encoding="utf-8") as file:
            file.write(json_data(record))
        return
    scratch = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    try:
        scratch.write_text(json_data(record), encoding="utf-8")
        scratch.replace(path)
    finally:
        scratch.unlink(missing_ok=True)


def usage_totals(calls: list[dict]) -> dict:
    """Sum only reported readings. Absent usage is unknown, never a zero-token charge."""
    summary = {"calls": len(calls)}
    for metric in ("input_tokens", "output_tokens", "total_tokens"):
        readings = [entry.get(metric) for entry in calls]
        known = [count for count in readings if type(count) is int and count >= 0]
        summary[metric] = sum(known) if known else None
        if metric == "total_tokens":
            summary["calls_with_usage"] = len(known)
    return summary


def execution_calls(record: Mapping) -> list[dict]:
    execution = record.get("execution") or {}
    if "calls" in execution:
        return [call for call in execution["calls"] if isinstance(call, dict)]
    # Older audit records contain no agent or platform tag. Keep the aggregate exact.
    calls = []
    for index, completion in enumerate(execution.get("model_completions", []), 1):
        usage = completion.get("token_usage") or {}
        calls.append(
            {
                "call": index,
                "agent": None,
                "model": completion.get("model"),
                "input_tokens": usage.get("prompt_tokens", usage.get("input_tokens")),
                "output_tokens": usage.get("completion_tokens", usage.get("output_tokens")),
                "total_tokens": usage.get("total_tokens"),
            }
        )
    return calls


def elapsed_seconds(record: Mapping) -> float | None:
    execution = record.get("execution") or {}
    if isinstance(elapsed := execution.get("elapsed_seconds"), (int, float)):
        return elapsed
    try:
        start = datetime.fromisoformat(execution["started_at"])
        end = datetime.fromisoformat(execution["finished_at"])
    except (KeyError, ValueError, TypeError):
        return None
    try:
        return (end - start).total_seconds()
    except TypeError:
        return None


def load_run(data: bytes) -> dict:
    """Validate the rendered parts of both historical and current run files."""
    record = json.loads(data)
    if not isinstance(record, dict) or not isinstance(record.get("run_id"), str):
        raise ValueError("请选择单次工作流的 JSON 结果。")
    TypeAdapter(Status).validate_python(record.get("status"))
    TypeAdapter(ReviewStop | None).validate_python(record.get("review_stop_reason"))
    for key in ("review_attempts", "review_in_cycle", "human_revisions"):
        if record.get(key) is not None:
            TypeAdapter(NonNegativeInt).validate_python(record[key], strict=True)
    record["request"] = ContentRequest.model_validate(record.get("request")).model_dump()
    for key, contract in (
        ("topic", TopicResult),
        ("script", ScriptResult),
        ("partial_script", PartialScript),
        ("distribution", DistributionResult),
        ("search_plan", SearchPlan),
        ("search_bundle", SearchBundle),
        ("search_trace", SearchTrace),
        ("best_candidate", RejectedCandidate),
    ):
        if record.get(key) is not None:
            value = contract.model_validate(record[key])
            if key == "script":
                record[key] = value.model_dump(mode="json")
    for key, item in (
        ("reviews", ReviewResult),
        ("scripts", ScriptResult),
        ("events", TraceEvent),
        ("errors", ErrorInfo),
        ("platform_plans", PlatformPlan),
        ("human_decisions", HumanRecord),
        ("revision_tasks", RevisionTask),
    ):
        if key in record:
            adapter = TypeAdapter(list[item])
            record[key] = adapter.dump_python(adapter.validate_python(record[key]), mode="json")
    if candidate := record.get("best_candidate"):
        if not any(
            s["revision"] == candidate["script_revision"] for s in record.get("scripts", [])
        ):
            raise ValueError("候选稿缺少对应脚本版本")
        if not any(
            r["attempt"] == candidate["review_attempt"]
            and r["script_revision"] == candidate["script_revision"]
            and r["status"] == "REJECT"
            for r in record.get("reviews", [])
        ):
            raise ValueError("候选稿缺少对应拒绝记录")
    if not isinstance(record.get("execution", {}), dict):
        raise ValueError("执行指标格式无效。")
    execution = record.get("execution", {})
    if "budget" in execution:
        budget = BudgetReport.model_validate(execution["budget"])
        delivery = budget_delivery(record, budget)
        if record.get("delivery") is not None:
            if BudgetDelivery.model_validate(record["delivery"]) != delivery:
                raise ValueError("降级交付清单与运行记录不一致")
        if delivery:
            record["delivery"] = delivery.model_dump(mode="json")
    for key in ("calls", "model_completions"):
        if key in execution:
            TypeAdapter(list[dict]).validate_python(execution[key])
    return record
