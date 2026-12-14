"""Audit archived provider usage and replay recorded reservations without API calls."""

import argparse
import asyncio
import json
from pathlib import Path

from content_pipeline.budget import BudgetExceeded, RunBudget
from content_pipeline.config import Settings, VideoDurationError
from content_pipeline.run_data import elapsed_seconds, execution_calls, usage_totals

AGENTS = ("topic", "script", "review", "distribution", "unattributed")


def real_runs(directories):
    records = {}
    for directory in directories:
        for path in sorted(directory.rglob("*.json")):
            try:
                record = json.loads(path.read_bytes())
            except (OSError, ValueError, RecursionError):
                continue
            if not isinstance(record, dict):
                continue
            execution = record.get("execution")
            if (
                not isinstance(execution, dict)
                or execution.get("llm_mode") != "real"
                or not isinstance(record.get("run_id"), str)
                or not isinstance(record.get("request"), dict)
            ):
                continue
            calls = execution_calls(record)
            score = (
                usage_totals(calls)["calls_with_usage"],
                len(calls),
                -len(path.parts),
            )
            previous = records.get(record["run_id"])
            if previous is None or score > previous[0]:
                records[record["run_id"]] = (score, path, record)
    return [(path, record) for _, path, record in records.values()]


async def replay(settings, duration, calls, *, block=None, historical=None):
    if not calls:
        return {"result": "no_calls"}
    needed = ("input_token_estimate", "output_token_limit")
    if any(not all(type(call.get(key)) is int for key in needed) for call in calls):
        return {"result": "no_reservations"}
    budget = RunBudget(settings, duration_seconds=duration)
    if historical:
        budget.max_tokens = historical["max_tokens"]
        budget.max_seconds = historical["max_seconds"]
    try:
        for call in calls:
            reservation = await budget.reserve_model(
                call["task"],
                call.get("attempt", 1),
                call["input_token_estimate"],
                call["output_token_limit"],
            )
            await budget.settle_model(
                reservation, call.get("total_tokens"), node=call["task"], dispatched=True
            )
        reported = budget.report()
        result = {
            "result": "actual_over_limit" if reported.termination else "recorded_calls_fit",
            "reported_tokens": reported.reported_tokens,
            "remaining_tokens": reported.remaining_tokens,
            "unreported_reserved_tokens": reported.unreported_reserved_tokens,
        }
        if block and not reported.termination:
            reservation = await budget.reserve_model(
                block["node"],
                block["attempt"],
                block["input_estimate"],
                block.get("planned_output_limit") or block["minimum_output"],
            )
            result["next_request_reserved"] = reservation.tokens
        return result
    except BudgetExceeded:
        report = budget.report()
        return {
            "result": "blocked",
            "reported_tokens": report.reported_tokens,
            "remaining_tokens": report.remaining_tokens,
            "token_block": report.token_block.model_dump() if report.token_block else None,
        }


async def audit(directories, settings):
    metrics = []
    for path, record in real_runs(directories):
        execution = record["execution"]
        budget = execution.get("budget") or {}
        calls = execution_calls(record)
        actual = usage_totals(calls)
        duration = record["request"].get("duration_seconds")
        row = {
            "record": str(path),
            "model": execution.get("requested_model"),
            "duration_seconds": duration,
            "status": record.get("status"),
            "review_attempts": record.get("review_attempts"),
            "elapsed_seconds": elapsed_seconds(record),
            "actual": actual,
            "by_agent": {
                agent: usage_totals(
                    [call for call in calls if (call.get("agent") or "unattributed") == agent]
                )
                for agent in AGENTS
            },
            "schema_retry_tokens": usage_totals(
                [call for call in calls if call.get("outcome") == "schema_error"]
            )["total_tokens"],
            "ledger_matches_provider": (
                budget["reported_tokens"] == actual["total_tokens"]
                if budget.get("reported_tokens") is not None
                else None
            ),
        }
        try:
            limits = settings.recommended_budget(duration)
        except (TypeError, VideoDurationError):
            metrics.append(row)
            continue
        row.update(
            recommended_tokens=limits.tokens,
            recommended_seconds=limits.seconds,
            actual_within_recommendation=(
                None if actual["total_tokens"] is None else actual["total_tokens"] <= limits.tokens
            ),
            block=budget.get("token_block"),
            replay=await replay(settings, duration, calls, block=budget.get("token_block")),
        )
        if budget.get("token_block") and budget.get("max_tokens") and budget.get("max_seconds"):
            row["original_replay"] = await replay(
                settings, duration, calls, block=budget["token_block"], historical=budget
            )
        metrics.append(row)
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "directories", nargs="*", type=Path, default=[Path("runs"), Path("reports")]
    )
    parser.add_argument("--output", type=Path, help="保存不含正文或凭据的统计 JSON")
    args = parser.parse_args()
    settings = Settings(_env_file=None, max_run_tokens=None, max_run_seconds=None)
    summary = json.dumps(
        asyncio.run(audit(args.directories, settings)), ensure_ascii=False, indent=2
    )
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(summary + "\n", encoding="utf-8")
    else:
        print(summary)


if __name__ == "__main__":
    main()
