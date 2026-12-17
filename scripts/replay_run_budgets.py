"""Audit archived provider usage and replay recorded reservations without API calls."""

import argparse
import asyncio
import json
from pathlib import Path

from content_pipeline.budget import BudgetExceeded, RunBudget
from content_pipeline.config import LegacyRunBudgetFormula, Settings, VideoDurationError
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


async def replay(settings, duration, calls, *, platform_count=3, block=None, historical=None):
    if not calls:
        return {"result": "no_calls"}
    needed = ("input_token_estimate", "output_token_limit")
    if any(not all(type(call.get(key)) is int for key in needed) for call in calls):
        return {"result": "no_reservations"}
    budget = RunBudget(settings, duration_seconds=duration, platform_count=platform_count)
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


def stage_usage(calls):
    groups = {}
    reviewed = False
    for call in calls:
        task = call.get("task") or "unattributed"
        outcome = call.get("outcome")
        if outcome == "schema_error":
            task = "schema_failed_call"
        elif task in {"script", "script_outline", "script_segment"}:
            task += ".revision" if reviewed else ".initial"
        elif task in {"review", "review_long"} and outcome == "ok":
            reviewed = True
            task = call.get("review_scope") or task
        groups.setdefault(task, []).append(call)
    return {
        stage: {
            **usage_totals(rows),
            # Call durations are accumulated work, not the concurrent run's wall time.
            "model_seconds": round(sum(times), 3)
            if (
                times := [
                    call["elapsed_seconds"]
                    for call in rows
                    if isinstance(call.get("elapsed_seconds"), (int, float))
                ]
            )
            else None,
        }
        for stage, rows in groups.items()
    }


def schema_retry_usage(calls):
    """Attribute dispatched follow-up calls, including successful repairs."""
    previous = {}
    retries = []
    for call in calls:
        key = (call.get("task"), call.get("chapter_index"), call.get("platform"))
        prior = previous.get(key) or {}
        attempt = call.get("attempt") or 1
        is_retry = (
            call["retry_kind"] == "schema"
            if "retry_kind" in call
            else (
                attempt > 1
                and prior.get("attempt") == attempt - 1
                and prior.get("outcome") == "schema_error"
            )
        )
        if is_retry:
            retries.append(call)
        previous[key] = call
    return usage_totals(retries)


async def audit(directories, settings):
    metrics = []
    legacy = settings.model_copy(update={"run_budget_formula": LegacyRunBudgetFormula()})
    for path, record in real_runs(directories):
        execution = record["execution"]
        budget = execution.get("budget") or {}
        calls = execution_calls(record)
        actual = usage_totals(calls)
        duration = record["request"].get("duration_seconds")
        platform_count = len(record["request"].get("platforms") or ["抖音", "小红书", "Bilibili"])
        script = record.get("script") or record.get("partial_script") or {}
        row = {
            "record": str(path),
            "model": execution.get("requested_model"),
            "duration_seconds": duration,
            "recorded_chapters": len(script["chapters"]) if "chapters" in script else None,
            "chapter_output_complete": bool(record.get("script")),
            "platform_count": platform_count,
            "status": record.get("status"),
            "review_attempts": record.get("review_attempts"),
            "elapsed_seconds": elapsed_seconds(record),
            "actual": actual,
            "by_stage": stage_usage(calls),
            "historical_token_limit": budget.get("max_tokens"),
            "historical_time_limit": budget.get("max_seconds"),
            "by_agent": {
                agent: usage_totals(
                    [call for call in calls if (call.get("agent") or "unattributed") == agent]
                )
                for agent in AGENTS
            },
            "schema_failure_tokens": usage_totals(
                [call for call in calls if call.get("outcome") == "schema_error"]
            )["total_tokens"],
            "schema_retries": schema_retry_usage(calls),
            "ledger_matches_provider": (
                budget["reported_tokens"] == actual["total_tokens"]
                if budget.get("reported_tokens") is not None
                else None
            ),
        }
        try:
            limits = settings.recommended_budget(duration, platform_count)
            older = legacy.recommended_budget(duration, platform_count)
        except (TypeError, VideoDurationError):
            metrics.append(row)
            continue
        row.update(
            recommended_tokens=limits.tokens,
            recommended_seconds=limits.seconds,
            recommendation=limits.plan.model_dump(),
            legacy_recommended_tokens=older.tokens,
            legacy_recommended_seconds=older.seconds,
            actual_within_recommendation=(
                None if actual["total_tokens"] is None else actual["total_tokens"] <= limits.tokens
            ),
            block=budget.get("token_block"),
            replay=await replay(
                settings,
                duration,
                calls,
                platform_count=platform_count,
                block=budget.get("token_block"),
            ),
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
