"""Summarize durable outputs from an interrupted run without any external request."""

from typing import get_args

from .models import (
    BudgetDelivery,
    BudgetReport,
    ContentRequest,
    DraftDelivery,
    ErrorInfo,
    ExecutionFailure,
    PartialScript,
    PlatformPlan,
    RejectedCandidate,
    ReviewResult,
    RevisionTask,
    ScriptResult,
    SearchTrace,
)
from .planning import chapter_count

STAGE_LABELS = {
    "search_plan": "检索意图",
    "search": "来源检索",
    "topic": "选题",
    "script": "脚本",
    "review": "审核",
    "distribution": "平台适配",
}
STOP_LABELS = {
    "token_preflight": "Token 预检未通过，请求未发送",
    "token_reported_over_limit": "已发送请求结算后，累计报告 Token 超过上限",
    "time_exhausted": "Run 执行时长耗尽",
    "budget_search": "Run 检索次数耗尽",
    "output_truncated": "单次模型输出达到长度限制",
    "context_limit": "模型输入与预留输出超出上下文限制",
    "model": "模型 API 调用失败",
    "schema": "模型输出未通过结构化或业务校验",
    "tool": "检索工具调用失败",
}
APPROVAL_LABELS = {"APPROVED": "已批准", "NOT_APPROVED": "未通过", "UNREVIEWED": "未完成审核"}


def draft_delivery(record, revision: int) -> DraftDelivery:
    reviews = [ReviewResult.model_validate(row) for row in record.get("reviews", [])]
    latest = next(
        (review for review in reversed(reviews) if review.script_revision == revision), None
    )
    current = record.get("script")
    manual = (
        record.get("approval") == "human_override"
        and current is not None
        and ScriptResult.model_validate(current).revision == revision
    )
    return DraftDelivery(
        revision=revision,
        review_status=(
            "APPROVED"
            if manual or (latest and latest.status == "PASS")
            else "NOT_APPROVED"
            if latest
            else "UNREVIEWED"
        ),
        review_attempt=latest.attempt if latest else None,
    )


def budget_delivery(record, budget: BudgetReport) -> BudgetDelivery | None:
    if record.get("status") != "failed":
        return None
    error = next(
        (
            error
            for error in map(ErrorInfo.model_validate, record.get("errors", []))
            if error.kind in get_args(ExecutionFailure)
        ),
        None,
    )
    if budget.termination == "budget_time":
        reason = "time_exhausted"
    elif budget.token_block is not None:
        reason = "token_preflight"
    elif (
        budget.termination == "budget_tokens" and (budget.reported_tokens or 0) > budget.max_tokens
    ):
        reason = "token_reported_over_limit"
    elif budget.termination == "budget_search":
        reason = "budget_search"
    elif budget.termination is None and error:
        reason = error.kind
    else:
        # Older records may lack the evidence required to classify a stop safely.
        return None

    request = ContentRequest.model_validate(record["request"])
    topic = record.get("topic")
    trace = record.get("search_trace")
    partial = record.get("partial_script")
    script = record.get("script")
    draft = draft_delivery(record, ScriptResult.model_validate(script).revision) if script else None
    best = record.get("best_candidate")
    planned_platforms = {
        PlatformPlan.model_validate(item).platform for item in record.get("platform_plans", [])
    }
    task = (record.get("revision_tasks") or [None])[-1]
    pending_revision = (
        task is not None and RevisionTask.model_validate(task).result_revision is None
    )
    # A rejected revision is complete as a script. Only an outstanding edit makes it incomplete.
    script_complete = script is not None and partial is None and not pending_revision
    review_complete = script_complete and draft is not None and draft.review_status != "UNREVIEWED"
    searches_finished = topic is not None or (
        record.get("search_bundle") is not None
        and trace is not None
        and (error is None or error.node != "topic.search")
        and not any(
            query.error is not None and query.error.kind in {"budget_time", "budget_tokens"}
            for query in SearchTrace.model_validate(trace).queries
        )
    )
    steps = {
        "search_plan": record.get("search_plan") is not None
        or trace is not None
        or topic is not None,
        "search": searches_finished,
        "topic": topic is not None,
        "script": script_complete,
        "review": review_complete,
        "distribution": all(platform in planned_platforms for platform in request.platforms),
    }
    completed_count = 0
    planned_count = 0
    partial_revision = None
    estimated = False
    if partial is not None:
        prefix = PartialScript.model_validate(partial)
        completed_count = len(prefix.chapters)
        planned_count = prefix.planned_chapter_count or chapter_count(request.duration_seconds)
        partial_revision, estimated = prefix.revision, prefix.planned_chapter_count is None
    elif not script_complete and topic and chapter_count(request.duration_seconds):
        planned_count = chapter_count(request.duration_seconds)
        estimated = True
    return BudgetDelivery(
        reason=reason,
        node=budget.termination_node
        or (budget.token_block.node if budget.token_block else error.node if error else "run"),
        completed=[step for step, done in steps.items() if done],
        unfinished=[step for step, done in steps.items() if not done],
        target_duration_seconds=request.duration_seconds,
        reported_tokens=budget.reported_tokens,
        remaining_tokens=budget.remaining_tokens,
        draft=draft,
        best_candidate=RejectedCandidate.model_validate(best) if best is not None else None,
        partial_revision=partial_revision,
        partial_review_status="UNREVIEWED" if partial_revision is not None else None,
        completed_chapters=list(range(1, completed_count + 1)),
        unfinished_chapters=list(range(completed_count + 1, planned_count + 1)),
        chapter_count_estimated=estimated,
        completed_platforms=[p for p in request.platforms if p in planned_platforms],
        unfinished_platforms=[p for p in request.platforms if p not in planned_platforms],
    )
