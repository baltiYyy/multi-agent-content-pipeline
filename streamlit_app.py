import asyncio
import json
from html import escape
from math import isfinite
from pathlib import Path

import streamlit as st
from pydantic import ValidationError

from content_pipeline.config import MAX_REVIEW_ATTEMPTS, MIN_VIDEO_SECONDS, Settings
from content_pipeline.deliverables import (
    ASSET_COLUMNS,
    budget_delivery_files,
    candidate_files,
    delivery_details,
    material_rows,
    production_files,
    production_zip,
    storyboard_rows,
    timecode,
)
from content_pipeline.models import BudgetDelivery, ContentRequest, HumanDecision, ScriptResult
from content_pipeline.run_data import (
    AGENT_NAMES,
    elapsed_seconds,
    execution_calls,
    load_run,
    public_state,
    usage_totals,
)
from content_pipeline.runtime import json_data
from content_pipeline.source_policy import default_source_policy
from content_pipeline.workflow import REVIEW_STOP_MESSAGES, ContentPipeline

ROOT = Path(__file__).resolve().parent
DEFAULT_TASK = ContentRequest(
    category="科技",
    brief="选取近期科技动态，用普通观众能理解的中文讲清变化与用途。只引用可追溯事实。",
)
STAGES = {
    "topic": "检索与选题",
    "script": "编写分镜",
    "review": "审核与修改",
    "distribution": "平台适配",
}
LABELS = {
    "waiting": ("等待", "gray"),
    "unrecorded": ("未记录", "gray"),
    "partial": ("部分完成", "orange"),
    "running": ("运行中", "blue"),
    "completed": ("成功", "green"),
    "succeeded": ("已完成", "green"),
    "failed": ("执行失败", "red"),
    "budget_tokens": ("Token 预算停机", "orange"),
    "budget_time": ("时长预算停机", "orange"),
    "budget_search": ("搜索预算停机", "orange"),
    "awaiting_human": ("等待人工处理", "orange"),
    "review_stalled": ("审核未收敛", "orange"),
    "review_limit": ("达到审核次数上限", "orange"),
    "human_limit": ("达到人工追加上限", "orange"),
    "cancelled": ("已取消", "gray"),
    "PASS": ("通过", "green"),
    "REJECT": ("退回修改", "orange"),
    "planned": ("方案已生成", "green"),
    "approve": ("人工批准", "green"),
    "revise": ("人工要求修改", "orange"),
    "abort": ("人工取消", "gray"),
}
DIMENSIONS = {
    "relevance": "相关性",
    "structure": "结构",
    "logic": "逻辑",
    "pacing": "节奏",
    "audience": "受众",
    "facts_safety": "事实与安全",
}
SOURCE_POLICY = default_source_policy()
ESTIMATE_BASES = {
    "history": "历史校准",
    "history_nearby": "邻近规模历史校准",
    "history_long_task": "长脚本同任务历史校准",
    "conservative_default": "保守默认",
}
BUDGET_REASONS = {
    "budget_tokens": "Token 预算不足或已耗尽",
    "budget_time": "运行时长达到上限",
    "budget_search": "搜索调用次数达到上限",
}


def pill(label, color="gray"):
    return f'<span class="pipeline-pill {color}">{escape(label)}</span>'


def status_pill(status):
    label, color = LABELS.get(status, (status, "gray"))
    return pill(label, color)


def field(label, value):
    return (
        f'<div class="pipeline-field"><p class="pipeline-label">{escape(label)}</p>'
        f'<div class="pipeline-copy">{escape(value)}</div></div>'
    )


def saved_events(record):
    legacy = {
        error["node"]: error["kind"]
        for error in record.get("errors", [])
        if error["kind"] in BUDGET_REASONS
    }
    for alias in ("search_plan", "topic.search"):
        if alias in legacy:
            legacy.setdefault("topic", legacy[alias])
    events = []
    for event in record.get("events", []):
        node, action = event["node"], event["action"]
        events.append((node, legacy.get(node, action) if action == "failed" else action))
    return events


def display_status(record):
    if record["status"] == "failed":
        budget = (record.get("execution") or {}).get("budget") or {}
        if budget.get("termination") in BUDGET_REASONS:
            return budget["termination"]
        for error in record.get("errors", []):
            if error["kind"] in BUDGET_REASONS:
                return error["kind"]
        for error in record.get("errors", []):
            if error["kind"] in REVIEW_STOP_MESSAGES or error["kind"] == "human_limit":
                return error["kind"]
    return record["status"]


def rollback_paths(events):
    """Show only the steps observed after each rejection, including incomplete paths."""
    paths = []
    rejected = False
    active = None
    for node, action in events:
        if node == "script":
            if rejected:
                active = {"Script": action}
                paths.append(active)
                rejected = False
            elif active is not None:
                active["Script"] = action
        elif node == "review":
            if active is not None:
                active["Review"] = action
            if action in {"PASS", "REJECT", "failed"} or action in BUDGET_REASONS:
                active = None
                rejected = action == "REJECT"
        elif node == "human" and action == "revise" and rejected:
            active = {"人工": "已提交改稿"}
            paths.append(active)
            rejected = False
    return paths


def draw_progress(slot, events, platforms, *, state=None):
    statuses = {node.removeprefix("distribution."): action for node, action in events}
    terminal = state in {
        "succeeded",
        "awaiting_human",
        "failed",
        "cancelled",
        "human_limit",
        *BUDGET_REASONS,
        *REVIEW_STOP_MESSAGES,
    }
    empty_state = "unrecorded" if terminal else "waiting"
    if terminal:
        statuses = {
            node: empty_state if action == "running" else action
            for node, action in statuses.items()
        }
    children = [statuses.get(platform, empty_state) for platform in platforms]
    if "failed" in children:
        distribution = "failed"
    elif stopped := next((child for child in children if child in BUDGET_REASONS), None):
        distribution = stopped
    elif children and all(child == "planned" for child in children):
        distribution = "completed"
    elif not terminal and (
        "running" in children or "planned" in children or statuses.get("distribute") == "running"
    ):
        distribution = "running"
    elif "planned" in children:
        distribution = "partial"
    else:
        distribution = empty_state
    statuses["distribution"] = distribution

    nodes = "".join(
        f"<li><h3>{AGENT_NAMES[role]}</h3><p>{description}</p>"
        f"{status_pill(statuses.get(role, empty_state))}</li>"
        for role, description in STAGES.items()
    )
    trace = ""
    if paths := rollback_paths(events):
        rows = []
        for path in paths:
            steps = ["<span>Review <strong>退回</strong></span>"]
            for name, action in path.items():
                if terminal and action == "running":
                    action = "unrecorded"
                label = LABELS.get(action, (action, "gray"))[0]
                if name == "Script" and action == "completed":
                    label = "已修改"
                steps.append(f"<span>{name} <strong>{escape(label)}</strong></span>")
            rows.append("<li>" + '<span aria-hidden="true">→</span>'.join(steps) + "</li>")
        trace = (
            f'<div class="pipeline-rollback"><h3>审核回退记录</h3><ol>{"".join(rows)}</ol></div>'
        )
    caption = status_pill(state) if state else ""
    with slot.container():
        st.html(
            '<section class="pipeline-workflow" aria-label="Agent 协作流程">'
            '<div class="pipeline-section-heading"><h2>Agent 协作流程</h2>'
            f'{caption}</div><ol class="pipeline-stages">{nodes}</ol>{trace}</section>'
        )


def read_record(data):
    try:
        record = load_run(data)
        raw_events = json.loads(data).get("events", [])
        # The contract fills defaults during validation. An archive only has its saved readings.
        for event, original in zip(record.get("events", []), raw_events, strict=True):
            for key in ("attempts", "created_at"):
                if key not in original:
                    event.pop(key, None)
    except (ValueError, TypeError):
        st.error("无法读取此文件。请选择工作流导出的单次运行 JSON。")
    else:
        st.session_state.record = record


def sidebar_controls():
    try:
        defaults = Settings(_env_file=ROOT / ".env")
    except (ValidationError, ValueError):
        defaults = None
    with st.sidebar:
        st.subheader("创作任务")
        with st.container(border=True):
            category = st.text_input("内容品类", DEFAULT_TASK.category)
            brief = st.text_area("创作需求 Brief", DEFAULT_TASK.brief, height=88)
            audience = st.text_input("目标受众", DEFAULT_TASK.audience)
            maximum = defaults.max_video_seconds if defaults else None
            duration = st.number_input(
                "视频时长（秒）",
                min_value=MIN_VIDEO_SECONDS,
                max_value=maximum,
                value=min(DEFAULT_TASK.duration_seconds, maximum)
                if maximum
                else DEFAULT_TASK.duration_seconds,
            )
            platforms = st.multiselect("分发平台", DEFAULT_TASK.platforms, DEFAULT_TASK.platforms)
            if defaults is not None and platforms:
                recommendation = defaults.recommended_budget(duration, len(platforms))
                st.caption(
                    f"自动推荐预算 · {recommendation.tokens:,} Token / "
                    f"{recommendation.seconds:g} 秒"
                )
            model_col, search_col = st.columns(2, gap="small")
            llm = model_col.selectbox("LLM 模式", ["Mock", "Real"])
            search = search_col.selectbox("搜索模式", ["Mock", "Tavily"])
            with st.expander("单次运行资源预算"):
                max_tokens = st.number_input(
                    "Run Token 上限",
                    min_value=1,
                    step=1000,
                    value=None,
                    placeholder="自动",
                    help="留空时先使用 MAX_RUN_TOKENS 配置，否则按视频时长推荐。",
                )
                max_seconds = st.number_input(
                    "Run 时长上限（秒）",
                    min_value=0.1,
                    value=None,
                    placeholder="自动",
                    help="留空时先使用 MAX_RUN_SECONDS 配置，否则按视频时长推荐。",
                )
                max_searches = st.number_input(
                    "Run 搜索次数上限",
                    min_value=1,
                    max_value=50,
                    value=None,
                    placeholder="8（默认）",
                )
                max_reviews = st.number_input(
                    "自动审核次数上限",
                    min_value=1,
                    max_value=MAX_REVIEW_ATTEMPTS,
                    value=None,
                    placeholder="自动",
                    help="留空时先使用 MAX_REVIEW_ATTEMPTS 配置，否则按视频时长推荐。",
                )
                if defaults is not None and platforms:
                    limits = defaults.effective_budget(
                        recommendation,
                        tokens=max_tokens,
                        seconds=max_seconds,
                        review_attempts=max_reviews,
                    )
                    st.caption(
                        f"每轮推荐 {recommendation.review_attempts} 次 · "
                        f"本次采用 {limits.review_attempts} 次"
                    )
                    plan = recommendation.plan
                    if plan.method == "chapter_costs":
                        st.caption(
                            f"预计 {plan.estimated_chapters} 章 · "
                            f"首轮审核约 {plan.estimated_review_calls} 次调用 · "
                            f"{plan.platforms} 个平台"
                            + (" · 历史样本范围外推" if plan.extrapolated else "")
                        )
                    else:
                        st.caption("沿用已配置的旧版线性推荐")
                review_slot = st.empty()
            with st.expander("Mock 审核演示"):
                scenario = st.selectbox(
                    "审核场景",
                    ["pass", "reject_once", "always_reject"],
                    format_func={
                        "pass": "直接通过",
                        "reject_once": "退回一次后通过",
                        "always_reject": "退回至人工审核",
                    }.get,
                )
            if defaults is not None and platforms:
                st.caption(f"本次上限 · {limits.tokens:,} Token / {limits.seconds:g} 秒")
            submitted = st.button("开始生产", type="primary", width="stretch")
        st.divider()
        st.subheader("运行记录")
        demos = {
            "导师整改真实运行": ROOT / "runs" / "mentor_real_news_verified.json",
            "优化后真实运行": ROOT / "runs" / "optimized_verified_run.json",
            "原始真实运行": ROOT / "runs" / "real_run.json",
            "Mock 示例": ROOT / "reports" / "mock_run.json",
        }
        available = {name: path for name, path in demos.items() if path.is_file()}
        selected = st.selectbox("本地示例", list(available), index=None, placeholder="选择运行记录")
        if st.button("打开示例", disabled=selected is None, width="stretch"):
            try:
                read_record(available[selected].read_bytes())
            except OSError:
                st.error("示例文件不可读取，请重新选择。")
        uploaded = st.file_uploader("导入运行 JSON", type=["json"])
        if uploaded is not None and st.button("读取上传文件", width="stretch"):
            read_record(uploaded.getvalue())
        pending = st.session_state.get("pending_record")
        if pending and st.session_state.get("record") is not pending:
            if st.button("返回待审核任务", width="stretch"):
                st.session_state.record = pending
    if submitted:
        try:
            request = ContentRequest(
                category=category,
                brief=brief,
                audience=audience,
                duration_seconds=duration,
                platforms=platforms,
            )
            settings = Settings(
                _env_file=ROOT / ".env",
                llm_mode=llm.lower(),
                llm_provider="deepseek",
                search_mode=search.lower(),
                **{
                    key: value
                    for key, value in {
                        "max_run_tokens": max_tokens,
                        "max_run_seconds": max_seconds,
                        "max_search_calls": max_searches,
                        "max_review_attempts": max_reviews,
                    }.items()
                    if value is not None
                },
            )
            pipeline = ContentPipeline(
                settings, mock_scenario=scenario if llm == "Mock" else "pass"
            )
        except ValidationError:
            st.error("请填写品类、Brief 和受众，选择至少一个平台，并检查本地 .env 配置。")
        except ValueError:
            st.error("真实服务配置无效。请检查 .env 中所选服务的 API Key 与模型设置。")
        else:
            return (pipeline, request), review_slot
    return None, review_slot


def execute(slot, review_slot, pipeline, *, request=None, pending=None, decision=None):
    events = saved_events(pending) if pending else []
    platforms = pending["request"]["platforms"] if pending else request.platforms
    if pending:
        review_cap = pending["execution"]["budget"]["max_review_attempts"]
        reviews_used = 0 if decision.action == "revise" else pending["review_in_cycle"]
    else:
        settings = pipeline.settings
        review_cap = settings.effective_budget(
            settings.recommended_budget(request.duration_seconds, len(request.platforms))
        ).review_attempts
        reviews_used = 0
    draw_progress(slot, events, platforms, state="running")
    budget_slot = st.empty()

    def notify(node, action):
        nonlocal reviews_used
        if node in STAGES or node in platforms or node == "distribute":
            events.append((node, action))
            draw_progress(slot, events, platforms, state="running")
        if node == "review":
            if action in {"PASS", "REJECT", *REVIEW_STOP_MESSAGES}:
                reviews_used += 1
            label = LABELS.get(action, LABELS["failed"])[0]
            if action == "running":
                label = f"正在执行本轮第 {reviews_used + 1} 次审核"
            review_slot.caption(
                f"{label} · 已完成 {reviews_used} / {review_cap} 次 · "
                f"剩余 {max(0, review_cap - reviews_used)} 次"
            )
        if node == "script" and action == "running":
            revision = (
                "正在根据审核意见修订" if any(n == "review" for n, _ in events) else "正在编写首稿"
            )
            review_slot.caption(f"当前修订状态 · {revision}")

    def preview(budget, node, reserved):
        budget_slot.caption(
            f"已报告 {metric_value(budget.reported_tokens)} / {budget.max_tokens:,} Token · "
            f"请求前可用 {metric_value(budget.remaining_tokens)} Token · "
            f"下一次调用（{node}）估算预留 {reserved:,} Token"
        )

    try:
        if pending:
            state = asyncio.run(
                pipeline.resume(pending["run_id"], decision, notify=notify, budget_preview=preview)
            )
        else:
            state = asyncio.run(pipeline.run(request, notify=notify, budget_preview=preview))
    except Exception as exc:
        # Show a safe failure even if an SDK exception contains a response or credentials.
        draw_progress(slot, events, platforms, state="failed")
        st.error(f"运行中断（{type(exc).__name__}）。请检查本地运行环境后重试。")
        return
    finally:
        budget_slot.empty()
    record = json.loads(json_data(public_state(state)))
    st.session_state.record = record
    if state["status"] == "awaiting_human":
        st.session_state.pending_record = record
        st.session_state.pending_pipeline = pipeline
    elif pending:
        st.session_state.pop("pending_record", None)
        st.session_state.pop("pending_pipeline", None)


def human_review(record, slot, review_slot):
    if record["status"] != "awaiting_human":
        return
    stop = record.get("review_stop_reason") or "review_limit"
    st.warning(f"等待人工处理 · {LABELS[stop][0]}。{REVIEW_STOP_MESSAGES[stop]}")
    if detail := (record.get("interrupts") or [{}])[-1]:
        if "max_human_revisions" in detail:
            st.caption(
                f"自动审核累计 {detail['review_count']} 次；本轮 "
                f"{detail['review_in_cycle']} / {detail['max_review_attempts']} 次。"
                f"人工追加修改 {detail['human_revisions']} / {detail['max_human_revisions']} 轮。"
                "提交「修改后重新审核」会开始新一轮自动审核。"
            )
    if latest := (record.get("reviews") or [None])[-1]:
        for issue in latest["issues"]:
            st.text(f"• {issue}")
    pending = st.session_state.get("pending_record")
    if record is not pending:
        st.info("此记录来自 JSON 快照。请回到原运行会话操作，或重新运行任务以建立检查点。")
        return
    with st.form("human_review"):
        reviewer = st.text_input("审核人")
        choices = {"revise": "修改后重新审核", "approve": "批准并继续生成方案", "abort": "取消任务"}
        action = st.selectbox("处理动作", list(choices), format_func=choices.get)
        feedback = st.text_area("审核意见（要求修改时必填）")
        submitted = st.form_submit_button("提交人工决定", type="primary")
    if submitted:
        try:
            decision = HumanDecision(action=action, reviewer=reviewer, feedback=feedback)
        except ValidationError:
            st.error("请填写审核人。选择修改时还需填写审核意见。")
            return
        execute(
            slot,
            review_slot,
            st.session_state.pending_pipeline,
            pending=pending,
            decision=decision,
        )
        if st.session_state.record is not record:
            st.rerun()


def show_topic(record):
    topic = record.get("topic")
    if not topic:
        st.info("当前运行尚无选题。")
        show_search_trace(record)
        return
    heat = {"low": "低", "medium": "中", "high": "高"}[topic["expected_heat"]]
    mode = "Mock 生成" if topic["generation_mode"] == "mock" else "真实模型生成"
    st.html(
        '<article class="pipeline-card pipeline-topic">'
        f'<div class="pipeline-pills">{pill(topic["category"], "blue")}{pill(mode)}'
        f"{pill(f'预期热度 · {heat}', 'orange')}</div>"
        f"<h2>{escape(topic['title'])}</h2>"
        '<div class="pipeline-grid topic-details">'
        f"<div>{field('目标受众', topic['target_audience'])}"
        f"{field('核心创意', topic['core_idea'])}</div>"
        f"<div>{field('推荐理由', topic['recommendation_reason'])}"
        f"{field('热度依据（模型估计）', topic['heat_basis'])}</div></div></article>"
    )
    sources = []
    for source in topic["search"]["sources"]:
        title = escape(source["title"])
        if source["is_mock"]:
            origin = pill("Mock 模拟")
        else:
            provider = "Tavily" if topic["search"]["provider"] == "tavily" else "真实检索"
            origin = pill(provider, "green")
            url = escape(source["url"], quote=True)
            title = f'<a href="{url}" target="_blank" rel="noopener noreferrer">{title}</a>'
        cited = source["source_id"] in topic["source_ids"]
        provenance = pill("已引用", "blue") if cited else pill("候选")
        date = source.get("published_at") or "日期未记录"
        sources.append(
            '<li class="pipeline-source"><div class="pipeline-source-title">'
            f'<h3>{title}</h3><div class="pipeline-pills">{origin}{provenance}</div></div>'
            f'<p class="pipeline-muted">{escape(source["source_id"])} · {escape(date)}</p>'
            "<details><summary>查看出处摘录</summary>"
            f'<div class="pipeline-copy">{escape(source["snippet"])}</div></details></li>'
        )
    st.html(
        f'<section class="pipeline-card"><h3>检索来源</h3>'
        f'<ul class="pipeline-sources">{"".join(sources)}</ul></section>'
    )
    show_search_trace(record)


def show_search_trace(record):
    plan = record.get("search_plan")
    if not plan:
        return
    trace = record.get("search_trace") or {}
    queries = {query["kind"]: query for query in trace.get("queries", [])}
    intents = SOURCE_POLICY.category(record["request"]["category"]).intents
    with st.expander("检索意图与 Top-N 排序"):
        st.subheader("检索意图")
        for intent in plan["intents"]:
            query = queries.get(intent["kind"])
            label = (query or {}).get("label")
            default = intents.get(intent["kind"])
            label = label or (default.label if default else intent["kind"])
            st.html(f"<strong>{escape(label)}</strong>")
            st.text(intent["query"])
            st.caption(intent["reason"])
            if query:
                details = f"{query['attempts']} 次调用 · 返回 {query['returned']} 条"
                if error := query.get("error"):
                    details += f" · {error['message']}"
                st.caption(details)
        if not trace:
            return
        st.subheader(f"Top-{trace['top_n']} 来源排序")
        st.caption(
            f"合并 {trace['duplicates']} 条重复结果。分数用于来源排序，"
            "企业公告中的效果主张仍需核验。"
        )
        for rank, source in enumerate(trace["ranking"], 1):
            title = escape(source["title"])
            if source["source_type"] != "mock":
                url = escape(source["url"], quote=True)
                title = f'<a href="{url}" target="_blank" rel="noopener noreferrer">{title}</a>'
            kind = SOURCE_POLICY.kinds.get(source["source_type"])
            source_type = source.get("source_label") or (
                kind.label if kind else source["source_type"]
            )
            source_id = source.get("selected_source_id") or "未入选"
            score = f"{source['score']:.2f}"
            st.html(
                '<article class="pipeline-card pipeline-ranked-source">'
                f"<h4>{rank}. {title}</h4>"
                f'<div class="pipeline-pills">{pill(source_type)}{pill(source_id, "blue")}'
                f"{pill(score)}</div>"
                f"<p>{escape(source.get('published_at') or '日期未记录')}"
                f" · {escape(source['reason'])}</p></article>"
            )


def show_script(record):
    if partial := record.get("partial_script"):
        st.warning(
            f"第 {partial['revision']} 版只完成 {len(partial['chapters'])} 章，"
            f"合计 {partial['total_duration_seconds']} / {partial['target_duration_seconds']} 秒。"
            "此稿未完成审核。"
        )
        st.download_button(
            "下载未完成分镜 JSON",
            json_data(partial),
            file_name=f"storyboard_v{partial['revision']}_INCOMPLETE.json",
            mime="application/json",
            on_click="ignore",
        )
    current = record.get("script")
    if not current:
        st.info("当前运行尚无分镜。")
        return
    scripts = {script["revision"]: script for script in record.get("scripts", [])}
    scripts.setdefault(current["revision"], current)
    versions = sorted(scripts)
    revision = st.selectbox(
        "脚本版本",
        versions,
        index=len(versions) - 1,
        format_func=lambda value: f"第 {value} 版",
        key=f"version_{record['run_id']}_{current['revision']}",
        width=180,
    )
    script = scripts[revision]
    script_model = ScriptResult.model_validate(script)
    segments = storyboard_rows(script_model)
    timeline = [
        (shot, f"{timecode(row['start'])}–{timecode(row['end'])}")
        for shot, row in zip(script["shots"], segments, strict=True)
    ]
    duration = f"{len(timeline)} 个镜头 · {script_model.total_duration_seconds} 秒"
    target = script_model.target_duration_seconds or record["request"]["duration_seconds"]
    actual = segments[-1]["end"]
    chapters = script_model.chapters
    chapter_rows = []
    for index, chapter in enumerate(chapters, 1):
        start = segments[chapter.first_shot - 1]["start"]
        end = segments[chapter.last_shot - 1]["end"]
        chapter_rows.append(
            {
                "章节": f"{index}. {chapter.title}",
                "起止时间": f"{timecode(start)}–{timecode(end)}",
                "规划秒数": chapter.planned_seconds or end - start,
                "目标": chapter.goal,
                "镜头范围": f"{chapter.first_shot}–{chapter.last_shot}",
            }
        )
    proportions = (
        [
            (str(index), sum(row["seconds"] for row in segments[c.first_shot - 1 : c.last_shot]))
            for index, c in enumerate(chapters, 1)
        ]
        if chapters
        else [(str(row["shot"]), row["seconds"]) for row in segments]
    )
    bars = "".join(
        f'<li style="flex: {seconds} 1 0" title="第 {label} 项 · {seconds} 秒">{label}</li>'
        for label, seconds in proportions
    )
    match = "符合目标时长" if actual == target else "与目标时长不一致"
    match_color = "green" if actual == target else "orange"
    timeline_label = "按时长比例排列的章节" if chapters else "按时长比例排列的镜头"
    st.html(
        '<section class="pipeline-card">'
        '<div class="pipeline-section-heading"><h3>镜头概览</h3>'
        f"{pill(duration, 'blue')}"
        '</div><div class="pipeline-grid script-intro">'
        f"{field('开场', script['hook'])}{field('结尾', script['ending'])}</div>"
        f'<ol class="pipeline-duration-bar" aria-label="{timeline_label}">{bars}</ol>'
        f'<p class="pipeline-muted">合计 {actual} 秒 · 目标 {target} 秒 '
        f"{pill(match, match_color)}</p></section>"
    )
    selected_shots = timeline
    if chapters:
        with st.expander(f"分段大纲 · {len(chapters)} 段"):
            st.text(script_model.continuity)
            st.dataframe(chapter_rows, hide_index=True, width="stretch")
        chapter_index = st.selectbox(
            "查看章节",
            range(len(chapters)),
            format_func=lambda index: chapter_rows[index]["章节"],
            key=f"chapter_{record['run_id']}_{revision}",
        )
        chapter = chapters[chapter_index]
        selected_shots = timeline[chapter.first_shot - 1 : chapter.last_shot]
    rows = "".join(
        f'<tr><th scope="row">{shot["shot_number"]:02}</th><td>{interval}</td>'
        f"<td>{shot['duration_seconds']} 秒</td><td>{escape(shot['purpose'])}</td></tr>"
        for shot, interval in selected_shots
    )
    st.html(
        '<table class="pipeline-table" aria-label="镜头概览">'
        '<thead><tr><th scope="col">镜头</th><th scope="col">时间轴</th>'
        '<th scope="col">时长</th><th scope="col">镜头目的</th></tr></thead>'
        f"<tbody>{rows}</tbody></table>"
    )
    for index, (shot, interval) in enumerate(selected_shots):
        label = f"镜头 {shot['shot_number']:02} · {interval} · {shot['duration_seconds']} 秒"
        with st.expander(label, expanded=index == 0):
            st.html(
                '<div class="pipeline-grid shot-detail">'
                f"{field('画面描述', shot['visual'])}{field('台词', shot['dialogue'])}"
                '</div><div class="pipeline-grid shot-meta">'
                f"{field('BGM', shot['bgm'])}{field('转场', shot['transition'])}"
                f"{field('镜头目的', shot['purpose'])}</div>"
            )
    with st.expander("素材清单"):
        st.caption("从当前分镜提取的制作需求。请按实际素材确认授权和核验状态。")
        st.dataframe(
            [
                {label: row[key] for key, label in ASSET_COLUMNS.items()}
                for row in material_rows(script_model)
            ],
            hide_index=True,
        )
    with st.expander("编导交付下载"):
        files = production_files(record, script_model)
        downloads = [
            ("分镜 CSV", "storyboard.csv", "text/csv"),
            (
                "分镜与素材 XLSX",
                "production.xlsx",
                "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            ),
            ("素材清单 CSV", "materials.csv", "text/csv"),
            ("脚本 Markdown", "script.md", "text/markdown"),
            ("运行 JSON", "run.json", "application/json"),
        ]
        for label, name, mime in downloads:
            st.download_button(
                label,
                files[name],
                file_name=name,
                mime=mime,
                key=f"export-{name}",
                on_click="ignore",
            )
        st.download_button(
            "下载完整编导 ZIP",
            production_zip(files),
            file_name=f"production_v{revision}.zip",
            mime="application/zip",
            on_click="ignore",
        )


def show_reviews(record):
    candidate = record.get("best_candidate")
    if candidate:
        st.warning(
            f"最佳未通过候选稿 · NOT_APPROVED · 脚本 V{candidate['script_revision']} "
            f"· 第 {candidate['review_attempt']} 次审核"
        )
        if candidate["unresolved_risks"]:
            st.markdown("**未解决风险**")
            for risk in candidate["unresolved_risks"]:
                st.text(f"• {risk}")
        for name, data in candidate_files(record).items():
            label = "Markdown" if name.endswith(".md") else "JSON"
            st.download_button(
                f"下载候选稿与审核意见（{label}）", data, file_name=name, on_click="ignore"
            )
    reviews = record.get("reviews", [])
    if not reviews:
        st.info("当前运行尚无审核记录。")
        return
    st.html(
        '<div class="pipeline-section-heading"><h3>审核历史</h3>'
        f"{pill(f'{len(reviews)} 条审核记录')}</div>"
    )
    for review in reversed(reviews):
        label = f"第 {review['attempt']} 次 · 脚本 V{review['script_revision']} · "
        expanded = review is reviews[-1] or (
            candidate is not None and review["attempt"] == candidate["review_attempt"]
        )
        with st.expander(label + LABELS[review["status"]][0], expanded=expanded):
            scores = "".join(
                f"<li><span>{DIMENSIONS[item['dimension']]}</span>"
                f"<strong>{item['score']}<small> / 5</small></strong>"
                f'<meter min="0" max="5" value="{item["score"]}" '
                f'aria-label="{DIMENSIONS[item["dimension"]]}"></meter></li>'
                for item in review["dimensions"]
            )
            st.html(
                f'<ul class="pipeline-scores" aria-label="六维审核评分">{scores}</ul>'
                f"{field('审核理由', review['overall_reason'])}"
            )
            with st.expander("查看六维评分依据"):
                st.html(
                    "".join(
                        field(DIMENSIONS[item["dimension"]], item["reason"])
                        for item in review["dimensions"]
                    )
                )
            changes = review.get("issue_changes", [])
            if changes:
                active = [item for item in changes if item["state"] != "RESOLVED"]
                blockers = sum(item["blocking"] for item in active)
                resolved = len(changes) - len(active)
                regressed = sum(item["state"] == "REGRESSED" for item in active)
                new = sum(item["first_revision"] == review["script_revision"] for item in active)
                st.caption(
                    f"阻断 {blockers} · 本轮解决 {resolved} · 新发现 {new} · 回归 {regressed}"
                )
                for severity in ("Critical", "Major", "Minor"):
                    group = [item for item in active if item["severity"] == severity]
                    if group:
                        st.markdown(f"**{severity} · {len(group)}**")
                        for item in group:
                            st.text(f"{item['issue_id']} · {item['state']} · {item['description']}")
                if resolved:
                    with st.expander("已解决问题及核验依据"):
                        for item in changes:
                            if item["state"] == "RESOLVED":
                                st.text(f"{item['issue_id']} · {item['description']}")
                                st.text(item["evidence"])
            sections = []
            for key, label in (("issues", "问题"), ("suggestions", "修改建议")):
                if key == "issues" and changes:
                    continue
                if key == "suggestions" and review["status"] == "PASS":
                    label = "可选优化建议"
                items = "".join(f"<li>{escape(item)}</li>" for item in review[key])
                details = f"<ul>{items}</ul>" if items else "<p>无</p>"
                sections.append(f'<div class="pipeline-note {key}"><h4>{label}</h4>{details}</div>')
            st.html(f'<div class="pipeline-grid review-notes">{"".join(sections)}</div>')
    for decision in record.get("human_decisions", []):
        action = {"approve": "批准", "revise": "要求修改", "abort": "取消"}.get(decision["action"])
        st.html(field(f"人工处理 · {action} · {decision['reviewer']}", decision["feedback"]))


def show_distribution(record):
    distribution = record.get("distribution")
    plans = distribution["plans"] if distribution else record.get("platform_plans", [])
    if not plans:
        st.info("当前运行尚无平台方案。")
        return
    st.caption("运营草案 · 未发布")
    if distribution is None:
        st.warning("部分平台生成失败。以下是已取得的方案。")
    tabs = st.tabs([plan["platform"] for plan in plans])
    for tab, plan in zip(tabs, plans, strict=True):
        with tab:
            tags = "".join(pill(f"#{tag}", "blue") for tag in plan["tags"])
            st.html(
                '<article class="pipeline-card pipeline-plan">'
                f'<h2>{escape(plan["title"])}</h2><div class="pipeline-pills">{tags}</div>'
                '<div class="pipeline-grid plan-details">'
                f"{field('内容简介', plan['description'])}"
                "<aside>"
                f"{field('呈现形式', plan['content_format'])}"
                f"{field('发布建议', plan['publishing_advice'])}</aside></div></article>"
            )


def metric_value(value, suffix=""):
    return f"{value:,}{suffix}" if type(value) is int and value >= 0 else "未记录"


def recorded_reservation(call):
    if type(reserved := call.get("reserved_tokens")) is int:
        return reserved
    inputs, outputs = call.get("input_token_estimate"), call.get("output_token_limit")
    return inputs + outputs if type(inputs) is int and type(outputs) is int else None


def seconds_label(value):
    if type(value) in (int, float) and isfinite(value) and value >= 0:
        return f"{value:.2f} 秒"
    return "未记录"


def show_metrics(record):
    calls = execution_calls(record)
    elapsed = elapsed_seconds(record)
    execution = record.get("execution") or {}
    if budget := execution.get("budget"):
        with st.container(border=True):
            st.subheader("Run 资源预算")
            recommended_tokens = budget.get("recommended_tokens")
            recommended_seconds = budget.get("recommended_seconds")
            if recommended_tokens is not None and recommended_seconds is not None:
                st.caption(
                    f"本次自动推荐 · {recommended_tokens:,} Token / {recommended_seconds:g} 秒"
                )
            st.write(
                f"Token {metric_value(budget.get('reported_tokens'))} / {budget['max_tokens']:,} · "
                f"执行时长 {seconds_label(budget['elapsed_seconds'])} "
                f"/ {budget['max_seconds']:g} 秒"
            )
            st.write(
                f"搜索 {budget['search_calls']} / {budget['max_search_calls']} 次 · "
                f"每轮自动审核上限 {budget['max_review_attempts']} 次"
            )
            show_review_resources(record)
            held = budget.get("unreported_reserved_tokens", 0)
            active = budget.get("reserved_tokens")
            available = budget.get("remaining_tokens")
            if available is None and budget.get("reported_tokens") is not None:
                # Imported records hold no pending requests and predate reservation snapshots.
                active = 0
                available = max(0, budget["max_tokens"] - budget["reported_tokens"] - held)
            st.caption(
                f"可用 {metric_value(available)} Token · 在途预留 {metric_value(active)} · "
                f"未报告保留 {held:,}（{budget['unreported_calls']} 次） · "
                f"在途峰值 {metric_value(budget.get('peak_reserved_tokens'))}"
            )
            if reason := budget.get("termination"):
                st.warning(BUDGET_REASONS[reason])
            if block := budget.get("token_block"):
                basis = ESTIMATE_BASES.get(block.get("input_estimate_basis"), "未记录")
                st.caption(
                    f"输入估算依据 {basis} · 基础估算 "
                    f"{metric_value(block.get('base_input_estimate'))} Token"
                )
                st.write(
                    f"{block['node']} 第 {block['attempt']} 次请求未发送。"
                    f"输入估算 {block['input_estimate']:,} + "
                    f"最低输出 {block['minimum_output']:,} = "
                    f"{block['required_tokens']:,} Token，"
                    f"当时可用 {block['remaining_tokens']:,} Token。"
                )
                if planned_output := block.get("planned_output_limit"):
                    st.caption(
                        f"下一次调用的估算预留 "
                        f"{block['input_estimate'] + planned_output:,} Token（按计划输出上限）"
                    )
    topic = record.get("topic") or {}
    models = sorted({call["model"] for call in calls if isinstance(call.get("model"), str)})
    requested = execution.get("requested_model")
    llm = execution.get("llm_mode") or topic.get("generation_mode")
    search = execution.get("search_provider") or (topic.get("search") or {}).get("provider")
    search_label = {"tavily": "Tavily", "synthetic_fixture": "Mock"}.get(search, "未记录")
    model_label = " / ".join(models) if models else "未记录"
    if not models:
        if llm == "mock":
            model_label = "Mock"
        elif isinstance(requested, str) and requested:
            model_label = f"{requested}（请求模型）"
    summary = usage_totals(calls)
    with st.container(border=True, key="run_summary", gap="small"):
        st.html(
            '<div class="pipeline-section-heading"><h3>执行概览</h3>'
            f"{status_pill(display_status(record))}</div>"
        )
        for column, (label, value) in zip(
            st.columns(3, gap="small"),
            (
                ("执行耗时", seconds_label(elapsed)),
                ("审核次数", metric_value(record.get("review_attempts"), " 次")),
                (
                    "模型调用",
                    metric_value(len(calls), " 次")
                    if "calls" in execution or "model_completions" in execution
                    else "未记录",
                ),
            ),
            strict=True,
        ):
            column.metric(label, value, border=True)
        for column, (label, key) in zip(
            st.columns(3, gap="small"),
            (
                ("输入 Token", "input_tokens"),
                ("输出 Token", "output_tokens"),
                ("已报告 Token", "total_tokens"),
            ),
            strict=True,
        ):
            column.metric(label, metric_value(summary[key]), border=True)
        st.html(
            '<div class="pipeline-grid metrics-context">'
            f"{field('模型', model_label)}{field('搜索服务', search_label)}"
            f"{field('运行 ID', record['run_id'])}</div>"
        )
    if calls:
        coverage = f"{summary['calls_with_usage']} / {len(calls)} 次报告用量"
        st.html(
            f'<div class="pipeline-section-heading"><h3>模型调用明细</h3>{pill(coverage)}</div>'
        )
        metrics = {"input_tokens": "输入", "output_tokens": "输出", "total_tokens": "合计"}
        rows = []
        for role, name in (*AGENT_NAMES.items(), (None, "历史记录未标注 Agent")):
            matching = [call for call in calls if call.get("agent") == role]
            if matching:
                total = usage_totals(matching)
                rows.append(
                    {
                        "Agent": name,
                        "调用": total["calls"],
                        **{label: metric_value(total[key]) for key, label in metrics.items()},
                    }
                )
        st.dataframe(rows, hide_index=True, width="stretch")
        with st.expander("逐次调用"):
            st.dataframe(
                [
                    {
                        "序号": metric_value(call.get("call")),
                        "Agent": AGENT_NAMES.get(call.get("agent"), "未标注"),
                        "任务": call.get("task") or "未记录",
                        "平台": call.get("platform") or "未标注",
                        "尝试": metric_value(call.get("attempt")),
                        "耗时": seconds_label(call.get("elapsed_seconds")),
                        "结果": call.get("outcome") or "未记录",
                        "请求预留": metric_value(recorded_reservation(call)),
                        "推理 Token": metric_value(call.get("reasoning_tokens")),
                        "基础估算": metric_value(call.get("base_input_token_estimate")),
                        "预留输入": metric_value(call.get("input_token_estimate")),
                        "估算依据": ESTIMATE_BASES.get(call.get("input_estimate_basis"), "未记录"),
                        "历史样本": metric_value(call.get("input_estimate_samples")),
                        **{label: metric_value(call.get(key)) for key, label in metrics.items()},
                    }
                    for call in calls
                ],
                hide_index=True,
                width="stretch",
            )
    events = record.get("events", [])
    st.html(
        '<div class="pipeline-section-heading"><h3>执行事件</h3>'
        f"{pill(f'{len(events)} 条记录' if events else '未记录')}</div>"
    )
    if events:
        rows = "".join(
            "<tr>"
            f'<th scope="row">{escape(event["node"])}</th>'
            f"<td>{status_pill(action)}</td>"
            f"<td>{metric_value(event.get('attempts'))}</td>"
            f"<td>{escape(event.get('detail') or '—')}</td>"
            f"<td>{escape(event.get('created_at') or '未记录')}</td></tr>"
            for event, (_, action) in zip(events, saved_events(record), strict=True)
        )
        st.html(
            '<div class="pipeline-table-wrap"><table class="pipeline-table pipeline-events">'
            '<thead><tr><th scope="col">节点</th><th scope="col">事件</th>'
            '<th scope="col">尝试</th><th scope="col">详情</th><th scope="col">时间</th>'
            f"</tr></thead><tbody>{rows}</tbody></table></div>"
        )


def show_budget_delivery(record):
    delivery = BudgetDelivery.model_validate(record["delivery"])
    with st.container(border=True):
        st.subheader("降级交付")
        for line in delivery_details(delivery):
            st.text(line)
        if draft := record.get("partial_script") or record.get("script"):
            with st.expander(f"草稿 V{draft['revision']} 预览"):
                st.text(draft["title"])
                for shot in draft["shots"][:3]:
                    st.text(f"镜头 {shot['shot_number']} · {shot['dialogue']}")
                st.caption("完整稿件与现有分镜可从下方 ZIP 下载。")
        if delivery.draft and delivery.draft.review_attempt:
            review = next(
                item
                for item in record["reviews"]
                if item["attempt"] == delivery.draft.review_attempt
            )
            with st.expander("当前完整稿对应审核意见"):
                st.text(review["overall_reason"])
                for issue in (*review["issues"], *review["suggestions"]):
                    st.text(f"• {issue}")
        if delivery.best_candidate:
            candidate = delivery.best_candidate
            st.caption(
                f"最佳未通过稿 V{candidate.script_revision} · 第 {candidate.review_attempt} 次审核"
            )
        st.download_button(
            "下载降级交付 ZIP",
            production_zip(budget_delivery_files(record)),
            file_name="content_pipeline.incomplete.zip",
            mime="application/zip",
            on_click="ignore",
        )


def show_results(record):
    title, download = st.columns([3, 1], gap="small", vertical_alignment="center")
    with title:
        st.html('<h2 class="pipeline-results-heading">运行结果</h2>')
    with download:
        st.download_button(
            "下载运行 JSON",
            json_data(record),
            file_name="content_pipeline_run.json",
            mime="application/json",
            on_click="ignore",
            width="stretch",
        )
    budget_errors = [e for e in record.get("errors", []) if e["kind"] in BUDGET_REASONS]
    if budget_errors:
        budget = (record.get("execution") or {}).get("budget") or {}
        node = budget.get("termination_node") or budget_errors[0]["node"]
        reason = BUDGET_REASONS[budget_errors[0]["kind"]]
        st.warning(f"资源预算终止 · {node} · {reason}。已完成的产物可在分镜与审核页查看。")
        if record.get("best_candidate"):
            st.info("可下载最佳未通过稿及关联审核意见，交由人工处理。")
    if record.get("delivery"):
        show_budget_delivery(record)
    for error in record.get("errors", []):
        if error["kind"] in REVIEW_STOP_MESSAGES:
            st.warning(f"{LABELS[error['kind']][0]} · {error['message']}")
        elif error["kind"] not in BUDGET_REASONS:
            st.error(f"{error['node']} · {error['message']}（{error['attempts']} 次）")
        if error["kind"] == "output_truncated":
            truncated = [
                call for call in execution_calls(record) if call.get("finish_reason") == "length"
            ]
            if truncated:
                st.dataframe(
                    [
                        {
                            "任务": call["task"],
                            "尝试": call["attempt"],
                            "单次输出上限": metric_value(call.get("output_token_limit")),
                            "输出 Token": metric_value(call.get("output_tokens")),
                            "推理 Token": metric_value(call.get("reasoning_tokens")),
                            "结束原因": "length",
                        }
                        for call in truncated
                    ],
                    hide_index=True,
                    width="stretch",
                )
        if error["kind"] == "schema":
            failed = [
                call
                for call in execution_calls(record)
                if call.get("task") == error["node"] and call.get("outcome") == "schema_error"
            ][-error["attempts"] :]
            rows = [
                {
                    "尝试": call.get("attempt"),
                    "章节": call.get("chapter_index") or "—",
                    "失败字段": item.get("field") or "对象级",
                    "校验原因": item.get("reason") or f"{item.get('type')}（原记录无细节）",
                }
                for call in failed
                for item in call.get("validation_errors", [])
            ]
            if rows:
                st.dataframe(rows, hide_index=True, width="stretch")
            versions = "、".join(f"V{script['revision']}" for script in record.get("scripts", []))
            st.caption(f"已完成脚本版本 · {versions or '暂无'}")
            if record.get("best_candidate"):
                st.info("最佳未通过候选稿和审核意见可在「审核」页下载。")
    tabs = st.tabs(
        ["选题", "分镜", "审核", "分发", "协作 Memory", "运行指标"],
        default="运行指标" if not record.get("topic") else "选题",
    )
    for tab, render in zip(
        tabs[:4],
        [show_topic, show_script, show_reviews, show_distribution],
        strict=True,
    ):
        with tab:
            render(record)
    with tabs[-1]:
        show_metrics(record)
    with tabs[-2]:
        show_memory(record)


def show_memory(record):
    st.subheader("任务级 Shared Memory")
    st.caption(f"当前任务 · {LABELS.get(record['status'], (record['status'],))[0]}")
    st.text(record["request"]["brief"])
    topic = record.get("topic") or {}
    sources = (topic.get("search") or record.get("search_bundle") or {}).get("sources", [])
    for column, label, count in zip(
        st.columns(3),
        ("检索依据", "脚本版本", "审核记录"),
        (len(sources), len(record.get("scripts", [])), len(record.get("reviews", []))),
        strict=True,
    ):
        column.metric(label, count)
    st.subheader("结构化改稿交接")
    tasks = record.get("revision_tasks")
    if not tasks:
        st.info("当前记录没有改稿交接。")
        return
    st.dataframe(
        [
            {
                "交接": "Review → Script" if task["requested_by"] == "review" else "人工 → Script",
                "审核轮次": task["review_attempt"],
                "基础版本": task["base_revision"],
                "产出版本": task.get("result_revision"),
                "状态": "已交付" if task.get("result_revision") else "未交付",
            }
            for task in tasks
        ],
        hide_index=True,
    )
    reviews = {review["attempt"]: review for review in record.get("reviews", [])}
    for task in tasks:
        review = reviews.get(task["review_attempt"])
        if review:
            with st.expander(f"查看第 {review['attempt']} 次审核交接意见"):
                for item in dict.fromkeys(review["issues"] + review["suggestions"]):
                    st.text(f"• {item}")
                index = task.get("human_decision_index")
                if index is not None and index < len(record.get("human_decisions", [])):
                    st.text(record["human_decisions"][index]["feedback"])


def show_review_resources(record):
    budget = (record.get("execution") or {}).get("budget") or {}
    limit = budget.get("max_review_attempts")
    used = record.get("review_in_cycle")
    remaining = max(0, limit - used) if limit is not None and used is not None else None
    st.caption(
        f"当前审核轮已用 {metric_value(used)} / {metric_value(limit)} 次 · "
        f"剩余 {metric_value(remaining, ' 次')} · "
        f"累计 {metric_value(record.get('review_attempts'), ' 次')}"
    )
    latest = (record.get("reviews") or [None])[-1]
    review_label = "未记录"
    if latest:
        verdict = "审核通过" if latest["status"] == "PASS" else "审核退回"
        review_label = f"第 {latest['attempt']} 次 · {verdict}"
    versions = record.get("scripts")
    completed = max(0, len(versions) - 1) if versions is not None else None
    revision = f"最近完成 V{versions[-1]['revision']}" if versions else "未记录"
    if (tasks := record.get("revision_tasks")) and tasks[-1].get("result_revision") is None:
        revision += " · 有修订尚未完成"
    st.caption(f"最近审核 {review_label} · 修订状态 {revision}")
    calls = execution_calls(record)
    schema_retries = (
        sum(call.get("retry_kind") == "schema" for call in calls)
        if calls and all("retry_kind" in call for call in calls)
        else None
    )
    st.caption(
        f"已完成内容修订 {metric_value(completed, ' 次')} · "
        f"结构化输出重试 {metric_value(schema_retries, ' 次')} · "
        f"人工追加修改 {metric_value(record.get('human_revisions'), ' 轮')}"
    )
    status = display_status(record)
    if status in BUDGET_REASONS:
        st.caption(f"停止原因 · {LABELS[status][0]}")
    elif status == "awaiting_human" or status in REVIEW_STOP_MESSAGES:
        reason = record.get("review_stop_reason") or (
            status if status in REVIEW_STOP_MESSAGES else "review_limit"
        )
        st.caption(f"自动审核停止 · {LABELS[reason][0]}")
    elif status in {"failed", "human_limit", "cancelled"}:
        st.caption(f"运行结束 · {LABELS[status][0]}")


def main():
    st.set_page_config(page_title="内容生产控制台", layout="wide")
    st.html(ROOT / ".streamlit" / "ui.css")
    st.html(
        '<header class="pipeline-header"><h1>内容生产控制台</h1>'
        "<p>Multi-Agent Content Production Pipeline</p></header>"
    )
    launch, review_slot = sidebar_controls()
    progress = st.empty()
    record = st.session_state.get("record")
    if launch:
        pipeline, request = launch
        st.session_state.pop("record", None)
        execute(progress, review_slot, pipeline, request=request)
        record = st.session_state.get("record")
    if record:
        with review_slot.container():
            show_review_resources(record)
        draw_progress(
            progress,
            saved_events(record),
            record["request"]["platforms"],
            state=display_status(record),
        )
        human_review(record, progress, review_slot)
        show_results(record)
    elif not launch:
        draw_progress(progress, [], DEFAULT_TASK.platforms)
        st.info("在侧栏开始创作任务，或打开一份运行记录。")


main()
