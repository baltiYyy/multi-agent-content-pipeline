import asyncio
import json
from html import escape
from math import isfinite
from pathlib import Path

import streamlit as st
from pydantic import ValidationError

from content_pipeline.config import Settings
from content_pipeline.models import ContentRequest, HumanDecision
from content_pipeline.run_data import (
    AGENT_NAMES,
    elapsed_seconds,
    execution_calls,
    load_run,
    public_state,
    usage_totals,
)
from content_pipeline.runtime import json_data
from content_pipeline.workflow import ContentPipeline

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
    "failed": ("失败", "red"),
    "awaiting_human": ("等待人工处理", "orange"),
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
    return [(event["node"], event["action"]) for event in record.get("events", [])]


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
            if action in {"PASS", "REJECT", "failed"}:
                active = None
                rejected = action == "REJECT"
    return paths


def draw_progress(slot, events, platforms, *, state=None):
    statuses = {node.removeprefix("distribution."): action for node, action in events}
    terminal = state in {"succeeded", "awaiting_human", "failed", "cancelled"}
    empty_state = "unrecorded" if terminal else "waiting"
    if terminal:
        statuses = {
            node: empty_state if action == "running" else action
            for node, action in statuses.items()
        }
    children = [statuses.get(platform, empty_state) for platform in platforms]
    if "failed" in children:
        distribution = "failed"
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
    with st.sidebar:
        st.subheader("创作任务")
        with st.form("create"):
            category = st.text_input("内容品类", DEFAULT_TASK.category)
            brief = st.text_area("创作需求 Brief", DEFAULT_TASK.brief, height=88)
            audience = st.text_input("目标受众", DEFAULT_TASK.audience)
            duration = st.number_input("视频时长（秒）", 15, 300, DEFAULT_TASK.duration_seconds)
            platforms = st.multiselect("分发平台", DEFAULT_TASK.platforms, DEFAULT_TASK.platforms)
            model_col, search_col = st.columns(2, gap="small")
            llm = model_col.selectbox("LLM 模式", ["Mock", "Real"])
            search = search_col.selectbox("搜索模式", ["Mock", "Tavily"])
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
            submitted = st.form_submit_button("开始生产", type="primary", width="stretch")
        st.divider()
        st.subheader("运行记录")
        demos = {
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
            )
            pipeline = ContentPipeline(
                settings, mock_scenario=scenario if llm == "Mock" else "pass"
            )
        except ValidationError:
            st.error("请填写品类、Brief 和受众，选择至少一个平台，并检查本地 .env 配置。")
        except ValueError:
            st.error("真实服务配置无效。请检查 .env 中所选服务的 API Key 与模型设置。")
        else:
            return pipeline, request
    return None


def execute(slot, pipeline, *, request=None, pending=None, decision=None):
    events = saved_events(pending) if pending else []
    platforms = pending["request"]["platforms"] if pending else request.platforms
    draw_progress(slot, events, platforms, state="running")

    def notify(node, action):
        if node in STAGES or node in platforms or node == "distribute":
            events.append((node, action))
            draw_progress(slot, events, platforms, state="running")

    try:
        if pending:
            state = asyncio.run(pipeline.resume(pending["run_id"], decision, notify=notify))
        else:
            state = asyncio.run(pipeline.run(request, notify=notify))
    except Exception as exc:
        # Show a safe failure even if an SDK exception contains a response or credentials.
        draw_progress(slot, events, platforms, state="failed")
        st.error(f"运行中断（{type(exc).__name__}）。请检查本地运行环境后重试。")
        return
    record = json.loads(json_data(public_state(state)))
    st.session_state.record = record
    if state["status"] == "awaiting_human":
        st.session_state.pending_record = record
        st.session_state.pending_pipeline = pipeline
    elif pending:
        st.session_state.pop("pending_record", None)
        st.session_state.pop("pending_pipeline", None)


def human_review(record, slot):
    if record["status"] != "awaiting_human":
        return
    st.warning("自动审核已达到次数上限，等待人工处理。最近一次意见见下方「审核」页。")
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
        execute(slot, st.session_state.pending_pipeline, pending=pending, decision=decision)
        if st.session_state.record is not record:
            st.rerun()


def show_topic(record):
    topic = record.get("topic")
    if not topic:
        st.info("当前运行尚无选题。")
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


def show_script(record):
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
    timeline = []
    start = 0
    for shot in script["shots"]:
        end = start + shot["duration_seconds"]
        interval = f"{start // 60:02}:{start % 60:02}–{end // 60:02}:{end % 60:02}"
        timeline.append((shot, interval))
        start = end
    rows = "".join(
        f'<tr><th scope="row">{shot["shot_number"]:02}</th><td>{interval}</td>'
        f"<td>{shot['duration_seconds']} 秒</td><td>{escape(shot['purpose'])}</td></tr>"
        for shot, interval in timeline
    )
    duration = f"{len(timeline)} 个镜头 · {script['total_duration_seconds']} 秒"
    st.html(
        '<section class="pipeline-card">'
        '<div class="pipeline-section-heading"><h3>镜头概览</h3>'
        f"{pill(duration, 'blue')}"
        '</div><div class="pipeline-grid script-intro">'
        f"{field('开场', script['hook'])}{field('结尾', script['ending'])}</div>"
        '<table class="pipeline-table" aria-label="镜头概览">'
        '<thead><tr><th scope="col">镜头</th><th scope="col">时间轴</th>'
        '<th scope="col">时长</th><th scope="col">镜头目的</th></tr></thead>'
        f"<tbody>{rows}</tbody></table></section>"
    )
    for index, (shot, interval) in enumerate(timeline):
        label = f"镜头 {shot['shot_number']:02} · {interval} · {shot['duration_seconds']} 秒"
        with st.expander(label, expanded=index == 0):
            st.html(
                '<div class="pipeline-grid shot-detail">'
                f"{field('画面描述', shot['visual'])}{field('台词', shot['dialogue'])}"
                '</div><div class="pipeline-grid shot-meta">'
                f"{field('BGM', shot['bgm'])}{field('转场', shot['transition'])}"
                f"{field('镜头目的', shot['purpose'])}</div>"
            )


def show_reviews(record):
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
        with st.expander(label + LABELS[review["status"]][0], expanded=review is reviews[-1]):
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
            sections = []
            for key, label in (("issues", "问题"), ("suggestions", "修改建议")):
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


def seconds_label(value):
    if type(value) in (int, float) and isfinite(value) and value >= 0:
        return f"{value:.2f} 秒"
    return "未记录"


def show_metrics(record):
    calls = execution_calls(record)
    elapsed = elapsed_seconds(record)
    execution = record.get("execution") or {}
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
            f"{status_pill(record['status'])}</div>"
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
                        "平台": call.get("platform") or "未标注",
                        "尝试": metric_value(call.get("attempt")),
                        "耗时": seconds_label(call.get("elapsed_seconds")),
                        "结果": call.get("outcome") or "未记录",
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
            f"<td>{status_pill(event['action'])}</td>"
            f"<td>{metric_value(event.get('attempts'))}</td>"
            f"<td>{escape(event.get('detail') or '—')}</td>"
            f"<td>{escape(event.get('created_at') or '未记录')}</td></tr>"
            for event in events
        )
        st.html(
            '<div class="pipeline-table-wrap"><table class="pipeline-table pipeline-events">'
            '<thead><tr><th scope="col">节点</th><th scope="col">事件</th>'
            '<th scope="col">尝试</th><th scope="col">详情</th><th scope="col">时间</th>'
            f"</tr></thead><tbody>{rows}</tbody></table></div>"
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
    for error in record.get("errors", []):
        st.error(f"{error['node']} · {error['message']}（{error['attempts']} 次）")
    tabs = st.tabs(
        ["选题", "分镜", "审核", "分发", "运行指标"],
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


def main():
    st.set_page_config(page_title="内容生产控制台", layout="wide")
    st.html(ROOT / ".streamlit" / "ui.css")
    st.html(
        '<header class="pipeline-header"><h1>内容生产控制台</h1>'
        "<p>Multi-Agent Content Production Pipeline</p></header>"
    )
    launch = sidebar_controls()
    progress = st.empty()
    record = st.session_state.get("record")
    if launch:
        pipeline, request = launch
        st.session_state.pop("record", None)
        execute(progress, pipeline, request=request)
        record = st.session_state.get("record")
    if record:
        draw_progress(
            progress, saved_events(record), record["request"]["platforms"], state=record["status"]
        )
        human_review(record, progress)
        show_results(record)
    elif not launch:
        draw_progress(progress, [], DEFAULT_TASK.platforms)
        st.info("在侧栏开始创作任务，或打开一份运行记录。")


main()
