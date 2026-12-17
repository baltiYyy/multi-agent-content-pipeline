import json
from pathlib import Path

import pytest
from langchain_core.messages import AIMessage

from content_pipeline import workflow
from content_pipeline.mock import MockModel
from content_pipeline.models import ContentRequest
from content_pipeline.run_data import public_state
from content_pipeline.runtime import ModelReply, json_data
from content_pipeline.workflow import ContentPipeline

AppTest = pytest.importorskip("streamlit.testing.v1").AppTest
ROOT = Path(__file__).resolve().parents[1]


def button(app, label):
    return next(widget for widget in app.button if widget.label == label)


def selectbox(app, label):
    return next(widget for widget in app.selectbox if widget.label == label)


def html(app):
    return "\n".join(element.proto.body for element in app.get("html"))


def test_mock_review_rollback_and_script_versions(monkeypatch):
    monkeypatch.setenv("MAX_REVIEW_ATTEMPTS", "3")
    app = AppTest.from_file(str(ROOT / "streamlit_app.py"), default_timeout=20).run()
    budget = next(widget for widget in app.number_input if widget.label == "Run Token 上限")
    budget.set_value(28_000)
    next(widget for widget in app.number_input if "时长上限" in widget.label).set_value(90.0)
    next(widget for widget in app.number_input if "搜索次数上限" in widget.label).set_value(6)
    selectbox(app, "审核场景").select("reject_once")
    button(app, "开始生产").click().run()
    assert not app.exception
    assert app.session_state.record["status"] == "succeeded"
    usage = app.session_state.record["execution"]["budget"]
    assert (usage["max_tokens"], usage["max_seconds"], usage["max_search_calls"]) == (28_000, 90, 6)
    page = html(app)
    steps = ("Review <strong>退回", "Script <strong>已修改", "Review <strong>通过")
    positions = [page.index(step) for step in steps]
    assert positions == sorted(positions)
    assert 'aria-label="镜头概览"' in page
    assert "Mock 模拟" in page
    assert "按时长比例排列的镜头" in page and "符合目标时长" in page
    assert any("Top-N 排序" in item.label for item in app.expander)
    assert any(item.label == "协作 Memory" for item in app.tabs)
    assert any(item.label == "下载完整编导 ZIP" for item in app.get("download_button"))
    assert any(item.label == "审核次数" and item.value == "2 次" for item in app.metric)
    assert any(item.label == "已报告 Token" and item.value == "未记录" for item in app.metric)
    assert selectbox(app, "脚本版本").value == 2
    selectbox(app, "脚本版本").select(1).run()
    assert not app.exception
    assert selectbox(app, "脚本版本").value == 1
    assert sum(expander.label.startswith("镜头 ") for expander in app.expander) == 6


def test_long_video_shows_chapters_and_proportional_timeline():
    app = AppTest.from_file(str(ROOT / "streamlit_app.py"), default_timeout=20).run()
    next(widget for widget in app.number_input if widget.label == "视频时长（秒）").set_value(
        300
    ).run()
    assert any("162,500 Token / 485 秒" in item.value for item in app.caption)
    button(app, "开始生产").click().run()
    assert not app.exception
    assert app.session_state.record["status"] == "succeeded"
    budget = app.session_state.record["execution"]["budget"]
    assert (budget["max_tokens"], budget["max_seconds"]) == (162_500, 485)
    assert any("分段大纲 · 5 段" == item.label for item in app.expander)
    assert "符合目标时长" in html(app)
    selectbox(app, "查看章节").select(4).run()
    assert "05:00" in html(app)
    assert any(item.label == "下载完整编导 ZIP" for item in app.get("download_button"))


def test_1800_second_console_shows_budget_and_groups_storyboard(monkeypatch):
    monkeypatch.setenv("MAX_VIDEO_SECONDS", "1800")
    app = AppTest.from_file(str(ROOT / "streamlit_app.py"), default_timeout=20).run()
    duration = next(widget for widget in app.number_input if widget.label == "视频时长（秒）")
    assert duration.proto.max == 1800
    duration.set_value(1800).run()
    assert any("859,500 Token / 1994 秒" in item.value for item in app.caption)
    next(widget for widget in app.number_input if widget.label == "Run Token 上限").set_value(
        800000
    ).run()
    assert any("800,000 Token / 1994 秒" in item.value for item in app.caption)
    button(app, "开始生产").click().run()
    assert not app.exception
    budget = app.session_state.record["execution"]["budget"]
    assert (budget["max_tokens"], budget["max_seconds"]) == (800_000, 1994)
    selectbox(app, "查看章节").select(29).run()
    assert not app.exception and "30:00" in html(app)
    assert sum(item.label.startswith("镜头 ") for item in app.expander) < 15


def test_waiting_human_and_actual_resume(monkeypatch):
    monkeypatch.setenv("ON_REVIEW_LIMIT", "human")
    monkeypatch.setenv("MAX_REVIEW_ATTEMPTS", "1")
    monkeypatch.setenv("MAX_HUMAN_REVISIONS", "0")
    app = AppTest.from_file(str(ROOT / "streamlit_app.py"), default_timeout=20).run()
    selectbox(app, "审核场景").select("always_reject")
    button(app, "开始生产").click().run()
    assert not app.exception
    assert app.session_state.record["status"] == "awaiting_human"
    assert "审核回退记录" not in html(app)
    assert any("退回修改" in expander.label for expander in app.expander)
    assert any("等待人工处理" in item.value for item in app.warning)
    next(widget for widget in app.text_input if widget.label == "审核人").set_value("演示审核人")
    next(widget for widget in app.text_area if widget.label.startswith("审核意见")).set_value(
        "补充演示"
    )
    button(app, "提交人工决定").click().run()
    assert not app.exception
    assert app.session_state.record["status"] == "failed"
    assert any("已达到人工追加修改轮数上限" in item.value for item in app.error)
    assert app.session_state.record["human_decisions"][0]["feedback"] == "补充演示"
    assert any("NOT_APPROVED" in item.value for item in app.warning)
    assert len([item for item in app.get("download_button") if "候选稿" in item.proto.label]) == 2


def test_review_controls_and_stagnation_reason(monkeypatch):
    class PersistentIssue(MockModel):
        def output(self, role, payload):
            result = super().output(role, payload)
            if role in {"review", "review_long"}:
                result["issues"] = ["关键测试数据缺少来源"]
                result["critical_issues"] = result["issues"]
            return result

    build = workflow.build_services
    monkeypatch.setattr(
        workflow, "build_services", lambda settings, **_: build(settings, backend=PersistentIssue())
    )
    monkeypatch.setenv("ON_REVIEW_LIMIT", "human")
    monkeypatch.setenv("MAX_REVIEW_ATTEMPTS", "1")
    monkeypatch.setenv("REVIEW_BUDGET_FORMULA", "{}")
    app = AppTest.from_file(str(ROOT / "streamlit_app.py"), default_timeout=20).run()
    next(widget for widget in app.number_input if widget.label == "视频时长（秒）").set_value(180)
    next(widget for widget in app.number_input if widget.label == "自动审核次数上限").set_value(4)
    button(app, "开始生产").click().run()
    assert not app.exception
    assert app.session_state.record["status"] == "awaiting_human"
    assert any("每轮推荐 6 次 · 本次采用 4 次" in item.value for item in app.caption)
    assert any("当前审核轮已用 2 / 4 次 · 剩余 2 次" in item.value for item in app.caption)
    assert any("已完成内容修订 1 次 · 结构化输出重试 0 次" in c.value for c in app.caption)
    assert any("等待人工处理 · 审核未收敛" in item.value for item in app.warning)
    assert any("阻断 1" in item.value for item in app.caption)
    assert any("Critical · 1" in item.value for item in app.markdown)
    assert any("ISSUE-001 · OPEN" in item.value for item in app.text)
    assert len([item for item in app.get("download_button") if "候选稿" in item.proto.label]) == 2


async def test_open_historical_run_and_render_legacy_usage(settings, monkeypatch, tmp_path):
    state = await ContentPipeline(settings).run(ContentRequest(category="科技"))
    record = public_state(state)
    record = json.loads(json_data(record))
    event = next(item for item in record["events"] if item["node"] == "topic.search")
    event.pop("attempts")
    event.pop("created_at")
    del record["execution"]["calls"]
    record["execution"].update(
        llm_mode="real",
        requested_model="test-archived-model",
        model_completions=[
            {
                "model": "test-archived-model",
                "token_usage": {"prompt_tokens": 120, "completion_tokens": 30, "total_tokens": 150},
            }
        ],
    )
    record["execution"].pop("budget")
    # Place the fixture beside a temporary copy of the real Streamlit entry point.
    runner = tmp_path / "streamlit_app.py"
    runner.write_bytes((ROOT / "streamlit_app.py").read_bytes())
    (tmp_path / ".streamlit").mkdir()
    (tmp_path / ".streamlit" / "ui.css").write_bytes((ROOT / ".streamlit" / "ui.css").read_bytes())
    (tmp_path / "runs").mkdir()
    (tmp_path / "runs" / "real_run.json").write_text(json.dumps(record), encoding="utf-8")
    monkeypatch.setenv("LLM_MODE", "mock")
    app = AppTest.from_file(str(runner), default_timeout=20).run()
    selectbox(app, "本地示例").select("原始真实运行").run()
    button(app, "打开示例").click().run()
    assert not app.exception
    assert app.session_state.record["run_id"] == record["run_id"]
    assert any(item.label == "已报告 Token" and item.value == "150" for item in app.metric)
    assert any(item.label == "输入 Token" and item.value == "120" for item in app.metric)
    event_row = html(app).split('<th scope="row">topic.search</th>', 1)[1].split("</tr>", 1)[0]
    assert event_row.count("<td>未记录</td>") == 2


def test_schema_error_shows_retry_fields_and_keeps_candidate(monkeypatch):
    class RejectThenInvalid(MockModel):
        async def ainvoke(self, role, schema, payload):
            output = self.output(role, payload)
            if role == "script_segment" and payload.get("review_feedback"):
                output.pop("exit_context")
            return output

    build = workflow.build_services
    monkeypatch.setattr(
        workflow,
        "build_services",
        lambda settings, **_: build(settings, backend=RejectThenInvalid("reject_once")),
    )
    app = AppTest.from_file(str(ROOT / "streamlit_app.py"), default_timeout=20).run()
    next(widget for widget in app.number_input if widget.label == "视频时长（秒）").set_value(120)
    button(app, "开始生产").click().run()
    assert not app.exception
    assert any("已完成脚本版本 · V1" in item.value for item in app.caption)
    assert any("3 次" in item.value and "script_segment" in item.value for item in app.error)
    matches = [item.value for item in app.dataframe if "失败字段" in item.value.columns]
    assert len(matches) == 1
    assert matches[0]["失败字段"].tolist() == ["exit_context"] * 3
    assert matches[0]["校验原因"].tolist() == ["缺少必填字段"] * 3
    assert len([item for item in app.get("download_button") if "候选稿" in item.proto.label]) == 2
    assert any(item.label == "下载降级交付 ZIP" for item in app.get("download_button"))


def test_output_truncation_keeps_third_draft_and_review_downloads(monkeypatch):
    class TruncatedThirdReview(MockModel):
        async def ainvoke(self, role, schema, payload):
            if role == "review" and payload["script"]["revision"] == 3:
                # The raw adapter return can also expose finish_reason without the SDK exception.
                return ModelReply(
                    None,
                    AIMessage(
                        content='{"dimensions":[',
                        response_metadata={"finish_reason": "length"},
                    ),
                    None,
                )
            return self.output(role, payload)

    build = workflow.build_services
    monkeypatch.setattr(
        workflow,
        "build_services",
        lambda settings, **_: build(settings, backend=TruncatedThirdReview("always_reject")),
    )
    monkeypatch.setenv("MAX_REVIEW_ATTEMPTS", "5")
    monkeypatch.setenv("MAX_MODEL_ATTEMPTS", "2")
    app = AppTest.from_file(str(ROOT / "streamlit_app.py"), default_timeout=20).run()
    button(app, "开始生产").click().run()
    assert not app.exception
    record = app.session_state.record
    assert record["status"] == "failed"
    assert record["delivery"]["reason"] == "output_truncated"
    assert record["delivery"]["draft"]["revision"] == 3
    assert record["delivery"]["draft"]["review_status"] == "UNREVIEWED"
    assert [row["script_revision"] for row in record["reviews"]] == [1, 2]
    assert len(record["scripts"]) == 3 and record["best_candidate"]
    checks = [
        row for row in record["execution"]["calls"] if row["outcome"] == "output_truncated_error"
    ]
    assert [row["attempt"] for row in checks] == [1, 2]
    assert any(item.label == "下载降级交付 ZIP" for item in app.get("download_button"))
    assert len([item for item in app.get("download_button") if "候选稿" in item.label]) == 2


def test_review_budget_stop_has_a_distinct_label(monkeypatch):
    class BudgetFixture(MockModel):
        mode = "real"

        async def ainvoke(self, role, schema, payload):
            count = 8_000 if role == "script" else 500
            raw = AIMessage(
                content="",
                usage_metadata={
                    "input_tokens": count - 50,
                    "output_tokens": 50,
                    "total_tokens": count,
                },
            )
            return ModelReply(self.output(role, payload), raw, None)

    build = workflow.build_services
    monkeypatch.setattr(
        workflow,
        "build_services",
        lambda settings, **_: build(settings, backend=BudgetFixture("reject_once")),
    )
    app = AppTest.from_file(str(ROOT / "streamlit_app.py"), default_timeout=20).run()
    next(widget for widget in app.number_input if widget.label == "Run Token 上限").set_value(
        20_000
    )
    button(app, "开始生产").click().run()
    assert not app.exception
    assert app.session_state.record["execution"]["budget"]["termination_node"] == "review"
    assert any("资源预算终止 · review" in item.value for item in app.warning)
    assert any("Token 预检未通过，请求未发送" in item.value for item in app.text)
    assert any("V2 · 未完成审核" in item.value for item in app.text)
    assert any(item.label == "下载降级交付 ZIP" for item in app.get("download_button"))
    assert "Review <strong>Token 预算停机" in html(app)
    assert "Review <strong>失败" not in html(app)
    assert any("第 1 次 · 脚本 V1 · 退回修改" == item.label for item in app.expander)
    assert len([item for item in app.get("download_button") if "候选稿" in item.proto.label]) == 2
