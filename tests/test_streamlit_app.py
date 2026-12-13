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
    next(widget for widget in app.number_input if widget.label == "视频时长（秒）").set_value(300)
    button(app, "开始生产").click().run()
    assert not app.exception
    assert app.session_state.record["status"] == "succeeded"
    assert any("分段大纲 · 5 段" == item.label for item in app.expander)
    assert "05:00" in html(app) and "符合目标时长" in html(app)
    assert any(item.label == "下载完整编导 ZIP" for item in app.get("download_button"))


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
    assert "Review <strong>Token 预算停机" in html(app)
    assert "Review <strong>失败" not in html(app)
    assert any("第 1 次 · 脚本 V1 · 退回修改" == item.label for item in app.expander)
    assert len([item for item in app.get("download_button") if "候选稿" in item.proto.label]) == 2
