import asyncio
import json
from io import BytesIO
from zipfile import ZipFile

from langchain_core.messages import AIMessage

from content_pipeline import runtime, workflow
from content_pipeline.cli import execute, parser
from content_pipeline.deliverables import budget_delivery_files, production_zip
from content_pipeline.mock import MockModel
from content_pipeline.models import ContentRequest
from content_pipeline.run_data import load_run, public_state
from content_pipeline.runtime import ModelReply, json_data
from content_pipeline.search import MockSearch
from content_pipeline.workflow import ContentPipeline


class CountedModel(MockModel):
    mode = "real"

    def __init__(self, meter=lambda _: 400, scenario="pass"):
        super().__init__(scenario)
        self.meter = meter
        self.roles = []

    async def ainvoke(self, role, schema, payload):
        self.roles.append(role)
        await asyncio.sleep(0)
        tokens = self.meter(role)
        message = AIMessage(
            content="",
            usage_metadata={
                "input_tokens": tokens - 50,
                "output_tokens": 50,
                "total_tokens": tokens,
            },
        )
        return ModelReply(self.output(role, payload), message, None)


def small_reservations(monkeypatch):
    monkeypatch.setattr(runtime, "estimate_input", lambda *_: 200)
    monkeypatch.setattr(runtime, "completion_limit", lambda *_: 300)


def parsed(state):
    return load_run(json_data(public_state(state)).encode())


def exported(record):
    return ZipFile(BytesIO(production_zip(budget_delivery_files(record))))


async def test_topic_preflight_before_any_request(settings):
    model = CountedModel()
    state = await ContentPipeline(
        settings.model_copy(update={"max_run_tokens": 1}), backend=model
    ).run(ContentRequest(category="科技"))
    delivery = parsed(state)["delivery"]
    assert state["status"] == "failed"
    assert delivery["reason"] == "token_preflight"
    assert delivery["node"] == "search_plan"
    assert not model.roles and not delivery["completed"]
    assert delivery["draft"] is None and delivery["reported_tokens"] is None
    with exported(parsed(state)) as archive:
        assert set(archive.namelist()) == {"delivery.md", "run.json"}


async def test_topic_retains_evidence_when_selection_cannot_start(settings, monkeypatch):
    small_reservations(monkeypatch)
    state = await ContentPipeline(
        settings.model_copy(update={"max_run_tokens": 850}), backend=CountedModel()
    ).run(ContentRequest(category="科技"))
    record = parsed(state)
    assert record["delivery"]["completed"] == ["search_plan", "search"]
    assert record["delivery"]["unfinished"][0] == "topic"
    assert record["search_bundle"]["sources"] and record["search_trace"]["queries"]
    assert record["topic"] is None


async def test_topic_reported_overrun_keeps_valid_response(settings, monkeypatch):
    small_reservations(monkeypatch)
    model = CountedModel(lambda role: 750 if role == "topic" else 400)
    state = await ContentPipeline(
        settings.model_copy(update={"max_run_tokens": 1_000}), backend=model
    ).run(ContentRequest(category="科技"))
    record = parsed(state)
    assert state["status"] == "failed" and record["topic"]
    assert model.roles == ["search_plan", "topic"]
    assert record["delivery"]["reason"] == "token_reported_over_limit"
    assert record["delivery"]["reported_tokens"] == 1150
    assert record["delivery"]["remaining_tokens"] == 0
    assert record["execution"]["budget"]["token_block"] is None


async def test_time_stop_preserves_sources_from_finished_searches(settings, monkeypatch):
    class MixedSearch(MockSearch):
        async def search(self, category, query):
            if self.calls:
                await asyncio.sleep(2)
            self.calls += 1
            return await super().search(category, query)

    monkeypatch.setattr("content_pipeline.budget.perf_counter", lambda: 10.0)
    provider = MixedSearch()
    provider.calls = 0
    state = await ContentPipeline(
        settings.model_copy(update={"max_run_seconds": 0.1}), search_provider=provider
    ).run(ContentRequest(category="科技"))
    record = parsed(state)
    assert record["delivery"]["completed"] == ["search_plan"]
    assert record["delivery"]["unfinished"][0] == "search"
    assert record["search_bundle"]["sources"]
    assert {q["status"] for q in record["search_trace"]["queries"]} == {"completed", "failed"}


async def test_distribution_retains_pass_and_one_settled_platform(settings, monkeypatch):
    small_reservations(monkeypatch)
    model = CountedModel()
    state = await ContentPipeline(
        settings.model_copy(update={"max_run_tokens": 2_400}), backend=model
    ).run(ContentRequest(category="科技"))
    record = parsed(state)
    delivery = record["delivery"]
    assert state["status"] == "failed" and record["distribution"] is None
    assert delivery["draft"] == {"revision": 1, "review_status": "APPROVED", "review_attempt": 1}
    assert delivery["unfinished"] == ["distribution"]
    assert len(delivery["completed_platforms"]) == 1
    assert len(delivery["unfinished_platforms"]) == 2
    assert model.roles.count("distribution") == 1
    with exported(record) as archive:
        assert archive.read("current/storyboard.csv").startswith(b"\xef\xbb\xbf")
        assert archive.read("current/production.xlsx").startswith(b"PK")
        assert json.loads(archive.read("current/review.json"))["script_revision"] == 1
        assert len(json.loads(archive.read("run.json"))["platform_plans"]) == 1


async def test_revision_stop_keeps_old_review_and_unreviewed_partial(settings, monkeypatch):
    small_reservations(monkeypatch)
    state = await ContentPipeline(
        settings.model_copy(update={"max_run_tokens": 4_100}),
        backend=CountedModel(scenario="reject_once"),
    ).run(ContentRequest(category="科技", duration_seconds=180))
    record = parsed(state)
    delivery = record["delivery"]
    assert delivery["draft"] == {
        "revision": 1,
        "review_status": "NOT_APPROVED",
        "review_attempt": 1,
    }
    assert delivery["partial_revision"] == 2 and delivery["completed_chapters"] == [1, 2]
    assert delivery["unfinished_chapters"] == [3]
    assert delivery["unfinished"] == ["script", "review", "distribution"]
    with exported(record) as archive:
        assert json.loads(archive.read("current/review.json"))["script_revision"] == 1
        assert json.loads(archive.read("partial/script.json"))["revision"] == 2
        assert "partial/review.json" not in archive.namelist()
        assert "candidate_NOT_APPROVED.md" in archive.namelist()


async def test_time_stop_preserves_prefix_and_exports_actual_chapters(settings, monkeypatch):
    class SlowChapter(MockModel):
        async def ainvoke(self, role, schema, payload):
            if role == "script_segment" and payload["chapter_index"] == 2:
                await asyncio.sleep(2)
            return self.output(role, payload)

    monkeypatch.setattr("content_pipeline.budget.perf_counter", lambda: 10.0)
    state = await ContentPipeline(
        settings.model_copy(update={"max_run_seconds": 0.1}), backend=SlowChapter()
    ).run(ContentRequest(category="科技", duration_seconds=180))
    record = parsed(state)
    delivery = record["delivery"]
    assert delivery["reason"] == "time_exhausted"
    assert delivery["completed_chapters"] == [1] and delivery["unfinished_chapters"] == [2, 3]
    with exported(record) as archive:
        partial = json.loads(archive.read("partial/script.json"))
        csv = archive.read("partial/storyboard.csv").decode("utf-8-sig")
        assert partial["status"] == "INCOMPLETE" and partial["target_duration_seconds"] == 180
        assert len(csv.splitlines()) == len(partial["shots"]) + 1
        assert "current/script.md" not in archive.namelist()


async def test_cli_writes_degraded_json_and_zip_without_success(monkeypatch, tmp_path, capsys):
    monkeypatch.chdir(tmp_path)
    small_reservations(monkeypatch)
    build = workflow.build_services
    monkeypatch.setattr(
        workflow, "build_services", lambda settings, **_: build(settings, backend=CountedModel())
    )
    args = parser().parse_args(
        [
            "run",
            "--category",
            "科技",
            "--llm-mode",
            "mock",
            "--search-mode",
            "mock",
            "--max-run-tokens",
            "850",
            "--platforms",
            "抖音",
            "--output",
            "test.json",
        ]
    )
    assert await execute(args) == 1
    assert "降级交付 INCOMPLETE" in capsys.readouterr().out
    record = load_run((tmp_path / "test.json").read_bytes())
    assert record["execution"]["budget"]["recommendation"]["platforms"] == 1
    assert record["delivery"]["reason"] == "token_preflight"
    with ZipFile(tmp_path / "test.incomplete.zip") as archive:
        assert json.loads(archive.read("run.json"))["delivery"] == record["delivery"]


async def test_successful_delivery_keeps_normal_contract(settings):
    state = await ContentPipeline(settings).run(ContentRequest(category="科技"))
    assert state["status"] == "succeeded"
    assert "delivery" not in parsed(state)
    assert state["distribution"].plans
