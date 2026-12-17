import csv
import json
from datetime import timedelta
from io import BytesIO, StringIO
from zipfile import ZipFile

import httpx
import pytest
from pydantic import SecretStr, ValidationError

from content_pipeline.agents import check_script_rules
from content_pipeline.config import Settings, VideoDurationError
from content_pipeline.deliverables import (
    candidate_files,
    production_files,
    production_zip,
    storyboard_rows,
)
from content_pipeline.mock import MockModel
from content_pipeline.models import (
    ContentRequest,
    SearchBundle,
    SearchIntent,
    Source,
    utc_now,
)
from content_pipeline.retrieval import rank_sources
from content_pipeline.run_data import load_run, public_state
from content_pipeline.runtime import json_data
from content_pipeline.search import TavilySearch
from content_pipeline.source_policy import SourceKind, default_source_policy
from content_pipeline.workflow import ContentPipeline


@pytest.mark.parametrize(
    "category,url,kind,intent,api_topic",
    [
        (
            "科技",
            "https://openai.com/news/release",
            "official_announcement",
            "announcement",
            "news",
        ),
        (
            "数码产品",
            "https://aws.amazon.com/what-is/item",
            "technical_docs",
            "technical_docs",
            "general",
        ),
        ("美食", "https://www.xiachufang.com/recipe/123/", "recipe", "recipe", "general"),
        ("旅游", "https://japan.travel/en/a", "destination_guide", "itinerary", "general"),
        ("教育", "https://ocw.mit.edu/courses/math", "education_institution", "concept", "general"),
    ],
)
async def test_category_search_routing_ranking_and_bundle_validation(
    settings, category, url, kind, intent, api_topic
):
    requests = []

    def respond(request):
        requests.append(json.loads(request.content))
        return httpx.Response(
            200,
            json={
                "results": [
                    {
                        "title": f"{category}演示",
                        "url": url,
                        "content": f"{category}权威参考和可复现的过程",
                        "published_date": (utc_now() - timedelta(days=40)).isoformat(),
                        "score": 0.92,
                    },
                ]
            },
        )

    search = TavilySearch(
        settings.model_copy(update={"tavily_api_key": SecretStr("fixture-only")}),
        transport=httpx.MockTransport(respond),
    )
    plan = SearchIntent(kind=intent, query=f"{category}演示资料", reason="第一手资料")
    result = await search.search(category, plan.query, kind=plan.kind)
    request = ContentRequest(category=category, brief="演示最近一周整理的资料")
    selected, ranked, _ = rank_sources([(plan, result)], request, 2, settings.source_policy)
    assert requests[0]["topic"] == api_topic
    assert ranked[0].source_type == selected.sources[0].source_type == kind
    assert kind in selected.allowed_source_types
    if category in {"科技", "数码产品"}:
        assert selected.news_anchor_source_ids == []
    else:
        assert selected.news_anchor_source_ids is None
        assert "time_range" not in requests[0]
    tampered = selected.model_dump()
    tampered["sources"][0]["source_type"] = "mock"
    with pytest.raises(ValidationError, match="白名单"):
        SearchBundle.model_validate(tampered)


async def test_custom_source_catalog_and_intents_flow_into_fact_review(settings):
    policy = default_source_policy().model_dump()
    policy["kinds"]["museum"] = SourceKind(
        label="博物馆档案", weight=0.95, domains=("museum.example",)
    ).model_dump()
    policy["categories"]["艺术"] = {
        "allowed_sources": ["museum"],
        "intents": {
            "collection": {"label": "馆藏"},
            "history": {"label": "历史"},
            "practice": {"label": "技法"},
        },
    }
    settings = Settings(_env_file=None, source_policy=policy, retry_delay_seconds=0)

    class GallerySearch:
        async def search(self, category, query):
            return SearchBundle(
                query=query,
                mode="real",
                provider="fixture",
                sources=[
                    Source(
                        source_id="1",
                        title="艺术参考",
                        url="https://museum.example/paint",
                        snippet="馆藏档案标明画作年代",
                        provider_score=0.95,
                        is_mock=False,
                    ),
                    Source(
                        source_id="2",
                        title="科技参考",
                        url="https://openai.com/news/release",
                        snippet="科技演示案例",
                        provider_score=0.98,
                        is_mock=False,
                    ),
                ],
            )

    class InspectModel(MockModel):
        async def ainvoke(self, role, schema, payload):
            if role == "review":
                assert payload["source_types"] == ("museum",)
                assert [evidence["source_type"] for evidence in payload["evidence"]] == ["museum"]
            return self.output(role, payload)

    state = await ContentPipeline(
        settings, backend=InspectModel(), search_provider=GallerySearch()
    ).run(ContentRequest(category="艺术", platforms=["Bilibili"]))
    assert state["status"] == "succeeded"
    assert [intent.kind for intent in state["search_plan"].intents] == [
        "collection",
        "history",
        "practice",
    ]
    assert state["search_trace"].queries[0].label == "馆藏"
    assert state["search_trace"].duplicates == 4
    assert state["search_trace"].ranking[-1].selected_source_id is None
    assert "白名单" in state["search_trace"].ranking[-1].reason
    original = state["topic"].search.sources[0]
    original.source_type = "technical_docs"
    assert any(
        "白名单" in issue for issue in check_script_rules(state["script"], state["topic"], settings)
    )


async def test_invalid_intent_retries_before_search(settings):
    class InvalidKind(MockModel):
        async def ainvoke(self, role, schema, payload):
            result = self.output(role, payload)
            if role == "search_plan" and not payload.get("validation_feedback"):
                result["intents"][0]["kind"] = "technical_docs"
            return result

    state = await ContentPipeline(settings, backend=InvalidKind()).run(
        ContentRequest(category="美食")
    )
    assert state["status"] == "succeeded"
    assert state["execution"]["budget"]["search_calls"] == 3
    assert [call["outcome"] for call in state["execution"]["calls"][:2]] == ["schema_error", "ok"]


@pytest.mark.parametrize(
    "target,chapter_count",
    [(15, 0), (60, 0), (90, 0), (120, 2), (180, 3), (300, 5), (600, 10), (900, 15), (1800, 30)],
)
async def test_duration_and_segment_generation(target, chapter_count, settings):
    state = await ContentPipeline(settings).run(
        ContentRequest(category="旅行", duration_seconds=target)
    )
    assert state["status"] == "succeeded"
    script = state["script"]
    assert script.target_duration_seconds == script.total_duration_seconds == target
    assert len(script.chapters) == chapter_count
    plan = state["execution"]["budget"]["recommendation"]
    assert plan["estimated_chapters"] == chapter_count
    assert plan["estimated_outline_batches"] == (chapter_count + 7) // 8
    assert "delivery" not in state
    assert [s.shot_number for s in script.shots] == list(range(1, len(script.shots) + 1))
    steps = [c["task"] for c in state["execution"]["calls"] if c["agent"] == "script"]
    assert steps == (
        (["script_outline"] * ((chapter_count + 7) // 8) + ["script_segment"] * chapter_count)
        if chapter_count
        else ["script"]
    )
    intervals = storyboard_rows(script)
    assert intervals[-1]["end"] == target
    assert all(a["end"] == b["start"] for a, b in zip(intervals[:-1], intervals[1:], strict=True))
    if chapter_count:
        assert sum(chapter.planned_seconds for chapter in script.chapters) == target
        assert len({chapter.planned_seconds for chapter in script.chapters}) > 1
        assert all(
            script.chapters[index - 1].exit_context in script.shots[chapter.first_shot - 1].visual
            for index, chapter in enumerate(script.chapters)
            if index
        )
    record = load_run(json_data(public_state(state)).encode())
    files = production_files(record, script)
    rows = list(csv.DictReader(StringIO(files["storyboard.csv"].decode("utf-8-sig"))))
    assert len(rows) == len(script.shots)
    assert rows[-1]["结束时间"] == f"{target // 60:02}:{target % 60:02}"
    with ZipFile(BytesIO(files["production.xlsx"])) as workbook:
        assert (
            f"{target // 60:02}:{target % 60:02}" in workbook.read("xl/sharedStrings.xml").decode()
        )
    if target == 1800:
        with ZipFile(BytesIO(production_zip(files))) as bundle:
            assert {"storyboard.csv", "production.xlsx", "materials.csv"} <= set(bundle.namelist())
            assert (
                len(
                    list(csv.DictReader(StringIO(bundle.read("materials.csv").decode("utf-8-sig"))))
                )
                == len(rows) + 1
            )


async def test_duration_limit_applies_before_workflow_and_can_be_reconfigured(settings):
    task = ContentRequest(category="教育", duration_seconds=1801, platforms=["Bilibili"])
    with pytest.raises(VideoDurationError, match="15–1800 秒"):
        await ContentPipeline(settings).run(task)
    configured = settings.model_copy(update={"max_video_seconds": 2000})
    state = await ContentPipeline(configured).run(task)
    assert state["status"] == "succeeded"
    assert state["script"].total_duration_seconds == 1801
    with pytest.raises(VideoDurationError, match="15–600 秒"):
        await ContentPipeline(settings.model_copy(update={"max_video_seconds": 600})).run(task)


@pytest.mark.parametrize("final_status", ["succeeded", "awaiting_human"])
async def test_superlong_review_covers_all_shots_and_revises_only_affected_chapter(
    settings, final_status
):
    class WindowBackend(MockModel):
        async def ainvoke(self, role, schema, payload):
            output = self.output(role, payload)
            if role == "review_long":
                script = payload["script"]
                if payload["review_scope"] == "global_consistency":
                    assert "shots" not in script and len(script["chapters"]) == 15
                    global_checks.append(script["revision"])
                else:
                    assert sum(shot["duration_seconds"] for shot in script["shots"]) <= 180
                    visited.setdefault(script["revision"], []).extend(
                        shot["shot_number"] for shot in script["shots"]
                    )
                    if any(shot["shot_number"] == 2 for shot in script["shots"]) and (
                        script["revision"] == 1 or final_status == "awaiting_human"
                    ):
                        issue = "镜头2中的学习效果必须明确限定为演示"
                        output["issues"] = [issue]
                        output["critical_issues"] = [issue]
                        output["issue_locations"] = [
                            {"issue_number": 1, "scope": "local", "shot_numbers": [2]}
                        ]
                        next(d for d in output["dimensions"] if d["dimension"] == "facts_safety")[
                            "score"
                        ] = 2
            if role == "distribution":
                assert "shots" not in payload["approved_script"]
                assert len(payload["approved_script"]["chapters"]) == 15
            return output

    visited, global_checks = {}, []
    configured = settings.model_copy(update={"max_review_attempts": 2})
    pipeline = ContentPipeline(configured, backend=WindowBackend())
    state = await pipeline.run(
        ContentRequest(category="教育", duration_seconds=900, platforms=["Bilibili"])
    )
    assert state["status"] == final_status and global_checks == [1, 2]
    original, revised = state["scripts"]
    for version in state["scripts"]:
        assert visited[version.revision] == list(range(1, len(version.shots) + 1))
    for old, new in zip(original.chapters[1:], revised.chapters[1:], strict=True):
        assert (
            original.shots[old.first_shot - 1 : old.last_shot]
            == revised.shots[new.first_shot - 1 : new.last_shot]
        )
    assert sum(c["task"] == "script_segment" for c in state["execution"]["calls"]) == 16
    assert state["reviews"][0].critical_issues
    assert (
        next(d.score for d in state["reviews"][0].dimensions if d.dimension == "facts_safety") == 2
    )
    if final_status == "awaiting_human":
        assert state["distribution"] is None
        record = load_run(json_data(public_state(state)).encode())
        assert "candidate_NOT_APPROVED.md" in candidate_files(record)


async def test_long_revision_uses_only_corresponding_shots_and_retries_bad_segment(settings):
    class Segments(MockModel):
        bad_timing_sent = False

        def __init__(self):
            super().__init__("reject_once")
            self.revision_segments = []

        async def ainvoke(self, role, schema, payload):
            if role == "script_segment_timing":
                assert "previous_shots" not in payload and "evidence" not in payload
                shot = payload["shots"][0]
                return {
                    "duration_updates": [
                        {
                            "local_index": 1,
                            "duration_seconds": shot["duration_seconds"] + 1,
                        }
                    ]
                }
            output = self.output(role, payload)
            if role == "script_segment":
                assert "previous_script" not in payload
                if payload.get("review_feedback"):
                    self.revision_segments.append(payload)
                elif payload["chapter_index"] == 2 and not self.bad_timing_sent:
                    self.bad_timing_sent = True
                    output["shots"][0]["duration_seconds"] -= 1
            return output

    backend = Segments()
    state = await ContentPipeline(settings, backend=backend).run(
        ContentRequest(category="教育", duration_seconds=180)
    )
    assert state["status"] == "succeeded"
    assert [review.status for review in state["reviews"]] == ["REJECT", "PASS"]
    assert state["revision_tasks"][0].result_revision == 2
    assert len(backend.revision_segments) == 3
    for payload, chapter in zip(
        backend.revision_segments, state["scripts"][0].chapters, strict=True
    ):
        assert [shot["shot_number"] for shot in payload["previous_shots"]] == list(
            range(chapter.first_shot, chapter.last_shot + 1)
        )
    assert any(
        c["task"] == "script_segment" and c["outcome"] == "schema_error"
        for c in state["execution"]["calls"]
    )


@pytest.mark.parametrize("scope,rerun", [("local", [3]), ("global", [1, 2, 3])])
async def test_long_revision_preserves_good_chapters_and_limits_evidence(settings, scope, rerun):
    class LocatedReview(MockModel):
        async def ainvoke(self, role, schema, payload):
            output = self.output(role, payload)
            if role == "review_long" and payload["script"]["revision"] == 1:
                output["issues"] = ["镜头15的口播需精简"]
                output["issue_locations"] = [
                    {"issue_number": 1, "scope": scope, "shot_numbers": [15]}
                ]
                output["suggestions"] = ["（可选）改善第一段画面"]
            if role in {"script_outline", "script_segment", "review_long"}:
                assert all(len(s["excerpt"]) <= 1600 for s in payload["evidence"])
            if role == "script_segment":
                assert "core_idea" not in payload["topic"]
                assert all(len(s["excerpt"]) <= 750 for s in payload["evidence"])
                if payload.get("review_feedback"):
                    revised.append(payload["chapter_index"])
                    if scope == "local":
                        assert payload["review_feedback"] == {"issues": ["镜头15的口播需精简"]}
            return output

    revised = []
    state = await ContentPipeline(settings, backend=LocatedReview()).run(
        ContentRequest(category="教育", duration_seconds=180)
    )
    assert state["status"] == "succeeded"
    assert revised == rerun
    assert [r.status for r in state["reviews"]] == ["REJECT", "PASS"]
    first, second = state["scripts"]
    if scope == "local":
        end = first.chapters[1].last_shot
        assert first.shots[:end] == second.shots[:end]
        assert first.chapters[:2] == second.chapters[:2]
        assert first.shots[end:] != second.shots[end:]
    assert second.total_duration_seconds == 180
    tasks = [c["task"] for c in state["execution"]["calls"]]
    assert tasks.count("script_outline") == (1 if scope == "local" else 2)


async def test_shot_count_and_maximum_do_not_define_total(settings):
    class SingleLongShot(MockModel):
        async def ainvoke(self, role, schema, payload):
            result = self.output(role, payload)
            if role == "script":
                result["shots"] = [dict(result["shots"][0], duration_seconds=90)]
            return result

    state = await ContentPipeline(settings, backend=SingleLongShot()).run(
        ContentRequest(category="美食", duration_seconds=90)
    )
    assert state["status"] == "succeeded"
    assert state["script"].total_duration_seconds == 90
    assert len(state["script"].shots) == 1
    draft = state["script"].model_dump()
    draft["shots"] = [
        dict(draft["shots"][0], shot_number=index + 1, duration_seconds=2) for index in range(45)
    ]
    many = type(state["script"]).model_validate(draft)
    assert many.total_duration_seconds == 90 and len(many.shots) == 45
    draft["target_duration_seconds"] = 89
    with pytest.raises(ValidationError, match="目标时长"):
        type(state["script"]).model_validate(draft)
