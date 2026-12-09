import csv
import json
from io import BytesIO, StringIO
from xml.etree import ElementTree
from zipfile import ZipFile

from content_pipeline.deliverables import candidate_files, production_files, production_zip
from content_pipeline.models import ContentRequest
from content_pipeline.run_data import load_run, public_state
from content_pipeline.runtime import json_data
from content_pipeline.workflow import ContentPipeline


async def test_production_exports_follow_shot_lengths_and_keep_materials_pending(settings):
    state = await ContentPipeline(settings).run(
        ContentRequest(category="科技", duration_seconds=62)
    )
    script = state["script"]
    record = load_run(json_data(public_state(state)).encode())
    files = production_files(record, script)

    storyboard = files["storyboard.csv"]
    assert storyboard.startswith(b"\xef\xbb\xbf")
    rows = list(csv.DictReader(StringIO(storyboard.decode("utf-8-sig"))))
    assert rows[0]["开始时间"] == "00:00"
    assert rows[0]["结束时间"] == rows[1]["开始时间"] == "00:09"
    assert rows[-1]["结束时间"] == "01:02"
    assert sum(int(row["镜头时长（秒）"]) for row in rows) == 62
    assert len({int(row["镜头时长（秒）"]) for row in rows}) > 1
    assert all(row["台词"] and row["BGM"] and row["转场"] for row in rows)

    assets = list(csv.DictReader(StringIO(files["materials.csv"].decode("utf-8-sig"))))
    assert len(assets) == len(rows) + 1
    assert {row["准备状态"] for row in assets} == {"待准备"}
    assert all(row["对应镜头"] and row["授权"] and row["事实核验"] for row in assets)
    with ZipFile(BytesIO(files["production.xlsx"])) as workbook:
        ns = {"s": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
        xml = ElementTree.fromstring(workbook.read("xl/workbook.xml"))
        assert [node.attrib["name"] for node in xml.findall("s:sheets/s:sheet", ns)] == [
            "分镜",
            "素材清单",
        ]
        assert "APPROVED" in workbook.read("xl/sharedStrings.xml").decode()
    with ZipFile(BytesIO(production_zip(files))) as bundle:
        assert set(bundle.namelist()) == set(files)
        assert json.loads(bundle.read("run.json"))["run_id"] == state["run_id"]


async def test_aborted_candidate_exports_are_labelled_and_join_actual_review(settings):
    pipeline = ContentPipeline(settings, mock_scenario="always_reject")
    initial = await pipeline.run(ContentRequest(category="科技"))
    state = await pipeline.resume(initial["run_id"], {"action": "abort", "reviewer": "QA"})

    record = load_run(json_data(public_state(state)).encode())
    files = candidate_files(record)
    exported = json.loads(files["candidate_NOT_APPROVED.json"])
    assert exported["status"] == "NOT_APPROVED"
    assert exported["script_revision"] == exported["script"]["revision"]
    assert exported["review_attempt"] == exported["review"]["attempt"]
    assert exported["unresolved_risks"] and exported["review"]["suggestions"]
    markdown = files["candidate_NOT_APPROVED.md"].decode()
    assert "NOT_APPROVED" in markdown and "未解决风险" in markdown and "六维评分" in markdown
