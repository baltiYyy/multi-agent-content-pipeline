"""Compiler for storyboard hand-offs. Only the script and its review are used."""

import csv
import re
from html import escape
from io import BytesIO, StringIO
from zipfile import ZIP_DEFLATED, ZipFile

import xlsxwriter

from .budget_delivery import APPROVAL_LABELS, STAGE_LABELS, STOP_LABELS, draft_delivery
from .models import (
    BudgetDelivery,
    ContentRequest,
    PartialScript,
    RejectedCandidate,
    ReviewResult,
    ScriptResult,
)
from .runtime import json_data

STORYBOARD_COLUMNS = {
    "shot": "镜头号",
    "start": "开始时间",
    "end": "结束时间",
    "seconds": "镜头时长（秒）",
    "visual": "画面描述",
    "dialogue": "台词",
    "bgm": "BGM",
    "transition": "转场",
    "purpose": "镜头目的",
}
ASSET_COLUMNS = {
    "name": "素材名称",
    "type": "素材类型",
    "shots": "对应镜头",
    "description": "内容说明",
    "preparation": "获取或制作建议",
    "license": "授权",
    "verification": "事实核验",
    "status": "准备状态",
}
_ASSET_RULES = (
    (r"录屏|截图|屏幕|软件界面|手机界面|对话界面", "录屏", "录制自有或获准的界面，遮挡敏感信息"),
    (r"动画|动效|曲线图|示意图|流程图", "动画", "按分镜制作示意画面，标注示意范围"),
    (r"海报|配图|照片|图片|档案", "图片", "使用自绘、自摄或许可明确的图片"),
)


def storyboard_rows(script: ScriptResult | PartialScript) -> list[dict]:
    rows = []
    start = 0
    for shot in script.shots:
        end = start + shot.duration_seconds
        rows.append(
            {
                "shot": shot.shot_number,
                "start": start,
                "end": end,
                "seconds": shot.duration_seconds,
                "visual": shot.visual,
                "dialogue": shot.dialogue,
                "bgm": shot.bgm,
                "transition": shot.transition,
                "purpose": shot.purpose,
            }
        )
        start = end
    return rows


def timecode(seconds: int) -> str:
    return f"{seconds // 60:02}:{seconds % 60:02}"


def material_rows(script: ScriptResult | PartialScript) -> list[dict]:
    rows, tracks = [], {}
    for shot in script.shots:
        kind, preparation = next(
            (
                (kind, advice)
                for pattern, kind, advice in _ASSET_RULES
                if re.search(pattern, shot.visual)
            ),
            ("实拍", "按镜头清单自行拍摄，核对人物及场地授权"),
        )
        rows.append(
            {
                "name": f"镜头 {shot.shot_number:02d} 画面素材",
                "type": kind,
                "shots": str(shot.shot_number),
                "description": shot.visual,
                "preparation": preparation,
                "license": "发布前确认第三方素材或肖像授权",
                "verification": "对照脚本出处核验"
                if script.factual_source_ids
                else "按画面内容核验",
                "status": "待准备",
            }
        )
        if not re.fullmatch(r"无(?:配乐|BGM)?|静音|none", shot.bgm.strip(), re.I):
            tracks.setdefault(shot.bgm, []).append(shot.shot_number)
    for bgm, shots in tracks.items():
        rows.append(
            {
                "name": "背景音乐",
                "type": "音频",
                "shots": "、".join(map(str, shots)),
                "description": bgm,
                "preparation": "从自有或可商用曲库选取，确认人声电平",
                "license": "核对音乐使用许可",
                "verification": "无事实内容",
                "status": "待准备",
            }
        )
    return rows


def _csv(columns: dict, rows: list[dict]) -> bytes:
    stream = StringIO(newline="")
    writer = csv.writer(stream)
    writer.writerow(columns.values())
    for row in rows:
        writer.writerow(
            [
                "'" + value
                if isinstance(value, str) and value.lstrip().startswith(("=", "+", "-", "@"))
                else value
                for value in (row[key] for key in columns)
            ]
        )
    return stream.getvalue().encode("utf-8-sig")


def _workbook(tables, notice: str) -> bytes:
    stream = BytesIO()
    options = {"in_memory": True, "strings_to_formulas": False, "strings_to_urls": False}
    with xlsxwriter.Workbook(stream, options) as book:
        heading = book.add_format({"bold": True, "font_color": "#FFFFFF", "bg_color": "#155E59"})
        text = book.add_format({"text_wrap": True, "valign": "top"})
        for name, columns, rows, widths in tables:
            sheet = book.add_worksheet(name)
            sheet.merge_range(0, 0, 0, len(columns) - 1, notice, heading)
            sheet.set_row(0, 27)
            sheet.write_row(1, 0, list(columns.values()), heading)
            sheet.freeze_panes(2, 0)
            sheet.hide_gridlines(2)
            for col, width in enumerate(widths):
                sheet.set_column(col, col, width, text)
            for index, row in enumerate(rows, 2):
                sheet.write_row(index, 0, [row[key] for key in columns])
            sheet.autofilter(1, 0, len(rows) + 1, len(columns) - 1)
    return stream.getvalue()


def _md(text: str) -> str:
    return re.sub(r"([\\`*_\[\]#|])", r"\\\1", escape(text))


def script_markdown(script: ScriptResult | PartialScript, status: str) -> str:
    ending_label = "已完成部分末句" if isinstance(script, PartialScript) else "结尾"
    lines = [
        f"# {_md(script.title)}",
        "",
        f"状态 **{status}** · 第 {script.revision} 版",
        f"目标受众：{_md(script.target_audience)}",
        f"实际总时长：{script.total_duration_seconds} 秒",
        f"目标时长：{script.target_duration_seconds} 秒"
        if script.target_duration_seconds is not None
        else "目标时长：未记录",
        f"事实来源 ID：{_md('、'.join(script.factual_source_ids)) or '无'}",
        "",
        f"开场：{_md(script.hook)}",
        f"{ending_label}：{_md(script.ending)}",
        "",
    ]
    chapters = {chapter.first_shot: chapter for chapter in script.chapters}
    for row in storyboard_rows(script):
        if chapter := chapters.get(row["shot"]):
            lines += [f"## {_md(chapter.title)}", "", _md(chapter.goal), ""]
        heading = "###" if chapters else "##"
        lines += [
            f"{heading} 镜头 {row['shot']} · {timecode(row['start'])}–{timecode(row['end'])}"
            f" · {row['seconds']} 秒",
            "",
            *(
                f"- {STORYBOARD_COLUMNS[key]}：{_md(row[key])}"
                for key in ("visual", "dialogue", "bgm", "transition", "purpose")
            ),
            "",
        ]
    return "\n".join(lines)


def candidate_files(record: dict) -> dict[str, bytes]:
    candidate = RejectedCandidate.model_validate(record["best_candidate"])
    script = next(
        ScriptResult.model_validate(s)
        for s in record["scripts"]
        if s["revision"] == candidate.script_revision
    )
    review = next(
        ReviewResult.model_validate(r)
        for r in record["reviews"]
        if r["attempt"] == candidate.review_attempt
    )
    if review.script_revision != script.revision or review.status != "REJECT":
        raise ValueError("候选稿与驳回审核不匹配")
    markdown = script_markdown(script, candidate.status)
    scores = [f"- {d.dimension} · {d.score}/5 · {_md(d.reason)}" for d in review.dimensions]
    blocks = [
        ("审核说明", [f"第 {review.attempt} 次审核", review.overall_reason]),
        ("问题", review.issues),
        ("修改建议", review.suggestions),
        ("未解决风险", candidate.unresolved_risks),
    ]
    markdown += "\n".join(["", "## 六维评分", "", *scores, ""])
    for label, values in blocks:
        markdown += "\n".join(
            ["", f"## {label}", "", *(f"- {_md(v)}" for v in values or ["无"]), ""]
        )
    result = {
        **candidate.model_dump(),
        "run_id": record["run_id"],
        "script": script,
        "review": review,
    }
    return {
        "candidate_NOT_APPROVED.md": markdown.encode("utf-8"),
        "candidate_NOT_APPROVED.json": json_data(result).encode("utf-8"),
    }


def production_files(record: dict, script: ScriptResult) -> dict[str, bytes]:
    request = ContentRequest.model_validate(record["request"])
    status = draft_delivery(record, script.revision).review_status
    files = _script_files(script, status, request.duration_seconds)
    return {**files, "run.json": json_data(record).encode("utf-8")}


def _script_files(
    script: ScriptResult | PartialScript, status: str, target: int
) -> dict[str, bytes]:
    rows = [
        {**row, "start": timecode(row["start"]), "end": timecode(row["end"])}
        for row in storyboard_rows(script)
    ]
    materials = material_rows(script)
    notice = (
        f"脚本 V{script.revision} · {status} · "
        f"实际 {script.total_duration_seconds} 秒 / 目标 {target} 秒"
    )
    return {
        "storyboard.csv": _csv(STORYBOARD_COLUMNS, rows),
        "production.xlsx": _workbook(
            [
                ("分镜", STORYBOARD_COLUMNS, rows, [9, 12, 12, 16, 48, 48, 26, 22, 24]),
                ("素材清单", ASSET_COLUMNS, materials, [22, 13, 14, 46, 34, 30, 26, 14]),
            ],
            notice,
        ),
        "materials.csv": _csv(ASSET_COLUMNS, materials),
        "script.md": script_markdown(script, status).encode("utf-8"),
    }


def delivery_details(delivery: BudgetDelivery) -> list[str]:
    tokens = delivery.reported_tokens if delivery.reported_tokens is not None else "未记录"
    remaining = delivery.remaining_tokens if delivery.remaining_tokens is not None else "未记录"
    details = [
        f"降级交付 {delivery.status} · {STOP_LABELS[delivery.reason]} · {delivery.node}",
        "已完成：" + ("、".join(STAGE_LABELS[key] for key in delivery.completed) or "暂无"),
        "未完成：" + ("、".join(STAGE_LABELS[key] for key in delivery.unfinished) or "无"),
        f"目标时长 {delivery.target_duration_seconds} 秒",
        f"Token 实际消耗 {tokens} · 剩余 {remaining}",
        "已完成平台：" + ("、".join(delivery.completed_platforms) or "暂无"),
        "未完成平台：" + ("、".join(delivery.unfinished_platforms) or "无"),
    ]
    if delivery.draft:
        details.append(
            f"当前可用完整稿 V{delivery.draft.revision} · "
            f"{APPROVAL_LABELS[delivery.draft.review_status]} · "
            f"对应审核 {delivery.draft.review_attempt or '未记录'}"
        )
    if delivery.unfinished_chapters:
        details.extend(
            [
                "已完成章节：" + ("、".join(map(str, delivery.completed_chapters)) or "暂无"),
                "未完成章节："
                + "、".join(map(str, delivery.unfinished_chapters))
                + ("（预计）" if delivery.chapter_count_estimated else ""),
            ]
        )
    if delivery.partial_revision is not None:
        details.append(f"未完成草稿 V{delivery.partial_revision} · 未完成审核")
    return details


def budget_delivery_files(record: dict) -> dict[str, bytes]:
    delivery = BudgetDelivery.model_validate(record["delivery"])
    files = {
        "delivery.md": (
            "# 降级交付\n\n"
            + "\n".join(f"- {_md(item)}" for item in delivery_details(delivery))
            + "\n"
        ).encode("utf-8"),
        "run.json": json_data(record).encode("utf-8"),
    }
    if delivery.draft:
        script = ScriptResult.model_validate(record["script"])
        for name, body in _script_files(
            script, delivery.draft.review_status, delivery.target_duration_seconds
        ).items():
            files[f"current/{name}"] = body
        if attempt := delivery.draft.review_attempt:
            review = next(
                review
                for review in map(ReviewResult.model_validate, record["reviews"])
                if review.attempt == attempt
            )
            files["current/review.json"] = json_data(review).encode("utf-8")
    if partial := record.get("partial_script"):
        draft = PartialScript.model_validate(partial)
        details = _script_files(draft, draft.status, delivery.target_duration_seconds)
        files.update({f"partial/{name}": body for name, body in details.items()})
        files["partial/script.json"] = json_data(draft).encode("utf-8")
    if delivery.best_candidate:
        files.update(candidate_files(record))
    return files


def production_zip(files: dict[str, bytes]) -> bytes:
    stream = BytesIO()
    with ZipFile(stream, "w", compression=ZIP_DEFLATED) as archive:
        for name, data in files.items():
            archive.writestr(name, data)
    return stream.getvalue()
