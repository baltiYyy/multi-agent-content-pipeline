"""Conservative comparison of consecutive rejections using existing review evidence."""

import re
import unicodedata
from dataclasses import dataclass
from difflib import SequenceMatcher

from .models import ReviewLocation, ReviewResult, ScriptResult

_SHOT = re.compile(r"第?\s*(\d+)\s*(?:号)?镜头|镜头\s*(\d+)")
_CHAPTER = re.compile(r"第\s*(\d+)\s*(?:章节|章|段)|章节\s*(\d+)")
_PARAPHRASES = {
    r"缺乏|缺少|没有|未提供|未给出": "缺",
    r"支撑|支持|佐证|背书": "佐证",
    r"信息来源|引用来源|资料来源|出处": "来源",
    r"证据|依据|材料": "依据",
    r"可核查|可查证|可验证|可追溯": "可核验",
    r"宣称|声称": "称",
}


@dataclass(frozen=True)
class Finding:
    text: str
    scope: tuple[str, ...]
    figures: tuple[str, ...]


def fingerprint(description: str, scope: tuple[str, ...]) -> Finding:
    wording = unicodedata.normalize("NFKC", description).casefold()
    if scope and scope != ("global",):
        wording = _SHOT.sub("", _CHAPTER.sub("", wording))
    figures = tuple(re.findall(r"\d+(?:\.\d+)?%?", wording))
    for pattern, canonical in _PARAPHRASES.items():
        wording = re.sub(pattern, canonical, wording)
    return Finding("".join(char for char in wording if char.isalnum()), scope, figures)


def finding_scope(
    locations: list[ReviewLocation], script: ScriptResult, wording: str
) -> tuple[str, ...]:
    wording = unicodedata.normalize("NFKC", wording).casefold()
    if any(loc.scope == "global" for loc in locations):
        return ("global",)
    chapters = {n for loc in locations for n in loc.chapter_numbers}
    shots = {n for loc in locations for n in loc.shot_numbers}
    if not chapters and not shots:
        # Short reviews may reference a position in the text without structured locations.
        chapters = {
            int(before or after)
            for before, after in _CHAPTER.findall(wording)
            if 1 <= int(before or after) <= len(script.chapters)
        }
        shots = {
            int(before or after)
            for before, after in _SHOT.findall(wording)
            if 1 <= int(before or after) <= len(script.shots)
        }
    scope = set()
    for shot in shots:
        for index, chapter in enumerate(script.chapters, 1):
            if chapter.first_shot <= shot <= chapter.last_shot:
                chapters.discard(index)
                scope.add(f"chapter:{index}/shot:{shot - chapter.first_shot + 1}")
                break
        else:
            scope.add(f"shot:{shot}")
    scope.update(f"chapter:{n}" for n in chapters)
    return tuple(sorted(scope))


def same_finding(left: Finding, right: Finding) -> bool:
    if left.scope != right.scope or left.figures != right.figures:
        return False
    if left.text == right.text:
        return True
    # Keep paraphrase matching conservative when the reviewer supplied no location.
    threshold = 0.78 if left.scope else 0.88
    return SequenceMatcher(None, left.text, right.text, autojunk=False).ratio() >= threshold


def review_stalled(previous: ReviewResult, current: ReviewResult) -> bool:
    before = {
        issue.issue_id: issue.severity
        for issue in previous.issue_changes
        if issue.blocking and issue.state != "RESOLVED"
    }
    after = {
        issue.issue_id: issue.severity
        for issue in current.issue_changes
        if issue.blocking and issue.state != "RESOLVED"
    }
    return bool(before) and before == after
