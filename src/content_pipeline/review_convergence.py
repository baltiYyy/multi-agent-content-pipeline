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


def findings(review: ReviewResult, script: ScriptResult, *, serious_only: bool) -> set[Finding]:
    serious = set(review.critical_issues)
    # These deterministic source violations block factual verification too.
    serious.update(issue for issue in review.rule_issues if "来源" in issue)
    result = set()
    for number, issue in enumerate(review.issues, 1):
        if serious_only and issue not in serious:
            continue
        locations = [loc for loc in review.issue_locations if loc.issue_number == number]
        wording = unicodedata.normalize("NFKC", issue).casefold()
        scope = finding_scope(locations, script, wording)
        if scope and scope != ("global",):
            wording = _SHOT.sub("", _CHAPTER.sub("", wording))
        figures = tuple(re.findall(r"\d+(?:\.\d+)?%?", wording))
        for pattern, canonical in _PARAPHRASES.items():
            wording = re.sub(pattern, canonical, wording)
        compact = "".join(char for char in wording if char.isalnum())
        result.add(Finding(compact, scope, figures))
    return result


def finding_scope(
    locations: list[ReviewLocation], script: ScriptResult, wording: str
) -> tuple[str, ...]:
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


def review_stalled(
    previous: ReviewResult,
    previous_script: ScriptResult,
    current: ReviewResult,
    current_script: ScriptResult,
) -> bool:
    if previous.status != "REJECT" or current.status != "REJECT":
        return False
    before = findings(previous, previous_script, serious_only=True)
    after = findings(current, current_script, serious_only=True)
    if not before or len(before) != len(after):
        return False
    # Ambiguous matches can hide a change of topic. Require a unique match in both directions.
    for source, target in ((before, after), (after, before)):
        if any(sum(same_finding(issue, other) for other in target) != 1 for issue in source):
            return False

    before_all = findings(previous, previous_script, serious_only=False)
    after_all = findings(current, current_script, serious_only=False)
    if len(after_all) < len(before_all) or any(
        not any(same_finding(issue, other) for other in after_all) for issue in before_all
    ):
        return False
    old_scores = {item.dimension: item.score for item in previous.dimensions}
    new_scores = {item.dimension: item.score for item in current.dimensions}
    # A better facts score or an improvement without any regression permits another pass.
    improved = new_scores["facts_safety"] > old_scores["facts_safety"] or (
        new_scores != old_scores
        and all(new_scores[key] >= score for key, score in old_scores.items())
    )
    return not improved
