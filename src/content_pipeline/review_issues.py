"""Reconcile review observations with the issue history held in Shared Memory."""

import re

from .models import (
    IssueGrade,
    IssueKind,
    ReviewAssessment,
    ReviewLocation,
    ReviewResult,
    ScriptResult,
    TrackedIssue,
)
from .review_convergence import finding_scope, fingerprint, same_finding


def latest_issues(reviews: list[ReviewResult]) -> dict[str, TrackedIssue]:
    return {issue.issue_id: issue for review in reviews for issue in review.issue_changes}


def prior_blockers(reviews: list[ReviewResult]) -> list[TrackedIssue]:
    return [
        issue
        for issue in latest_issues(reviews).values()
        if issue.blocking and issue.state != "RESOLVED" and not issue.deterministic
    ]


def is_current_resolution(evidence: str, script: ScriptResult, locations: list[ReviewLocation]):
    # A provider must point to a checkable current excerpt. Removal may be
    # evidenced by quoting the replacement wording from the same section.
    excerpts = re.findall(r'「([^」]+)」|“([^”]+)”|"([^"]+)"', evidence)
    if not excerpts:
        return False
    global_check = not locations or any(loc.scope == "global" for loc in locations)
    allowed = set()
    for location in locations:
        allowed.update(location.shot_numbers)
        for number in location.chapter_numbers:
            if 1 <= number <= len(script.chapters):
                chapter = script.chapters[number - 1]
                allowed.update(range(chapter.first_shot, chapter.last_shot + 1))
    local = [shot for shot in script.shots if global_check or shot.shot_number in allowed]
    script_lines = [f"{shot.dialogue}\n{shot.visual}" for shot in local]
    if global_check:
        script_lines.extend([script.hook, script.ending])
    script_text = "\n".join(script_lines)
    return any(len(quote) >= 4 and quote in script_text for quote in map("".join, excerpts))


def prior_issue_payload(issues: list[TrackedIssue]) -> list[dict]:
    return [
        {
            "id": issue.issue_id,
            "kind": issue.kind,
            "severity": issue.severity,
            "description": issue.description,
            "evidence": issue.evidence,
            "locations": [loc.model_dump(exclude={"issue_number"}) for loc in issue.locations],
        }
        for issue in issues
    ]


def blocker_locations(issues: list[TrackedIssue], script: ScriptResult) -> list[TrackedIssue]:
    result = []
    for issue in issues:
        mapped = []
        for ref in issue.match_scope:
            if "/shot:" in ref:
                chapter_ref, _, local = ref.partition("/shot:")
                index = int(chapter_ref.removeprefix("chapter:"))
                if 1 <= index <= len(script.chapters):
                    chapter = script.chapters[index - 1]
                    shot = chapter.first_shot + int(local) - 1
                    if shot <= chapter.last_shot:
                        mapped.append(
                            ReviewLocation(issue_number=1, scope="local", shot_numbers=[shot])
                        )
                    else:
                        mapped.append(
                            ReviewLocation(issue_number=1, scope="local", chapter_numbers=[index])
                        )
        if mapped and len(mapped) == len(issue.match_scope):
            issue = issue.model_copy(update={"locations": mapped})
        result.append(issue)
    return result


def _rule_kind(text: str) -> IssueKind:
    if "来源" in text:
        return "sources"
    if "时长" in text or "口播" in text:
        return "production"
    return "brief"


def track_issues(
    assessment: ReviewAssessment,
    rules: list[str],
    script: ScriptResult,
    history: list[ReviewResult],
    threshold: int,
    *,
    require_resolution_quote: bool,
) -> list[TrackedIssue]:
    prior = {
        issue.issue_id: issue
        for issue in blocker_locations(list(latest_issues(history).values()), script)
    }
    grades = {grade.issue_number: grade for grade in assessment.issue_grades or []}
    locations = getattr(assessment, "issue_locations", [])
    changes: dict[str, TrackedIssue] = {}
    next_id = len(prior) + 1

    def observe(text: str, grade: IssueGrade, scopes: list[ReviewLocation], deterministic=False):
        nonlocal next_id
        scope = finding_scope(scopes, script, text)
        current = fingerprint(text, scope)
        old = prior.get(grade.prior_id or "")
        if old is not None:
            old_ref = fingerprint(old.description, tuple(old.match_scope))
            if (
                old.kind != grade.kind
                or old.deterministic != deterministic
                or (scope and old.match_scope and tuple(old.match_scope) != scope)
                or (old_ref.figures and current.figures and old_ref.figures != current.figures)
            ):
                old = None
        if old is None:
            matches = [
                candidate
                for candidate in prior.values()
                if candidate.deterministic == deterministic
                and candidate.kind == grade.kind
                and same_finding(
                    fingerprint(candidate.description, tuple(candidate.match_scope)), current
                )
            ]
            old = matches[0] if len(matches) == 1 else None
        if old is not None and (duplicate := changes.get(old.issue_id)):
            rank = {"Minor": 0, "Major": 1, "Critical": 2}
            if same_finding(
                fingerprint(duplicate.description, tuple(duplicate.match_scope)), current
            ):
                if rank[grade.severity] > rank[duplicate.severity]:
                    changes[old.issue_id] = duplicate.model_copy(
                        update={"severity": grade.severity, "blocking": grade.severity != "Minor"}
                    )
                return
            old = None
        issue_id = old.issue_id if old else f"ISSUE-{next_id:03d}"
        next_id += old is None
        # A current minor observation may not silently close an open blocker.
        severity = (
            old.severity
            if old and old.blocking and old.state != "RESOLVED" and grade.severity == "Minor"
            else grade.severity
        )
        changes[issue_id] = TrackedIssue(
            issue_id=issue_id,
            kind=grade.kind,
            severity=severity,
            description=text,
            evidence=grade.evidence,
            first_revision=old.first_revision if old else script.revision,
            state="REGRESSED" if old and old.state == "RESOLVED" else "OPEN",
            blocking=severity != "Minor",
            locations=scopes,
            match_scope=list(scope),
            deterministic=deterministic,
        )

    for number, text in enumerate(assessment.issues, 1):
        grade = grades.get(number) or IssueGrade(
            issue_number=number,
            severity="Critical" if text in assessment.critical_issues else "Major",
            kind="other",
            evidence=assessment.overall_reason,
        )
        scopes = [
            loc
            for loc in locations
            if loc.issue_number == number
            and all(n <= len(script.shots) for n in loc.shot_numbers)
            and all(n <= len(script.chapters) for n in loc.chapter_numbers)
        ]
        observe(text, grade, scopes)

    for text in dict.fromkeys(rules):
        shot = re.match(r"镜头(\d+)口播过密", text)
        location = (
            ReviewLocation(issue_number=1, scope="local", shot_numbers=[int(shot[1])])
            if shot
            else ReviewLocation(issue_number=1, scope="global")
        )
        observe(
            text,
            IssueGrade(issue_number=1, severity="Major", kind=_rule_kind(text), evidence=text),
            [location],
            deterministic=True,
        )

    low = {item.dimension: item for item in assessment.dimensions if item.score < threshold}
    # Keep the existing quality floor. When findings already block, avoid inventing a
    # second repair for the same underlying problem solely from a score.
    quality_prefix = "质量门槛未达标 · "
    if low and not any(issue.blocking for issue in changes.values()):
        for name, item in low.items():
            observe(
                quality_prefix + name,
                IssueGrade(issue_number=1, severity="Major", kind="other", evidence=item.reason),
                [ReviewLocation(issue_number=1, scope="global")],
                deterministic=True,
            )

    verified = {item.issue_id: item.evidence for item in assessment.verified_resolutions}
    for issue_id, old in prior.items():
        if issue_id in changes or old.state == "RESOLVED":
            continue
        evidence = verified.get(issue_id)
        if old.deterministic:
            dimension = old.description.removeprefix(quality_prefix)
            if old.description.startswith(quality_prefix):
                evidence = "本轮该维评分达到原阈值。" if dimension not in low else None
            else:
                # The full set of rules ran on this version. Use fingerprints to
                # accommodate renumbering, but do not assume unchanged shot numbers.
                evidence = "本轮同一确定性规则已通过。"
        if evidence and (
            old.deterministic
            or not require_resolution_quote
            or is_current_resolution(evidence, script, old.locations)
        ):
            changes[issue_id] = old.model_copy(update={"state": "RESOLVED", "evidence": evidence})
        elif old.blocking:
            changes[issue_id] = old.model_copy(
                update={
                    "evidence": f"本轮未核验，仍待确认。此前依据：{old.evidence}"
                    if not old.evidence.startswith("本轮未核验")
                    else old.evidence,
                }
            )
    return list(changes.values())
