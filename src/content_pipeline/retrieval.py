"""Reconcile per-intent evidence into one bounded selection and a traceable ranking."""

import re
from collections import defaultdict
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

from .evidence import evidence_terms
from .models import ContentRequest, RankedSource, SearchBundle, SearchIntent, Source, utc_now

_TRACKING = {"fbclid", "gclid", "dclid", "msclkid", "mc_cid", "mc_eid", "igshid"}
_PUBLISHERS = (
    "aws.amazon.com",
    "blog.google",
    "blogs.microsoft.com",
    "news.microsoft.com",
    "blogs.nvidia.com",
    "nvidianews.nvidia.com",
    "apple.com",
    "openai.com",
    "anthropic.com",
    "deepseek.com",
    "bostondynamics.com",
    "github.blog",
    "huggingface.co",
    "developer.android.com",
    "cloud.google.com",
    "microsoft.com",
    "nvidia.com",
    "developer.apple.com",
    "arxiv.org",
    "ietf.org",
    "w3.org",
)
_DOCS = (
    "docs.aws.amazon.com",
    "learn.microsoft.com",
    "developer.apple.com",
    "developers.google.com",
    "developer.android.com",
    "developer.nvidia.com",
    "docs.github.com",
    "api-docs.deepseek.com",
    "platform.openai.com",
    "docs.anthropic.com",
)
_MEDIA = (
    "arstechnica.com",
    "theverge.com",
    "techcrunch.com",
    "wired.com",
    "spectrum.ieee.org",
    "technologyreview.com",
    "reuters.com",
    "ithome.com",
    "36kr.com",
    "jiqizhixin.com",
)
_TYPE_POINTS = {
    "official_announcement": 1.0,
    "technical_docs": 0.95,
    "tech_media": 0.78,
    "mock": 0.5,
    "other": 0.3,
}


def canonical_url(value: str) -> str:
    parts = urlsplit(value)
    kept = [
        (key, val)
        for key, val in parse_qsl(parts.query, keep_blank_values=True)
        if not (key.lower().startswith("utm_") or key.lower() in _TRACKING)
    ]
    netloc = parts.netloc.lower()
    if (parts.scheme, parts.port) in {("https", 443), ("http", 80)}:
        netloc = netloc.rsplit(":", 1)[0]
    return urlunsplit(
        (parts.scheme.lower(), netloc, parts.path.rstrip("/") or "/", urlencode(sorted(kept)), "")
    )


def _belongs(host: str, domains: tuple[str, ...]) -> bool:
    return any(host == d or host.endswith("." + d) for d in domains)


def _type(source: Source, url: str) -> str:
    if source.is_mock:
        return "mock"
    parts = urlsplit(url)
    host = parts.hostname or ""
    if _belongs(host, _DOCS) or (
        _belongs(host, _PUBLISHERS)
        and re.search(r"/(?:docs|documentation|reference|what-is)(?:/|$)", parts.path)
    ):
        return "technical_docs"
    if _belongs(host, _PUBLISHERS):
        return "official_announcement"
    return "tech_media" if _belongs(host, _MEDIA) else "other"


def _age_days(saved: str | None, now: datetime) -> float | None:
    if not saved:
        return None
    try:
        date = datetime.fromisoformat(saved.replace("Z", "+00:00"))
    except ValueError:
        try:
            date = parsedate_to_datetime(saved)
        except (ValueError, TypeError, OverflowError):
            return None
    date = date if date.tzinfo else date.replace(tzinfo=UTC)
    return (now - date).total_seconds() / 86400


def weekly_news_requested(brief: str) -> bool:
    return bool(
        re.search(r"(?:最近|过去|近)(?:一|1)周|(?:最近|过去|近)\s*7\s*天|past week", brief, re.I)
    )


def rank_sources(
    results: list[tuple[SearchIntent, SearchBundle]],
    request: ContentRequest,
    top_n: int,
) -> tuple[SearchBundle | None, list[RankedSource], int]:
    grouped = defaultdict(list)
    for intent, bundle in results:
        for source in bundle.sources:
            url = urlsplit(canonical_url(str(source.url)))
            grouped[(url.netloc.removeprefix("www."), url.path, url.query)].append((intent, source))
    now = utc_now()
    weekly = weekly_news_requested(request.brief) and any(b.mode == "real" for _, b in results)
    request_terms = evidence_terms(f"{request.category} {request.brief}")
    scored = []
    for matches in grouped.values():
        intent_terms = set().union(*(evidence_terms(intent.query) for intent, _ in matches))
        source = max((s for _, s in matches), key=lambda s: (s.provider_score or 0, len(s.snippet)))
        url = canonical_url(str(source.url))
        scores = [s.provider_score for _, s in matches if s.provider_score is not None]
        provider_score = max(scores, default=None)
        title_terms = evidence_terms(source.title)
        body_terms = evidence_terms(source.snippet)
        title_hits = len(title_terms & (intent_terms | request_terms))
        intent_hits = len((body_terms | title_terms) & intent_terms)
        lexical = min(1.0, (2 * title_hits + intent_hits) / 15)
        relevance = 0.6 * (provider_score or 0) + 0.4 * lexical if scores else lexical
        relevant = bool(title_hits or intent_hits or (provider_score or 0) >= 0.6)
        source_type = _type(source, url)
        age = _age_days(source.published_at, now)
        freshness = 0.2 if age is None else (max(0.0, 1 - max(0.0, age) / 30) if age >= -1 else 0)
        quality = min(0.8, len(source.snippet) / 1000) + (0.2 if source.published_at else 0)
        score = (
            0.6 * relevance + 0.18 * _TYPE_POINTS[source_type] + 0.12 * freshness + 0.1 * quality
        )
        kinds = list(dict.fromkeys(intent.kind for intent, _ in matches))
        news_anchor = (
            relevant
            and age is not None
            and -1 <= age <= 7
            and any(kind in {"announcement", "implementation", "coverage"} for kind in kinds)
            and source_type != "technical_docs"
        )
        scored.append(
            (
                relevant,
                news_anchor,
                score,
                url,
                source,
                RankedSource(
                    title=source.title,
                    url=url,
                    published_at=source.published_at,
                    source_type=source_type,
                    intent_kinds=kinds,
                    score=round(score, 4),
                    relevance=round(relevance, 4),
                    freshness=round(freshness, 4),
                    evidence_quality=round(quality, 4),
                    provider_score=provider_score,
                    reason="综合相关性、来源类型、时效及摘录完整性。"
                    if relevant
                    else "与意图相关性不足。",
                ),
            )
        )
    scored.sort(key=lambda row: (not row[0], weekly and not row[1], -row[2], row[3]))
    selected, ranking, anchors = [], [], []
    for relevant, news_anchor, _, _url, source, record in scored:
        if relevant and len(selected) < top_n:
            source_id = (
                f"{'mock' if source.is_mock else results[0][1].provider}-{len(selected) + 1}"
            )
            selected.append(source.model_copy(update={"source_id": source_id, "url": record.url}))
            if news_anchor:
                anchors.append(source_id)
            record = record.model_copy(
                update={
                    "selected_source_id": source_id,
                    "reason": "进入 Top-N，可作为近一周新闻主引用。"
                    if news_anchor
                    else "进入 Top-N。",
                }
            )
        elif relevant:
            record = record.model_copy(update={"reason": "相关，但未进入 Top-N。"})
        ranking.append(record)
    duplicates = sum(len(bundle.sources) for _, bundle in results) - len(grouped)
    if not selected:
        return None, ranking, duplicates
    first = results[0][1]
    return (
        SearchBundle(
            query=" | ".join(intent.query for intent, _ in results),
            provider=first.provider,
            mode=first.mode,
            searched_at=now,
            sources=selected,
            news_anchor_source_ids=anchors if weekly else None,
        ),
        ranking,
        duplicates,
    )
