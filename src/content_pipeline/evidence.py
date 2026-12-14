"""Select passages from the source without generating new facts."""

import re
from html import unescape

PASSAGE_BUDGET = 3200  # Unicode characters per source, including passage separators.

_MEDIA = re.compile(r"!\[[^\]]*\]\([^\n]*?\)")
_LINK = re.compile(r"\[([^\]\n]*)\]\([^\n]*?\)")
_MARKUP = re.compile(r"<[^>\n]{1,250}>")
_FOOTER = re.compile(
    r"^(?:相关(?:文章|链接|产品|阅读)|相关阅读|关于作者|作者简介|下一步行动|"
    r"评论区|分享(?:本文|文章)|隐私(?:政策|声明|设置)|Cookie\s*(?:设置|偏好|声明|政策)|"
    r"版权(?:声明|所有)|网站地图|About (?:the )?authors?|Related (?:posts|articles)|"
    r"Privacy (?:Notice|Policy)|Cookie (?:Preferences|Settings)|Copyright\b|©)",
    re.IGNORECASE,
)
_MENU = re.compile(
    r"^(?:skip to (?:the )?main content|menu|navigation|sign in|log in|search|"
    r"table of contents|share|subscribe|accept (?:all )?cookies|"
    r"首页|菜单|导航|搜索|登录(?:控制台)?|创建账户|联系我们|目录|分享|订阅|"
    r"接受所有 Cookie|切换语言|返回顶部)$",
    re.IGNORECASE,
)
_SENTENCES = re.compile(r"(?<=[。！？!?])\s*|(?<=[.])\s+")
_CODE_FENCE = chr(96) * 3


def _article_passages(value: str, title: str) -> list[str]:
    # Markdown often starts with many linked menus. An article H1 is a better boundary.
    lines = value.splitlines()
    title_match = re.sub(r"\W+", "", title.split("|")[0]).casefold()
    for index, line in enumerate(lines):
        if not line.startswith(("# ", "## ")):
            continue
        heading = re.sub(r"\W+", "", _LINK.sub(r"\1", line)).casefold()
        if len(heading) >= 10 and (heading in title_match or title_match in heading):
            lines = lines[index + 1 :]
            break
    passages = []
    seen = set()
    in_code = False
    for line in "\n".join(lines).replace("[...]", "\n").splitlines():
        if line.lstrip().startswith(_CODE_FENCE):
            in_code = not in_code
            continue
        if in_code or line.lstrip().startswith(("![", "<!--", "#")):
            continue
        text = unescape(_MARKUP.sub("", _LINK.sub(r"\1", _MEDIA.sub("", line))))
        text = re.sub(r"^\s*(?:#{1,6}\s+|[-*>]\s+)", "", text).replace("**", "")
        text = " ".join(text.split()).strip("[]_* ")
        if len(text) <= 90 and _FOOTER.match(text):
            # A cookie banner can precede the article. Only a footer after content cuts off.
            if passages and re.match(r"^(?:隐私|版权|网站地图|Privacy|Copyright|©)", text, re.I):
                break
            continue
        if len(text) < 12 or _MENU.fullmatch(text):
            continue
        link_count = len(_LINK.findall(line))
        if link_count >= 2 and text.count(" ") + text.count("、") >= 2 and len(text) < 100:
            continue
        # Split long blocks on sentence boundaries to keep the matched detail intact.
        pieces = _SENTENCES.split(text) if len(text) > 700 else [text]
        for piece in pieces:
            if piece and piece not in seen:
                seen.add(piece)
                passages.append(piece)
    return passages


def evidence_terms(text: str) -> set[str]:
    words = set(re.findall(r"[a-z0-9][a-z0-9-]{2,}", text.casefold()))
    for phrase in re.findall(r"[\u3400-\u9fff]{2,}", text):
        words.update(phrase[i : i + 2] for i in range(len(phrase) - 1))
    return words


def focus_excerpt(excerpt: str, query: str, limit: int) -> str:
    """Keep verbatim, relevant sentences within a downstream prompt budget."""
    if len(excerpt) <= limit:
        return excerpt
    terms = evidence_terms(query)
    pieces = [piece.strip() for piece in _SENTENCES.split(excerpt) if piece.strip()]
    ranked = sorted(
        range(len(pieces)),
        key=lambda index: (
            -len(evidence_terms(pieces[index]) & terms) / (len(pieces[index]) or 1) ** 0.5,
            index,
        ),
    )
    selected = {}
    remaining = limit
    for index in dict.fromkeys([0, *ranked]):
        if remaining < 40:
            break
        piece = pieces[index]
        if len(piece) > remaining - 3:
            if selected:
                continue
            piece = piece[: remaining - 4] + "…"
        selected[index] = piece
        remaining -= len(piece) + 3
    return "\n…\n".join(selected[index] for index in sorted(selected))


def source_excerpt(raw: str, summary: str, *, title: str, query: str) -> str:
    """Keep the lead and relevant original passages. Use real search excerpts if needed."""
    snippets = _article_passages(summary, title)
    candidates = _article_passages(raw, title) or snippets
    if not candidates:
        # A short excerpt may be all an article provides. Do not recover from raw markup.
        return " ".join(summary.split())[:PASSAGE_BUDGET]

    subject = evidence_terms(title + " " + query)
    relevant = evidence_terms(" ".join(snippets))
    scores = []
    for index, piece in enumerate(candidates):
        terms = evidence_terms(piece)
        # Longer paragraphs naturally match more terms. Score per square root of length.
        score = (4 * len(terms & subject) + len(terms & relevant)) / (len(terms) or 1) ** 0.5
        if re.search(
            r"限制|边界|适用|不支持|不得|合规|limitations?|availability|only", piece, re.I
        ):
            score += 1.5
        scores.append((score, index))

    chosen = {}
    remaining = PASSAGE_BUDGET
    lead = [i for i, piece in enumerate(candidates) if len(piece) >= 70][:2]
    priority = dict.fromkeys([*lead, *(i for _, i in sorted(scores, reverse=True))])
    for index in priority:
        if index >= len(candidates) or remaining < 100:
            continue
        passage = candidates[index]
        if len(passage) > remaining:
            continue
        if any(passage in prior or prior in passage for prior in chosen.values()):
            continue
        chosen[index] = passage
        remaining -= len(passage) + 2
    if not chosen:
        return candidates[0][:PASSAGE_BUDGET]
    return "\n\n".join(chosen[i] for i in sorted(chosen))
