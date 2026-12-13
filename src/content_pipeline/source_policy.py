"""Configurable source vocabulary, search routing and ranking rules."""

from __future__ import annotations

import re
from typing import Annotated, Literal
from urllib.parse import urlsplit

from pydantic import BaseModel, ConfigDict, Field, model_validator

Kind = Annotated[str, Field(pattern=r"^[a-z][a-z0-9_]{0,47}$")]
SearchMode = Literal["general", "news"]


class PolicyConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class SourceKind(PolicyConfig):
    label: str = Field(min_length=1)
    weight: float = Field(ge=0, le=1)
    domains: tuple[str, ...] = ()
    parent_domains: tuple[str, ...] = ()
    path_pattern: str = ""
    news_anchor: bool = False

    @model_validator(mode="after")
    def valid_pattern(self) -> SourceKind:
        try:
            re.compile(self.path_pattern)
        except re.error as exc:
            raise ValueError("无效的来源路径正则") from exc
        return self

    def matches(self, host: str, path: str) -> bool:
        def belongs(domains):
            return any(host == d or host.endswith("." + d) for d in domains)

        return belongs(self.domains) or (
            belongs(self.parent_domains)
            and bool(self.path_pattern and re.search(self.path_pattern, path))
        )


class IntentKind(PolicyConfig):
    label: str = Field(min_length=1, max_length=80)
    mode: SearchMode = "general"


class CategoryPolicy(PolicyConfig):
    # Ordering resolves overlapping domains, for example documentation before publisher.
    allowed_sources: tuple[Kind, ...] = Field(min_length=1)
    intents: dict[Kind, IntentKind]
    strict_weekly_news: bool = False

    @model_validator(mode="after")
    def valid_rule(self) -> CategoryPolicy:
        if not 3 <= len(self.intents) <= 8:
            raise ValueError("每个品类须配置 3 至 8 种检索意图")
        if len(set(self.allowed_sources)) != len(self.allowed_sources):
            raise ValueError("来源白名单中类型不能重复")
        if self.strict_weekly_news and not any(i.mode == "news" for i in self.intents.values()):
            raise ValueError("周新闻品类须包含新闻检索意图")
        return self


class SourcePolicy(PolicyConfig):
    kinds: dict[Kind, SourceKind]
    categories: dict[str, CategoryPolicy]
    default: CategoryPolicy

    @model_validator(mode="after")
    def known_kinds(self) -> SourcePolicy:
        if not {"other", "mock"} <= self.kinds.keys():
            raise ValueError("来源字典须保留 other 与 mock 基础类型")
        for rule in (*self.categories.values(), self.default):
            if "mock" in rule.allowed_sources or not set(rule.allowed_sources) <= self.kinds.keys():
                raise ValueError("真实来源白名单包含未知或模拟类型")
            if rule.strict_weekly_news and not any(
                self.kinds[kind].news_anchor for kind in rule.allowed_sources
            ):
                raise ValueError("周新闻品类须允许可用作新闻主引用的来源类型")
        return self

    def category(self, category: str) -> CategoryPolicy:
        return self.categories.get(category.strip(), self.default)

    def allowed(self, category: str, *, is_mock: bool) -> tuple[str, ...]:
        return ("mock",) if is_mock else self.category(category).allowed_sources

    def classify(self, category: str, url: str, *, is_mock: bool) -> str:
        if is_mock:
            return "mock"
        parts = urlsplit(url)
        host = parts.hostname or ""
        allowed = self.category(category).allowed_sources
        # Prefer the category interpretation when two kinds share a publisher.
        for kind in dict.fromkeys((*allowed, *self.kinds)):
            if self.kinds[kind].matches(host, parts.path):
                return kind
        return "other"

    def search_mode(self, category: str, intent: str) -> SearchMode:
        rule = self.category(category)
        if intent in rule.intents:
            return rule.intents[intent].mode
        return "news" if not intent and rule.strict_weekly_news else "general"


TECH_PUBLISHERS = (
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
TECH_DOCS = (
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


def category_rules(allowed: tuple[str, ...], intents: dict[str, str], *, news=(), strict=False):
    return CategoryPolicy(
        allowed_sources=(*allowed, "other"),
        intents={
            key: IntentKind(label=label, mode="news" if key in news else "general")
            for key, label in intents.items()
        },
        strict_weekly_news=strict,
    )


def default_source_policy() -> SourcePolicy:
    tech = category_rules(
        ("technical_docs", "official_announcement", "tech_media", "news_media"),
        {
            "announcement": "近期产品发布 新闻",
            "technical_docs": "技术用法 官方文档",
            "implementation": "实际应用 落地案例",
            "coverage": "可信媒体解读",
            "limitations": "适用限制与核验",
        },
        news=("announcement", "implementation", "coverage"),
        strict=True,
    )
    travel = category_rules(
        ("travel_advisory", "destination_guide", "news_media"),
        {
            "requirements": "出行条件 交通政策",
            "itinerary": "目的地 行程规划",
            "seasonality": "季节 开放时间",
            "costs": "费用与预约",
        },
    )
    return SourcePolicy(
        kinds={
            "official_announcement": SourceKind(
                label="技术发布方",
                weight=1.0,
                domains=TECH_PUBLISHERS,
                news_anchor=True,
            ),
            "technical_docs": SourceKind(
                label="产品或技术文档",
                weight=0.95,
                domains=TECH_DOCS,
                parent_domains=TECH_PUBLISHERS,
                path_pattern=r"/(?:docs|documentation|reference|what-is)(?:/|$)",
            ),
            "tech_media": SourceKind(
                label="技术媒体",
                weight=0.78,
                news_anchor=True,
                domains=(
                    "arstechnica.com",
                    "theverge.com",
                    "techcrunch.com",
                    "wired.com",
                    "spectrum.ieee.org",
                    "technologyreview.com",
                    "ithome.com",
                    "36kr.com",
                    "jiqizhixin.com",
                ),
            ),
            "news_media": SourceKind(
                label="新闻媒体",
                weight=0.78,
                domains=("reuters.com", "bbc.com", "apnews.com"),
                news_anchor=True,
            ),
            "food_safety": SourceKind(
                label="食品安全机构",
                weight=1,
                domains=("foodsafety.gov", "fda.gov", "who.int"),
            ),
            "recipe": SourceKind(
                label="菜谱或烹饪媒体",
                weight=0.83,
                domains=("allrecipes.com", "seriouseats.com", "xiachufang.com", "meishij.net"),
            ),
            "travel_advisory": SourceKind(
                label="出行政策与安全提示",
                weight=1,
                domains=("travel.state.gov", "mfa.gov.cn", "12306.cn"),
            ),
            "destination_guide": SourceKind(
                label="旅游机构与目的地指南",
                weight=0.88,
                domains=(
                    "japan.travel",
                    "visitbritain.com",
                    "travelchina.gov.cn",
                    "lonelyplanet.com",
                    "mafengwo.cn",
                ),
            ),
            "education_institution": SourceKind(
                label="教育机构与课程资料",
                weight=0.97,
                domains=("moe.gov.cn", "khanacademy.org", "ed.gov", "ocw.mit.edu", "unesco.org"),
            ),
            "academic": SourceKind(
                label="研究出版与论文索引",
                weight=0.9,
                domains=("eric.ed.gov", "doi.org", "arxiv.org", "nature.com"),
            ),
            "other": SourceKind(label="其他待核验线索", weight=0.3, news_anchor=True),
            "mock": SourceKind(label="模拟素材", weight=0.5),
        },
        categories={
            "科技": tech,
            "数码产品": tech,
            "美食": category_rules(
                ("food_safety", "recipe", "news_media"),
                {
                    "recipe": "菜谱 食材与做法",
                    "technique": "烹饪技巧 操作步骤",
                    "food_safety": "食品安全 保存与禁忌",
                    "substitutions": "替代食材",
                },
            ),
            "旅行": travel,
            "旅游": travel,
            "教育": category_rules(
                ("academic", "education_institution", "news_media"),
                {
                    "concept": "课程概念 教材资料",
                    "practice": "学习练习 教学案例",
                    "research": "教育研究 适用范围",
                    "limitations": "常见误区",
                },
            ),
        },
        default=category_rules(
            ("news_media", "academic"),
            {
                "reference": "一手资料与背景",
                "practice": "实操案例与方法",
                "verification": "适用边界与核验",
                "coverage": "可信媒体解读",
            },
        ),
    )
