"""Configurable LangChain search tool. Real failures never become mock results."""

import asyncio
from contextlib import nullcontext

import httpx
from langchain_core.tools import StructuredTool
from pydantic import ValidationError

from .budget import run_budget, within_budget
from .config import Settings
from .evidence import source_excerpt
from .models import ErrorInfo, SearchBundle, SearchInput, Source
from .runtime import PipelineFailure
from .source_policy import SourcePolicy, default_source_policy

# Explicit synthetic fixtures, not a news feed or platform statistics.
MOCK_ANGLES = {
    "科技": ("AI 助手的任务拆解", "把整理资料任务拆成输入、检查、输出三个步骤"),
    "美食": ("家常炒饭的备料顺序", "用食材分装和分步翻炒演示厨房流程"),
    "旅行": ("周末轻装出行清单", "用背包装包展示衣物、证件和备用物品分类"),
    "健身": ("办公间隙的轻活动", "演示舒适范围内的活动，出现不适即停止"),
    "时尚": ("基础款衣物的搭配", "用同一件外套对比两种场景的搭配"),
    "游戏": ("游戏设置的整理", "录屏演示保存原设置后逐项调整操作界面"),
    "教育": ("知识卡片的复习", "将一个学习概念拆成问题、例子与自测"),
    "汽车": ("出发前的物品检查", "在静止车辆旁演示随车物品清单，遵守车辆手册"),
    "影视娱乐": ("用分镜观察叙事", "用自绘示意画面比较远景与近景的信息作用"),
    "数码产品": ("手机桌面的整理", "录屏展示应用分组和通知清理的个人流程"),
}


class EmptySearchResults(ValueError):
    """The provider returned no sources; a repeated query may recover."""


class MockSearch:
    def __init__(self, policy: SourcePolicy | None = None):
        self.policy = policy or default_source_policy()

    async def search(self, category: str, query: str) -> SearchBundle:
        angle, detail = MOCK_ANGLES.get(
            category, (f"{category}的入门清单", "用具体操作演示入门步骤")
        )
        intents = self.policy.category(category).intents
        facets = {rule.label.split()[0]: index for index, rule in enumerate(intents.values(), 2)}
        facet = next((name for name in facets if name in query), None)
        sources = [
            Source(
                source_id="mock-1",
                title=f"[模拟素材] {angle}",
                url="https://example.invalid/mock/1",
                snippet=(
                    f"[静态模拟素材，非实时热点] {category}：{detail}。不包含真实平台热度数据。"
                ),
                is_mock=True,
                provider_score=0.95,
            )
        ]
        if facet:
            sources.append(
                Source(
                    source_id="mock-facet",
                    title=f"[模拟素材] {category} · {facet}",
                    url=f"https://example.invalid/mock/{facets[facet]}",
                    snippet=f"{category}{facet}的离线演示素材。{detail}。",
                    is_mock=True,
                    provider_score=0.65,
                )
            )
        return SearchBundle(
            query=query,
            provider="synthetic_fixture",
            mode="mock",
            sources=sources,
        )


class TavilySearch:
    def __init__(self, settings: Settings, transport: httpx.AsyncBaseTransport | None = None):
        if not settings.tavily_api_key or not settings.tavily_api_key.get_secret_value():
            raise ValueError("真实搜索需要配置 TAVILY_API_KEY")
        self.settings = settings
        self.transport = transport

    async def search(self, category: str, query: str, *, kind: str = "") -> SearchBundle:
        async with httpx.AsyncClient(
            timeout=self.settings.timeout_seconds,
            transport=self.transport,
        ) as client:
            topic = self.settings.source_policy.search_mode(category, kind)
            date_filter = (
                {"time_range": "week"} if topic == "news" else {"include_published_date": True}
            )
            response = await client.post(
                "https://api.tavily.com/search",
                headers={
                    "Authorization": f"Bearer {self.settings.tavily_api_key.get_secret_value()}"
                },
                json={
                    "query": query,
                    "topic": topic,
                    "search_depth": "advanced",
                    **date_filter,
                    "max_results": 5,
                    "include_answer": False,
                    "include_raw_content": "markdown",
                    "include_domains": self.settings.tavily_include_domains,
                },
            )
            response.raise_for_status()
            data = response.json()
        if not data["results"]:
            raise EmptySearchResults("Tavily returned no sources")
        sources = []
        for index, item in enumerate(data["results"], 1):
            title, url = item["title"], item["url"]
            raw = item.get("raw_content") or ""
            summary = item.get("content") or ""
            excerpt = source_excerpt(raw, summary, title=title, query=query)
            if excerpt:
                sources.append(
                    Source(
                        source_id=f"tavily-{index}",
                        title=title,
                        url=url,
                        snippet=excerpt,
                        raw_characters=len(raw or summary),
                        published_at=item.get("published_date"),
                        provider_score=item.get("score"),
                        is_mock=False,
                    )
                )
        if not sources:
            raise EmptySearchResults("Tavily returned no usable text")
        return SearchBundle(
            query=query,
            provider="tavily",
            mode="real",
            sources=sources,
        )


class SearchService:
    def __init__(self, provider: MockSearch | TavilySearch, settings: Settings):
        self.settings = settings

        async def search(category, query, kind=""):
            if isinstance(provider, TavilySearch):
                return await provider.search(category, query, kind=kind)
            return await provider.search(category, query)

        self.tool = self._tool(search)

    @staticmethod
    def _tool(search) -> StructuredTool:
        return StructuredTool.from_function(
            name="search_content_trends",
            description="检索相关内容线索，返回可引用来源及真实/模拟标记；不提供平台热度统计。",
            coroutine=search,
            args_schema=SearchInput,
        )

    async def search(
        self, category: str, query: str, *, kind: str = ""
    ) -> tuple[SearchBundle, int]:
        for attempt in range(1, self.settings.max_tool_attempts + 1):
            try:
                budget = run_budget.get()
                scope = (
                    within_budget(budget, budget.start_search(attempt), "topic.search", attempt)
                    if budget
                    else nullcontext()
                )
                async with scope:
                    raw = await self.tool.ainvoke(
                        {"category": category, "query": query, "kind": kind}
                    )
                return SearchBundle.model_validate(raw), attempt
            except httpx.HTTPStatusError as exc:
                failure_detail = f"HTTP {exc.response.status_code}"
                retryable = exc.response.status_code >= 500 or exc.response.status_code == 429
            except httpx.TransportError as exc:
                failure_detail = type(exc).__name__
                retryable = True
            except EmptySearchResults:
                failure_detail = "empty_results"
                retryable = True
            except (ValidationError, ValueError, KeyError, TypeError) as exc:
                failure_detail = type(exc).__name__
                retryable = False
            if not retryable or attempt == self.settings.max_tool_attempts:
                raise PipelineFailure(
                    ErrorInfo(
                        node="topic.search",
                        kind="tool",
                        attempts=attempt,
                        message=f"热点搜索失败（{failure_detail}）；没有使用模拟数据替代真实检索。",
                    )
                ) from None
            scope = (
                within_budget(
                    budget, budget.remaining_time("topic.search", attempt), "topic.search", attempt
                )
                if budget
                else nullcontext()
            )
            async with scope:
                await asyncio.sleep(self.settings.retry_delay_seconds * attempt)
        raise AssertionError("unreachable")
