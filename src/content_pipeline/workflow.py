"""LangGraph serial/review loop, parallel fan-out/join and resumable human interrupt."""

from __future__ import annotations

from collections.abc import Callable
from contextlib import AsyncExitStack
from time import perf_counter
from uuid import uuid4

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt
from pydantic import ValidationError

from .agents import DistributionAgent, ReviewAgent, ScriptAgent, TopicAgent, check_script_rules
from .config import Settings
from .mock import MockModel
from .models import (
    ContentRequest,
    DistributionResult,
    ErrorInfo,
    HumanDecision,
    HumanRecord,
    PipelineState,
    PlatformPlan,
    ReviewResult,
    ScriptResult,
    TopicResult,
    TraceEvent,
    utc_now,
)
from .runtime import LiveModel, ModelGateway, PipelineFailure, model_calls
from .search import MockSearch, SearchService, TavilySearch

PLATFORM_NODES = {"douyin": "抖音", "xiaohongshu": "小红书", "bilibili": "Bilibili"}
Progress = Callable[[str, str], None]


def report_progress(event: dict, notify: Progress) -> None:
    node = PLATFORM_NODES.get(event["name"], event["name"])
    if "input" in event:
        notify(node, "running")
        return
    result = event.get("result") or {}
    if event.get("error") or result.get("errors"):
        notify(node, "failed")
    elif event.get("interrupts"):
        notify(node, "awaiting_human")
    elif events := result.get("events"):
        notify(node, events[-1].action)


def initial_state(request: ContentRequest, run_id: str | None = None) -> PipelineState:
    return {
        "schema_version": "1.0",
        "run_id": run_id or str(uuid4()),
        "started_at": utc_now(),
        "request": request,
        "status": "running",
        "topic": None,
        "script": None,
        "scripts": [],
        "reviews": [],
        "review_attempts": 0,
        "review_in_cycle": 0,
        "human_revisions": 0,
        "human_feedback": "",
        "human_decisions": [],
        "approval": "automated",
        "distribution": None,
        "platform_plans": [],
        "errors": [],
        "events": [],
    }


def route_after_review(state: PipelineState, settings: Settings) -> str:
    if state["errors"]:
        return "finish"
    if state["reviews"][-1].status == "PASS":
        return "distribute"
    if state["review_in_cycle"] < settings.max_review_attempts:
        return "script"
    return "prepare_human" if settings.on_review_limit == "human" else "limit_failed"


class ContentPipeline:
    def __init__(
        self,
        settings: Settings | None = None,
        *,
        backend=None,
        search_provider=None,
        mock_scenario: str = "pass",
    ):
        self.settings = settings or Settings()
        settings = self.settings
        if backend is None:
            backend = (
                MockModel(mock_scenario) if settings.llm_mode == "mock" else LiveModel(settings)
            )
        if search_provider is None:
            search_provider = (
                MockSearch() if settings.search_mode == "mock" else TavilySearch(settings)
            )
        model = ModelGateway(backend, settings)
        self.backend = backend
        self._pending_execution: dict[str, dict] = {}
        self.topic_agent = TopicAgent(model, SearchService(search_provider, settings))
        self.script_agent = ScriptAgent(model)
        self.review_agent = ReviewAgent(model, settings)
        self.distribution_agent = DistributionAgent(model)
        serializer = JsonPlusSerializer(
            allowed_msgpack_modules=[
                ContentRequest,
                TopicResult,
                ScriptResult,
                ReviewResult,
                DistributionResult,
                PlatformPlan,
                HumanRecord,
                ErrorInfo,
                TraceEvent,
            ]
        )
        self.graph = self._build().compile(checkpointer=InMemorySaver(serde=serializer))

    @staticmethod
    def _failure(node: str, exc: PipelineFailure | ValidationError) -> dict:
        error = (
            exc.error
            if isinstance(exc, PipelineFailure)
            else ErrorInfo(
                node=node,
                kind="schema",
                attempts=1,
                message=f"{node} 输出未通过业务协议校验（来源引用或关联字段无效）。",
            )
        )
        return {
            "errors": [error],
            "events": [TraceEvent(node=node, action="failed", attempts=error.attempts)],
            "status": "failed",
        }

    async def _topic(self, state):
        try:
            topic, events = await self.topic_agent.run(state["request"], state["run_id"])
            return {"topic": topic, "events": events}
        except (PipelineFailure, ValidationError) as exc:
            return self._failure("topic", exc)

    async def _script(self, state):
        try:
            script, attempts = await self.script_agent.run(state)
            return {
                "script": script,
                "scripts": state["scripts"] + [script],
                "events": [
                    TraceEvent(
                        node="script",
                        action="completed",
                        attempts=attempts,
                        detail=f"revision={script.revision}",
                    )
                ],
            }
        except (PipelineFailure, ValidationError) as exc:
            return self._failure("script", exc)

    async def _review(self, state):
        try:
            review, attempts = await self.review_agent.run(state)
            return {
                "reviews": state["reviews"] + [review],
                "review_attempts": review.attempt,
                "review_in_cycle": state["review_in_cycle"] + 1,
                "events": [
                    TraceEvent(
                        node="review",
                        action=review.status,
                        attempts=attempts,
                        detail=f"attempt={review.attempt}",
                    )
                ],
            }
        except (PipelineFailure, ValidationError) as exc:
            return self._failure("review", exc)

    def _prepare_human(self, state):
        return {
            "status": "awaiting_human",
            "events": [
                TraceEvent(
                    node="human", action="waiting", detail="自动审核达到上限，等待人工决策。"
                )
            ],
        }

    def _human(self, state):
        # No side effects before interrupt: this node starts again on resume.
        raw = interrupt(
            {
                "run_id": state["run_id"],
                "reason": "自动审核达到配置上限",
                "script": state["script"].model_dump(mode="json"),
                "review_history": [r.model_dump(mode="json") for r in state["reviews"]],
                "allowed_actions": ["approve", "revise", "abort"],
                "decision_schema": HumanDecision.model_json_schema(),
            }
        )
        decision = HumanDecision.model_validate(raw)
        record = HumanRecord(**decision.model_dump(), script_revision=state["script"].revision)
        common = {
            "human_decisions": state["human_decisions"] + [record],
            "events": [
                TraceEvent(
                    node="human", action=decision.action, detail=f"reviewer={decision.reviewer}"
                )
            ],
        }
        if decision.action == "abort":
            return {**common, "status": "cancelled"}
        if decision.action == "approve":
            # A human may override subjective quality, but not deterministic invariants.
            rules = check_script_rules(state["script"], state["topic"], self.settings)
            if rules:
                return {
                    **common,
                    "status": "failed",
                    "errors": [
                        ErrorInfo(
                            node="human",
                            kind="schema",
                            attempts=1,
                            message="人工批准的脚本仍违反确定性规则：" + "；".join(rules),
                        )
                    ],
                }
            return {**common, "status": "running", "approval": "human_override"}
        if state["human_revisions"] >= self.settings.max_human_revisions:
            return {
                **common,
                "status": "failed",
                "errors": [
                    ErrorInfo(
                        node="human",
                        kind="human_limit",
                        attempts=1,
                        message="已达到人工追加修改轮数上限。",
                    )
                ],
            }
        return {
            **common,
            "status": "running",
            "human_feedback": decision.feedback,
            "human_revisions": state["human_revisions"] + 1,
            "review_in_cycle": 0,
        }

    def _limit_failed(self, state):
        return {
            "status": "failed",
            "errors": [
                ErrorInfo(
                    node="review",
                    kind="review_limit",
                    attempts=state["review_attempts"],
                    message="自动审核达到最大次数，按配置终止。",
                )
            ],
        }

    async def _platform(self, state, platform):
        if platform not in state["request"].platforms:
            return {}
        try:
            plan, attempts = await self.distribution_agent.run(state, platform)
            return {
                "platform_plans": [plan],
                "events": [
                    TraceEvent(
                        node=f"distribution.{platform}",
                        action="planned",
                        attempts=attempts,
                    )
                ],
            }
        except (PipelineFailure, ValidationError) as exc:
            # Parallel workers only write reducer fields; the join owns final status.
            failure = self._failure(f"distribution.{platform}", exc)
            failure["errors"] = [
                error.model_copy(update={"node": f"distribution.{platform}"})
                for error in failure["errors"]
            ]
            return {"errors": failure["errors"], "events": failure["events"]}

    def _finish(self, state):
        if state["errors"]:
            return {"status": "failed", "events": [TraceEvent(node="finish", action="failed")]}
        if state["status"] == "cancelled":
            return {"events": [TraceEvent(node="finish", action="cancelled")]}
        plans = {p.platform: p for p in state["platform_plans"]}
        if set(plans) != set(state["request"].platforms):
            raise RuntimeError("平台分发汇合不完整，这是工作流配置错误")
        return {
            "status": "succeeded",
            "distribution": DistributionResult(
                run_id=state["run_id"],
                approval=state["approval"],
                plans=[plans[p] for p in state["request"].platforms],
            ),
            "events": [TraceEvent(node="finish", action="succeeded")],
        }

    def _build(self):
        graph = StateGraph(PipelineState)
        for name, handler in {
            "topic": self._topic,
            "script": self._script,
            "review": self._review,
            "prepare_human": self._prepare_human,
            "human": self._human,
            "limit_failed": self._limit_failed,
            "finish": self._finish,
            "distribute": lambda state: {},
        }.items():
            graph.add_node(name, handler)
        graph.add_edge(START, "topic")
        graph.add_conditional_edges(
            "topic", lambda s: "finish" if s["errors"] else "script", ["finish", "script"]
        )
        graph.add_conditional_edges(
            "script", lambda s: "finish" if s["errors"] else "review", ["finish", "review"]
        )
        graph.add_conditional_edges(
            "review",
            lambda s: route_after_review(s, self.settings),
            ["finish", "distribute", "script", "prepare_human", "limit_failed"],
        )
        graph.add_edge("limit_failed", "finish")
        graph.add_edge("prepare_human", "human")

        def human_route(state):
            if state["status"] in {"failed", "cancelled"}:
                return "finish"
            return "distribute" if state["approval"] == "human_override" else "script"

        graph.add_conditional_edges("human", human_route, ["finish", "distribute", "script"])
        for node, platform in PLATFORM_NODES.items():

            async def worker(state, selected=platform):
                return await self._platform(state, selected)

            graph.add_node(node, worker)
            graph.add_edge("distribute", node)
        graph.add_edge(list(PLATFORM_NODES), "finish")
        graph.add_edge("finish", END)
        return graph

    def _config(self, run_id):
        # Enough steps for every explicitly bounded human and automatic revision cycle.
        return {
            "configurable": {"thread_id": run_id},
            "recursion_limit": (
                20
                + (self.settings.max_human_revisions + 1)
                * (self.settings.max_review_attempts * 2 + 4)
            ),
        }

    async def _execute(self, value, config, *, previous: dict | None, notify: Progress | None):
        started = utc_now()
        start = perf_counter()
        calls = list(previous["calls"]) if previous else []
        token = model_calls.set(calls)
        try:
            async with AsyncExitStack() as stack:
                if isinstance(self.backend, LiveModel):
                    await stack.enter_async_context(self.backend.session())
                if notify is None:
                    state = await self.graph.ainvoke(value, config)
                else:
                    state = {}
                    interrupts = ()
                    async for mode, chunk in self.graph.astream(
                        value, config, stream_mode=["values", "updates", "tasks"]
                    ):
                        if mode == "values":
                            state = chunk
                        elif mode == "tasks":
                            report_progress(chunk, notify)
                        elif "__interrupt__" in chunk:
                            interrupts = chunk["__interrupt__"]
                    if interrupts:
                        state["__interrupt__"] = interrupts
        finally:
            model_calls.reset(token)
        settings = self.settings
        live = isinstance(self.backend, LiveModel)
        finished = utc_now()
        execution = {
            "started_at": previous["started_at"] if previous else started.isoformat(),
            "finished_at": finished.isoformat(),
            "elapsed_seconds": round(
                perf_counter() - start + (previous["elapsed_seconds"] if previous else 0), 3
            ),
            "llm_mode": self.backend.mode,
            "provider": settings.llm_provider if live else self.backend.mode,
            "requested_model": self.backend.name if live else None,
            "structured_output_method": self.backend.method if live else None,
            "search_mode": settings.search_mode,
            "search_provider": (
                state["topic"].search.provider
                if state.get("topic")
                else ("tavily" if settings.search_mode == "tavily" else "synthetic_fixture")
            ),
            "calls": calls,
        }
        run_id = config["configurable"]["thread_id"]
        if state.get("status") == "awaiting_human":
            self._pending_execution[run_id] = execution
        else:
            self._pending_execution.pop(run_id, None)
        return {**state, "execution": execution}

    async def run(
        self,
        request: ContentRequest,
        *,
        run_id: str | None = None,
        notify: Progress | None = None,
    ):
        state = initial_state(request, run_id)
        config = self._config(state["run_id"])
        if self.graph.get_state(config).values:
            raise ValueError("run_id 已存在，请使用新 ID 或调用 resume")
        return await self._execute(state, config, previous=None, notify=notify)

    async def resume(
        self, run_id: str, decision: HumanDecision | dict, *, notify: Progress | None = None
    ):
        # Validate before invoking Command, leaving a checkpoint intact on invalid input.
        decision = HumanDecision.model_validate(decision)
        config = self._config(run_id)
        snapshot = self.graph.get_state(config)
        if not snapshot.next or snapshot.values.get("status") != "awaiting_human":
            raise ValueError("没有可恢复的人工介入检查点；请使用同一个 ContentPipeline 实例")
        return await self._execute(
            Command(resume=decision.model_dump()),
            config,
            previous=self._pending_execution.get(run_id),
            notify=notify,
        )
