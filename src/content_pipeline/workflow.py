"""LangGraph serial/review loop, parallel fan-out/join and resumable human interrupt."""

from __future__ import annotations

from collections.abc import Callable
from uuid import uuid4

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt
from pydantic import ValidationError

from .agents import best_rejected_candidate, check_script_rules
from .budget import BudgetExceeded, BudgetPreview, RunBudget, run_budget
from .budget_delivery import budget_delivery
from .config import Settings
from .models import (
    ContentRequest,
    DistributionResult,
    ErrorInfo,
    HumanDecision,
    HumanRecord,
    PartialScript,
    PipelineState,
    PlatformPlan,
    RejectedCandidate,
    ReviewResult,
    ReviewStop,
    RevisionTask,
    ScriptResult,
    SearchBundle,
    SearchPlan,
    SearchTrace,
    TopicResult,
    TraceEvent,
    utc_now,
)
from .review_convergence import review_stalled
from .runtime import PipelineFailure, model_calls
from .services import PipelineServices, build_services

PLATFORM_NODES = {"douyin": "抖音", "xiaohongshu": "小红书", "bilibili": "Bilibili"}
Progress = Callable[[str, str], None]
REVIEW_STOP_MESSAGES = {
    "review_limit": "已达到本轮自动审核次数上限。",
    "review_stalled": "连续两轮的阻断问题及等级相同，未核实有问题得到解决。",
}


def report_progress(event: dict, notify: Progress) -> None:
    node = PLATFORM_NODES.get(event["name"], event["name"])
    topic_preparation = node in {"plan_search", "retrieve"}
    if topic_preparation:
        node = "topic"
    if "input" in event:
        notify(node, "running")
        return
    result = event.get("result") or {}
    if result.get("errors"):
        kind = result["errors"][0].kind
        notify(node, kind if kind.startswith("budget_") else "failed")
    elif event.get("error"):
        notify(node, "failed")
    elif event.get("interrupts"):
        notify(node, "awaiting_human")
    elif not topic_preparation and (events := result.get("events")):
        notify(node, events[-1].action)


def initial_state(request: ContentRequest, run_id: str | None, review_limit: int) -> PipelineState:
    return {
        "schema_version": "1.0",
        "run_id": run_id or str(uuid4()),
        "started_at": utc_now(),
        "request": request,
        "search_plan": None,
        "search_bundle": None,
        "search_trace": None,
        "status": "running",
        "topic": None,
        "script": None,
        "scripts": [],
        "partial_script": None,
        "reviews": [],
        "review_attempts": 0,
        "review_in_cycle": 0,
        "review_limit": review_limit,
        "review_stop_reason": None,
        "human_revisions": 0,
        "revision_tasks": [],
        "best_candidate": None,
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
    if not state["review_stop_reason"]:
        return "script"
    return "prepare_human" if settings.on_review_limit == "human" else "limit_failed"


class ContentPipeline:
    def __init__(
        self,
        settings: Settings | None = None,
        *,
        services: PipelineServices | None = None,
        backend=None,
        search_provider=None,
        mock_scenario: str = "pass",
    ):
        self.settings = settings or Settings()
        if services is not None and (backend is not None or search_provider is not None):
            raise ValueError("请使用 services，或分别注入模型和搜索适配器")
        self.services = services or build_services(
            self.settings, backend=backend, search_provider=search_provider, scenario=mock_scenario
        )
        self._pending_execution: dict[str, dict] = {}
        self._active_runs: set[str] = set()
        serializer = JsonPlusSerializer(
            allowed_msgpack_modules=[
                ContentRequest,
                TopicResult,
                SearchPlan,
                SearchBundle,
                SearchTrace,
                ScriptResult,
                PartialScript,
                ReviewResult,
                RevisionTask,
                RejectedCandidate,
                DistributionResult,
                PlatformPlan,
                HumanRecord,
                ErrorInfo,
                TraceEvent,
            ]
        )
        self.graph = self._build().compile(checkpointer=InMemorySaver(serde=serializer))

    @staticmethod
    def _failure(node: str, exc: PipelineFailure | BudgetExceeded | ValidationError) -> dict:
        error = (
            exc.error
            if isinstance(exc, (PipelineFailure, BudgetExceeded))
            else ErrorInfo(
                node=node,
                kind="schema",
                attempts=1,
                message=f"{node} 输出未通过业务协议校验（来源引用或关联字段无效）。",
            )
        )
        action = error.kind if error.kind.startswith("budget_") else "failed"
        return {
            "errors": [error],
            "events": [TraceEvent(node=node, action=action, attempts=error.attempts)],
            "status": "failed",
        }

    async def _plan_search(self, state):
        try:
            plan, attempts = await self.services.topic.plan(state["request"])
            return {
                "search_plan": plan,
                "events": [TraceEvent(node="topic.plan", action="completed", attempts=attempts)],
            }
        except (PipelineFailure, BudgetExceeded, ValidationError) as exc:
            return self._failure("topic", exc)

    async def _retrieve(self, state):
        try:
            bundle, trace = await self.services.topic.retrieve(
                state["request"], state["search_plan"]
            )
            result = {"search_bundle": bundle, "search_trace": trace}
            if error := self.services.topic.search_error(bundle, trace):
                return {**result, **self._failure("topic", PipelineFailure(error))}
            return {
                **result,
                "events": [
                    TraceEvent(
                        node="topic.search",
                        action="completed",
                        attempts=sum(query.attempts for query in trace.queries),
                        detail=f"{bundle.provider}/{bundle.mode}; {len(bundle.sources)} 篇入选",
                    )
                ],
            }
        except (PipelineFailure, BudgetExceeded, ValidationError) as exc:
            return self._failure("topic", exc)

    async def _topic(self, state):
        try:
            topic, attempts = await self.services.topic.select(
                state["request"], state["run_id"], state["search_bundle"]
            )
            return {
                "topic": topic,
                "events": [TraceEvent(node="topic", action="completed", attempts=attempts)],
            }
        except (PipelineFailure, BudgetExceeded, ValidationError) as exc:
            return self._failure("topic", exc)

    async def _script(self, state):
        partial = None

        def remember_chapters(draft: PartialScript):
            nonlocal partial
            partial = draft

        try:
            tasks = state["revision_tasks"]
            task = tasks[-1] if tasks and tasks[-1].result_revision is None else None
            previous, feedback, human_feedback = None, None, ""
            if task is not None:
                previous = next(s for s in state["scripts"] if s.revision == task.base_revision)
                feedback = next(r for r in state["reviews"] if r.attempt == task.review_attempt)
                if task.human_decision_index is not None:
                    human_feedback = state["human_decisions"][task.human_decision_index].feedback
            script, attempts = await self.services.script.run(
                state["request"].brief,
                state["topic"],
                len(state["scripts"]) + 1,
                previous=previous,
                feedback=feedback,
                human_feedback=human_feedback,
                on_chapter=remember_chapters,
            )
            if task is not None:
                tasks = [*tasks[:-1], task.model_copy(update={"result_revision": script.revision})]
            return {
                "script": script,
                "partial_script": None,
                "scripts": state["scripts"] + [script],
                "revision_tasks": tasks,
                "events": [
                    TraceEvent(
                        node="script",
                        action="completed",
                        attempts=attempts,
                        detail=f"revision={script.revision}",
                    )
                ],
            }
        except (PipelineFailure, BudgetExceeded, ValidationError) as exc:
            return {**self._failure("script", exc), "partial_script": partial}

    async def _review(self, state):
        try:
            review, attempts = await self.services.review.run(
                state["request"].brief,
                state["topic"],
                state["script"],
                state["review_attempts"] + 1,
                history=state["reviews"],
            )
            cycle = state["review_in_cycle"] + 1
            stop: ReviewStop | None = None
            tasks = state["revision_tasks"]
            budget_failure = self._budget_failure(state, "review")
            if review.status == "REJECT" and not budget_failure:
                if cycle >= state["review_limit"]:
                    stop = "review_limit"
                elif cycle >= 2 and review_stalled(state["reviews"][-1], review):
                    stop = "review_stalled"
            if review.status == "REJECT" and not stop and not budget_failure:
                tasks = [
                    *tasks,
                    RevisionTask(
                        requested_by="review",
                        review_attempt=review.attempt,
                        base_revision=review.script_revision,
                    ),
                ]
            reviews = state["reviews"] + [review]
            events = [
                TraceEvent(
                    node="review",
                    action=review.status,
                    attempts=attempts,
                    detail=f"attempt={review.attempt}",
                )
            ]
            if stop:
                events.append(
                    TraceEvent(
                        node="review",
                        action=stop,
                        attempts=cycle,
                        detail=REVIEW_STOP_MESSAGES[stop],
                    )
                )
            if budget_failure:
                events.extend(budget_failure["events"])
            return {
                **(budget_failure or {}),
                "reviews": reviews,
                "best_candidate": (
                    best_rejected_candidate(
                        state["scripts"], reviews, self.settings.review_min_score
                    )
                    if review.status == "REJECT"
                    else None
                ),
                "revision_tasks": tasks,
                "review_attempts": review.attempt,
                "review_in_cycle": cycle,
                "review_stop_reason": stop,
                "events": events,
            }
        except (PipelineFailure, BudgetExceeded, ValidationError) as exc:
            return self._failure("review", exc)

    def _prepare_human(self, state):
        if failure := self._budget_failure(state):
            return failure
        return {
            "status": "awaiting_human",
            "events": [
                TraceEvent(
                    node="human",
                    action="waiting",
                    detail=REVIEW_STOP_MESSAGES[state["review_stop_reason"]],
                )
            ],
        }

    def _human(self, state):
        # No side effects before interrupt: this node starts again on resume.
        raw = interrupt(
            {
                "run_id": state["run_id"],
                "reason": REVIEW_STOP_MESSAGES[state["review_stop_reason"]],
                "reason_code": state["review_stop_reason"],
                "review_count": state["review_attempts"],
                "review_in_cycle": state["review_in_cycle"],
                "max_review_attempts": state["review_limit"],
                "human_revisions": state["human_revisions"],
                "max_human_revisions": self.settings.max_human_revisions,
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
            "revision_tasks": [
                *state["revision_tasks"],
                RevisionTask(
                    requested_by="human",
                    review_attempt=state["reviews"][-1].attempt,
                    base_revision=state["script"].revision,
                    human_decision_index=len(state["human_decisions"]),
                ),
            ],
            "human_revisions": state["human_revisions"] + 1,
            "review_in_cycle": 0,
            "review_stop_reason": None,
        }

    def _limit_failed(self, state):
        if failure := self._budget_failure(state):
            return failure
        reason = state["review_stop_reason"]
        return {
            "status": "failed",
            "errors": [
                ErrorInfo(
                    node="review",
                    kind=reason,
                    attempts=state["review_in_cycle"],
                    message=REVIEW_STOP_MESSAGES[reason],
                )
            ],
        }

    async def _platform(self, state, platform):
        if platform not in state["request"].platforms:
            return {}
        try:
            plan, attempts = await self.services.distribution.run(
                state["topic"], state["script"], platform
            )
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
        except (PipelineFailure, BudgetExceeded, ValidationError) as exc:
            # Parallel workers only write reducer fields; the join owns final status.
            failure = self._failure(f"distribution.{platform}", exc)
            failure["errors"] = [
                error.model_copy(update={"node": f"distribution.{platform}"})
                for error in failure["errors"]
            ]
            return {"errors": failure["errors"], "events": failure["events"]}

    def _budget_failure(self, state, node="run"):
        budget = run_budget.get()
        if budget is not None and not state["errors"]:
            try:
                budget.remaining_time(node)
            except BudgetExceeded as exc:
                return self._failure(node, exc)
        return None

    def _finish(self, state):
        if state["errors"]:
            return {"status": "failed", "events": [TraceEvent(node="finish", action="failed")]}
        if state["status"] == "cancelled":
            return {"events": [TraceEvent(node="finish", action="cancelled")]}
        if failure := self._budget_failure(state):
            return failure
        return {
            "status": "succeeded",
            "distribution": self.services.distribution.assemble(
                state["run_id"],
                state["request"].platforms,
                state["platform_plans"],
                state["approval"],
            ),
            "events": [TraceEvent(node="finish", action="succeeded")],
        }

    def _build(self):
        graph = StateGraph(PipelineState)
        for name, handler in {
            "plan_search": self._plan_search,
            "retrieve": self._retrieve,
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
        graph.add_edge(START, "plan_search")
        graph.add_conditional_edges(
            "plan_search", lambda s: "finish" if s["errors"] else "retrieve", ["finish", "retrieve"]
        )
        graph.add_conditional_edges(
            "retrieve", lambda s: "finish" if s["errors"] else "topic", ["finish", "topic"]
        )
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
        graph.add_conditional_edges(
            "prepare_human", lambda s: "finish" if s["errors"] else "human", ["finish", "human"]
        )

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

    def _config(self, run_id, review_limit):
        # Enough steps for every explicitly bounded human and automatic revision cycle.
        return {
            "configurable": {"thread_id": run_id},
            "recursion_limit": (
                20 + (self.settings.max_human_revisions + 1) * (review_limit * 2 + 4)
            ),
        }

    async def _execute(
        self,
        value,
        config,
        *,
        request: ContentRequest,
        previous: dict | None,
        notify: Progress | None,
        budget_preview: BudgetPreview | None,
    ):
        run_id = config["configurable"]["thread_id"]
        if run_id in self._active_runs:
            raise ValueError("该 run_id 正在执行")
        self._active_runs.add(run_id)
        started = utc_now()
        calls = list(previous["calls"]) if previous else []
        token = model_calls.set(calls)
        budget = RunBudget(
            self.settings,
            previous["budget"] if previous else None,
            duration_seconds=request.duration_seconds,
            platform_count=len(request.platforms),
            preview=budget_preview,
        )
        budget_token = run_budget.set(budget)
        try:
            async with self.services.session():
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
            run_budget.reset(budget_token)
            model_calls.reset(token)
            self._active_runs.remove(run_id)
        settings = self.settings
        finished = utc_now()
        budget_report = budget.report()
        execution = {
            "started_at": previous["started_at"] if previous else started.isoformat(),
            "finished_at": finished.isoformat(),
            "elapsed_seconds": budget_report.elapsed_seconds,
            **self.services.model_info,
            "search_mode": settings.search_mode,
            "search_provider": (
                state["topic"].search.provider
                if state.get("topic")
                else ("tavily" if settings.search_mode == "tavily" else "synthetic_fixture")
            ),
            "calls": calls,
            "budget": budget_report.model_dump(mode="json"),
        }
        if state.get("status") == "awaiting_human":
            self._pending_execution[run_id] = execution
        else:
            self._pending_execution.pop(run_id, None)
        result = {**state, "execution": execution}
        if delivery := budget_delivery(state, budget_report):
            result["delivery"] = delivery.model_dump(mode="json")
        return result

    async def run(
        self,
        request: ContentRequest,
        *,
        run_id: str | None = None,
        notify: Progress | None = None,
        budget_preview: BudgetPreview | None = None,
    ):
        recommendation = self.settings.recommended_budget(
            request.duration_seconds, len(request.platforms)
        )
        limit = self.settings.effective_budget(recommendation).review_attempts
        state = initial_state(request, run_id, limit)
        config = self._config(state["run_id"], limit)
        if self.graph.get_state(config).values:
            raise ValueError("run_id 已存在，请使用新 ID 或调用 resume")
        return await self._execute(
            state,
            config,
            request=request,
            previous=None,
            notify=notify,
            budget_preview=budget_preview,
        )

    async def resume(
        self,
        run_id: str,
        decision: HumanDecision | dict,
        *,
        notify: Progress | None = None,
        budget_preview: BudgetPreview | None = None,
    ):
        # Validate before invoking Command, leaving a checkpoint intact on invalid input.
        decision = HumanDecision.model_validate(decision)
        snapshot = self.graph.get_state({"configurable": {"thread_id": run_id}})
        if not snapshot.next or snapshot.values.get("status") != "awaiting_human":
            raise ValueError("没有可恢复的人工介入检查点；请使用同一个 ContentPipeline 实例")
        return await self._execute(
            Command(resume=decision.model_dump()),
            self._config(run_id, snapshot.values["review_limit"]),
            request=snapshot.values["request"],
            previous=self._pending_execution.get(run_id),
            notify=notify,
            budget_preview=budget_preview,
        )
