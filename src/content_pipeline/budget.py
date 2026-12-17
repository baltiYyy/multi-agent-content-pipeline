"""A shared per-run ledger. Reservations are made before each metered request."""

import asyncio
from collections.abc import Callable
from contextlib import asynccontextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from time import perf_counter

from .config import BudgetPlan, Settings
from .models import BudgetKind, BudgetReport, ErrorInfo, TokenBudgetBlock

BudgetPreview = Callable[[BudgetReport, str, int], None]

_REASONS = {
    "budget_tokens": "Run Token 预算不足或已耗尽。",
    "budget_time": "Run 执行时长已达到上限。",
    "budget_search": "Run 搜索调用次数已达到上限。",
}


class BudgetExceeded(Exception):
    def __init__(self, kind: BudgetKind, node: str, attempts: int):
        self.error = ErrorInfo(kind=kind, node=node, attempts=attempts, message=_REASONS[kind])
        super().__init__(self.error.message)


@dataclass(frozen=True, eq=False)
class ModelReservation:
    input_estimate: int
    output_limit: int

    @property
    def tokens(self) -> int:
        return self.input_estimate + self.output_limit


class RunBudget:
    def __init__(
        self,
        settings: Settings,
        prior: dict | None = None,
        *,
        duration_seconds: int = 60,
        platform_count: int = 3,
        preview: BudgetPreview | None = None,
    ):
        self.settings = settings
        self.preview = preview
        if prior is None:
            recommended = settings.recommended_budget(duration_seconds, platform_count)
            effective = settings.effective_budget(recommended)
            self.max_tokens = effective.tokens
            self.max_seconds = effective.seconds
            self.recommended_tokens = recommended.tokens
            self.recommended_seconds = recommended.seconds
            self.max_review_attempts = effective.review_attempts
            self.recommended_review_attempts = recommended.review_attempts
            self.recommendation = recommended.plan
        else:
            self.max_tokens = prior["max_tokens"]
            self.max_seconds = prior["max_seconds"]
            self.recommended_tokens = prior.get("recommended_tokens")
            self.recommended_seconds = prior.get("recommended_seconds")
            self.max_review_attempts = prior["max_review_attempts"]
            self.recommended_review_attempts = prior.get("recommended_review_attempts")
            self.recommendation = (
                BudgetPlan.model_validate(prior["recommendation"])
                if prior.get("recommendation")
                else None
            )
        self.started = perf_counter()
        self.prior_seconds = prior["elapsed_seconds"] if prior else 0
        self.search_calls = prior["search_calls"] if prior else 0
        self.reported_tokens = prior["reported_tokens"] if prior else None
        self.unreported_calls = prior["unreported_calls"] if prior else 0
        self.unreported_reserve = prior.get("unreported_reserved_tokens", 0) if prior else 0
        self.stop: BudgetKind | None = None
        self.termination_node: str | None = None
        self.token_block: TokenBudgetBlock | None = None
        self.active: set[ModelReservation] = set()
        self.peak_reserved = (prior.get("peak_reserved_tokens") or 0) if prior else 0
        self.capacity = asyncio.Condition()

    @property
    def elapsed(self) -> float:
        return self.prior_seconds + perf_counter() - self.started

    @property
    def reserved(self) -> int:
        return sum(reservation.tokens for reservation in self.active)

    @property
    def remaining_tokens(self) -> int:
        return max(
            0,
            self.max_tokens - (self.reported_tokens or 0) - self.unreported_reserve - self.reserved,
        )

    def fail(self, kind: BudgetKind, node: str, attempts: int = 0):
        if self.stop is None:
            self.stop = kind
            self.termination_node = node
        raise BudgetExceeded(self.stop, node, attempts)

    def remaining_time(self, node: str, attempts: int = 0) -> float:
        if self.stop:
            raise BudgetExceeded(self.stop, node, attempts)
        remaining = self.max_seconds - self.elapsed
        if remaining <= 0:
            self.fail("budget_time", node, attempts)
        return remaining

    def start_search(self, attempt: int) -> float:
        remaining = self.remaining_time("topic.search", attempt - 1)
        if self.search_calls >= self.settings.max_search_calls:
            self.fail("budget_search", "topic.search", attempt - 1)
        self.search_calls += 1
        return remaining

    async def reserve_model(
        self,
        node: str,
        attempt: int,
        input_estimate: int,
        maximum: int,
        *,
        base_input_estimate: int | None = None,
        input_estimate_basis: str | None = None,
    ) -> ModelReservation:
        remaining_time = self.remaining_time(node, attempt - 1)
        async with within_budget(self, remaining_time, node, attempt - 1), self.capacity:
            while True:
                self.remaining_time(node, attempt - 1)
                remaining = self.remaining_tokens
                room = remaining - input_estimate
                if room >= maximum or not self.active:
                    minimum = min(maximum, 256)
                    if room < minimum:
                        self.token_block = TokenBudgetBlock(
                            node=node,
                            attempt=attempt,
                            remaining_tokens=remaining,
                            input_estimate=input_estimate,
                            minimum_output=minimum,
                            planned_output_limit=maximum,
                            base_input_estimate=base_input_estimate,
                            input_estimate_basis=input_estimate_basis,
                            required_tokens=input_estimate + minimum,
                        )
                        self.fail("budget_tokens", node, attempt - 1)
                    reservation = ModelReservation(input_estimate, min(room, maximum))
                    if self.preview is not None:
                        self.preview(self.report(), node, reservation.tokens)
                    self.active.add(reservation)
                    self.peak_reserved = max(self.peak_reserved, self.reserved)
                    return reservation
                await self.capacity.wait()

    async def settle_model(
        self,
        reservation: ModelReservation,
        actual: int | None,
        *,
        node: str,
        dispatched: bool,
    ):
        async with self.capacity:
            if reservation not in self.active:
                return
            self.active.remove(reservation)
            if dispatched and actual is None:
                self.unreported_calls += 1
                # The request may still have reached the provider.
                self.unreported_reserve += reservation.tokens
            elif dispatched:
                self.reported_tokens = (self.reported_tokens or 0) + actual
                if self.reported_tokens > self.max_tokens and self.stop is None:
                    self.stop = "budget_tokens"
                    self.termination_node = node
            self.capacity.notify_all()

    def report(self) -> BudgetReport:
        return BudgetReport(
            max_tokens=self.max_tokens,
            max_seconds=self.max_seconds,
            recommended_tokens=self.recommended_tokens,
            recommended_seconds=self.recommended_seconds,
            recommendation=self.recommendation,
            max_search_calls=self.settings.max_search_calls,
            max_review_attempts=self.max_review_attempts,
            recommended_review_attempts=self.recommended_review_attempts,
            reported_tokens=self.reported_tokens,
            unreported_calls=self.unreported_calls,
            unreported_reserved_tokens=self.unreported_reserve,
            reserved_tokens=self.reserved,
            peak_reserved_tokens=self.peak_reserved,
            remaining_tokens=self.remaining_tokens,
            termination_node=self.termination_node,
            token_block=self.token_block,
            search_calls=self.search_calls,
            elapsed_seconds=round(self.elapsed, 3),
            termination=self.stop,
        )


run_budget: ContextVar[RunBudget | None] = ContextVar("run_budget", default=None)


@asynccontextmanager
async def within_budget(budget: RunBudget, remaining: float, node: str, attempt: int):
    deadline = asyncio.timeout(remaining)
    try:
        async with deadline:
            yield
    except TimeoutError:
        if deadline.expired():
            budget.fail("budget_time", node, attempt)
        raise
