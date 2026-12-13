"""Composition root for the agent tools and model adapters."""

from collections.abc import Callable
from contextlib import AbstractAsyncContextManager, nullcontext
from dataclasses import dataclass

from .agents import DistributionAgent, ReviewAgent, ScriptAgent, TopicAgent
from .config import Settings
from .mock import MockModel
from .runtime import LiveModel, ModelGateway
from .search import MockSearch, SearchService, TavilySearch


@dataclass(frozen=True)
class PipelineServices:
    topic: TopicAgent
    script: ScriptAgent
    review: ReviewAgent
    distribution: DistributionAgent
    model_info: dict
    session: Callable[[], AbstractAsyncContextManager] = nullcontext


def build_services(settings: Settings, *, backend=None, search_provider=None, scenario="pass"):
    if backend is None:
        backend = MockModel(scenario) if settings.llm_mode == "mock" else LiveModel(settings)
    if search_provider is None:
        search_provider = (
            MockSearch(settings.source_policy)
            if settings.search_mode == "mock"
            else TavilySearch(settings)
        )
    model = ModelGateway(backend, settings)
    return PipelineServices(
        topic=TopicAgent(model, SearchService(search_provider, settings)),
        script=ScriptAgent(model),
        review=ReviewAgent(model, settings),
        distribution=DistributionAgent(model),
        model_info={
            "llm_mode": backend.mode,
            "provider": settings.llm_provider if backend.mode == "real" else backend.mode,
            "requested_model": getattr(backend, "name", None),
            "structured_output_method": getattr(backend, "method", None),
        },
        session=model.session,
    )
