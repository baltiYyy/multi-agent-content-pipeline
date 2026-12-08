"""Reproduce the live 60-second run without overwriting existing evidence."""

import argparse
import asyncio
import json
from pathlib import Path

from pydantic import ValidationError

from content_pipeline.config import Settings
from content_pipeline.models import ContentRequest
from content_pipeline.run_data import execution_calls, public_state, save_run, usage_totals
from content_pipeline.workflow import ContentPipeline

ROOT = Path(__file__).resolve().parents[1]
DEMO_REQUEST = ContentRequest(
    category="科技",
    duration_seconds=60,
    platforms=["抖音", "小红书", "Bilibili"],
    audience="关注科技进展、希望理解实际用途的普通观众",
    brief=(
        "根据最近一周真实科技新闻，选择一条与AI或消费科技相关且来源明确的新闻，"
        "做60秒中文解读短视频。只引用检索来源可支持的信息，区分新闻事实和建议。"
        "突出普通人能理解的变化，给出可拍摄分镜；不得编造热度、日期和功能。"
    ),
)
DEMO_DOMAINS = [
    "aws.amazon.com",
    "blog.google",
    "blogs.microsoft.com",
    "news.microsoft.com",
    "blogs.nvidia.com",
    "nvidianews.nvidia.com",
]


async def run(output: Path) -> int:
    if output.exists():
        print("输出已存在。请用 --output 指定新的运行文件。")
        return 2
    settings = Settings(
        _env_file=ROOT / ".env",
        llm_mode="real",
        llm_provider="deepseek",
        deepseek_model="deepseek-v4-pro",
        search_mode="tavily",
        timeout_seconds=120,
        max_tool_attempts=3,
        retry_delay_seconds=1,
        on_review_limit="fail",
        tavily_include_domains=DEMO_DOMAINS,
    )
    pipeline = ContentPipeline(settings)
    state = await pipeline.run(
        DEMO_REQUEST, notify=lambda node, event: print(node, event, flush=True)
    )
    record = public_state(state)
    save_run(output, record, replace=False)
    print(
        json.dumps(
            {
                "status": state["status"],
                "model": state["execution"]["requested_model"],
                "review_attempts": state["review_attempts"],
                "usage": usage_totals(execution_calls(record)),
                "output": str(output),
                "errors": [error.message for error in state["errors"]],
            },
            ensure_ascii=False,
        )
    )
    return 0 if state["status"] == "succeeded" else 1


def main() -> int:
    parser = argparse.ArgumentParser(description="运行真实科技类集成验证并保存独立结果")
    parser.add_argument("--output", type=Path, default=ROOT / "runs" / "optimized_real_run.json")
    args = parser.parse_args()
    try:
        return asyncio.run(run(args.output))
    except (ValidationError, ValueError, OSError) as exc:
        print(f"集成验证无法完成（{type(exc).__name__}）。请检查本地配置与输出路径。")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
