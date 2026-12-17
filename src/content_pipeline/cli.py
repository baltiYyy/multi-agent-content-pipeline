import argparse
import asyncio
import json
from pathlib import Path

from pydantic import ValidationError

from .config import Settings, VideoDurationError
from .deliverables import budget_delivery_files, delivery_details, production_zip
from .evaluation import evaluate
from .models import BudgetDelivery, ContentRequest, HumanDecision
from .run_data import public_state, save_run
from .workflow import ContentPipeline


def parser() -> argparse.ArgumentParser:
    root = argparse.ArgumentParser(description="四 Agent 内容生产；默认离线 Mock，不会真实发布")
    commands = root.add_subparsers(dest="command", required=True)
    for name in ("run", "evaluate"):
        command = commands.add_parser(name)
        command.add_argument("--llm-mode", choices=["mock", "real"])
        command.add_argument("--search-mode", choices=["mock", "tavily"])
        command.add_argument("--llm-provider", choices=["openai", "deepseek"])
        command.add_argument(
            "--max-run-tokens", type=int, help="覆盖按目标视频时长推荐的单次 Run Token 上限"
        )
        command.add_argument(
            "--max-run-seconds", type=float, help="覆盖按目标视频时长推荐的单次 Run 执行秒数"
        )
        command.add_argument("--max-search-calls", type=int)
        command.add_argument("--search-top-n", type=int)
        command.add_argument(
            "--max-review-attempts", type=int, help="覆盖按目标视频时长推荐的每轮自动审核上限"
        )
        command.add_argument("--output", type=Path, default=Path("runs") / f"{name}.json")
        if name == "run":
            command.add_argument("--category", required=True)
            command.add_argument("--brief", default="制作实用短视频，明确事实与观点。")
            command.add_argument("--audience", default="对该品类感兴趣的普通观众")
            command.add_argument("--duration", type=int, default=60)
            command.add_argument("--platforms", nargs="+", choices=["抖音", "小红书", "Bilibili"])
            command.add_argument(
                "--scenario",
                choices=["pass", "reject_once", "always_reject"],
                default="pass",
                help="离线审核控制流场景",
            )
            command.add_argument("--on-review-limit", choices=["human", "fail"])
            command.add_argument(
                "--interactive", action="store_true", help="同进程输入人工决策并恢复"
            )
    return root


async def execute(args) -> int:
    overrides = {
        key: getattr(args, key)
        for key in (
            "llm_mode",
            "search_mode",
            "llm_provider",
            "max_run_tokens",
            "max_run_seconds",
            "max_search_calls",
            "search_top_n",
            "max_review_attempts",
        )
        if getattr(args, key) is not None
    }
    if getattr(args, "on_review_limit", None):
        overrides["on_review_limit"] = args.on_review_limit
    settings = Settings(**overrides)
    if args.command == "evaluate":
        report = await evaluate(settings)
        save_run(args.output, report)
        print(f"完成 {report['succeeded']}/{report['total']} 个品类，报告：{args.output.resolve()}")
        return 0 if report["all_mechanical_checks_passed"] else 1
    if settings.llm_mode == "real" and args.scenario != "pass":
        raise ValueError("--scenario 仅适用于 Mock 模型")
    request_args = {
        "category": args.category,
        "brief": args.brief,
        "audience": args.audience,
        "duration_seconds": args.duration,
    }
    if args.platforms:
        request_args["platforms"] = args.platforms
    request = ContentRequest(**request_args)
    recommendation = settings.recommended_budget(request.duration_seconds, len(request.platforms))
    limits = settings.effective_budget(recommendation)
    print(
        f"Run 资源上限 {limits.tokens:,} Token / {limits.seconds:g} 秒 / "
        f"每轮自动审核 {limits.review_attempts} 次"
        f"（按 {request.duration_seconds} 秒目标推荐 "
        f"{recommendation.tokens:,} Token / {recommendation.seconds:g} 秒 / "
        f"{recommendation.review_attempts} 次自动审核）",
        flush=True,
    )
    plan = recommendation.plan
    print(
        f"推荐依据 {plan.method} · {plan.estimated_chapters} 章 / "
        f"{plan.estimated_review_calls} 次首轮审核调用 / {plan.platforms} 个平台"
        + (" · 历史样本范围外推" if plan.extrapolated else ""),
        flush=True,
    )
    pipeline = ContentPipeline(settings, mock_scenario=args.scenario)
    state = await pipeline.run(request)
    save_run(args.output, public_state(state))
    while state["status"] == "awaiting_human" and args.interactive:
        print(
            "等待人工审核。输入 JSON，例如 "
            '{"action":"revise","reviewer":"mentor","feedback":"请增加演示细节"}'
        )
        try:
            # Blocking terminal input runs off the event loop.
            raw = await asyncio.to_thread(input, "> ")
            decision = HumanDecision.model_validate(json.loads(raw))
        except (ValueError, ValidationError):
            print("决策格式无效，请按 Schema 重试。")
            continue
        state = await pipeline.resume(state["run_id"], decision)
        save_run(args.output, public_state(state))
    print(
        f"状态：{state['status']}；审核次数：{state['review_attempts']}；"
        f"结果：{args.output.resolve()}"
    )
    budget = state["execution"]["budget"]
    if state["review_stop_reason"]:
        print(f"自动审核停止原因：{state['review_stop_reason']}")
    if reason := budget["termination"]:
        actual = budget["reported_tokens"]
        actual_label = "未记录" if actual is None else f"{actual:,}"
        print(
            f"资源限制：{reason}，触发节点 {budget['termination_node']}。"
            f"实际消耗 {actual_label}，在途预留 {budget['reserved_tokens']:,}，"
            f"未报告保留 {budget['unreported_reserved_tokens']:,}，"
            f"可用 {budget['remaining_tokens']:,} Token。阶段性结果已保存。"
        )
        if block := budget["token_block"]:
            print(f"被拦截请求至少需要预留 {block['required_tokens']:,} Token。")
    if "delivery" in state:
        delivery = BudgetDelivery.model_validate(state["delivery"])
        print("\n".join(delivery_details(delivery)))
        bundle = production_zip(budget_delivery_files(public_state(state)))
        archive = args.output.with_name(f"{args.output.stem}.incomplete.zip")
        try:
            with archive.open("xb") as file:
                file.write(bundle)
        except FileExistsError:
            # Preserve the earlier hand-off when the destination JSON is reused.
            archive = archive.with_name(f"{args.output.stem}.{state['run_id']}.incomplete.zip")
            with archive.open("xb") as file:
                file.write(bundle)
        print(f"降级交付包：{archive.resolve()}")
    if state["status"] == "awaiting_human":
        print(
            "内存检查点将在进程退出时释放；需继续审核时请使用 --interactive 或 Python 同实例 API。"
        )
        return 2
    return 0 if state["status"] == "succeeded" else 1


def main() -> int:
    args = parser().parse_args()
    try:
        return asyncio.run(execute(args))
    except VideoDurationError as exc:
        print(str(exc))
        return 1
    except (ValueError, ValidationError) as exc:
        # Never print Pydantic input values or SecretStr validation context.
        print(f"配置或输入无效（{type(exc).__name__}）。请检查参数、.env 与 .env.example。")
        return 1
    except (EOFError, KeyboardInterrupt):
        print("用户结束交互，内存检查点已释放。")
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
