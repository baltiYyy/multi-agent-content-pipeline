"""Validate the captured live artifact through the same production contracts and rules."""

import argparse
from datetime import UTC, datetime
from pathlib import Path

from content_pipeline.agents import check_script_rules
from content_pipeline.config import Settings
from content_pipeline.models import DistributionResult, ReviewResult, ScriptResult, TopicResult
from content_pipeline.run_data import execution_calls, load_run, save_run

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description="核对真实科技演示结果")
    parser.add_argument("run", nargs="?", type=Path, default=ROOT / "runs" / "real_run.json")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = load_run(args.run.read_bytes())
    if result["status"] != "succeeded":
        print(f"运行状态为 {result['status']}，未生成完整的成功结果。")
        return 1
    topic = TopicResult.model_validate(result["topic"])
    script = ScriptResult.model_validate(result["script"])
    reviews = [ReviewResult.model_validate(r) for r in result["reviews"]]
    rules = check_script_rules(script, topic, Settings(_env_file=ROOT / ".env"))
    distribution = (
        DistributionResult.model_validate(result["distribution"])
        if result["distribution"]
        else None
    )
    checks = {
        "pipeline_succeeded": result["status"] == "succeeded",
        "deepseek_real_model": result["execution"]["provider"] == "deepseek"
        and {c["model"] for c in execution_calls(result) if c.get("model")}
        == {result["execution"]["requested_model"]},
        "tavily_real_sources": topic.search.provider == "tavily"
        and topic.search.mode == "real"
        and all(not s.is_mock for s in topic.search.sources),
        "all_business_outputs_real": topic.generation_mode == script.generation_mode == "real"
        and all(r.evaluation_mode == "real" for r in reviews)
        and bool(distribution and all(p.generation_mode == "real" for p in distribution.plans)),
        "sixty_seconds": script.total_duration_seconds == 60
        and sum(s.duration_seconds for s in script.shots) == 60,
        "script_rules_passed": not rules,
        "review_passed": reviews[-1].status == "PASS",
        "three_platforms_present": bool(
            distribution
            and {p.platform for p in distribution.plans} == {"抖音", "小红书", "Bilibili"}
        ),
        "platform_titles_differ": bool(
            distribution and len({p.title for p in distribution.plans}) == 3
        ),
        "platform_formats_differ": bool(
            distribution and len({p.content_format for p in distribution.plans}) == 3
        ),
        "plan_only": bool(distribution and not distribution.published),
        "no_human_override": not result["human_decisions"],
    }
    report = {
        "generated_at": datetime.now(UTC).isoformat(),
        "run_id": result["run_id"],
        "passed": all(checks.values()),
        "checks": checks,
        "rule_issues": rules,
        "review_attempts": result["review_attempts"],
        "shot_count": len(script.shots),
        "shot_metrics": [
            {
                "shot_number": s.shot_number,
                "seconds": s.duration_seconds,
                "dialogue_characters": len(s.dialogue),
                "characters_per_second": round(len(s.dialogue) / s.duration_seconds, 2),
            }
            for s in script.shots
        ],
        "source_ids": topic.source_ids,
        "scope": "协议与机械检查；新闻事实支持、来源日期和内容质量另见人工复核说明。",
    }
    if args.output:
        save_run(args.output, report)
    print(f"{result['run_id']} — {sum(checks.values())}/{len(checks)} 项通过")
    for label, valid in checks.items():
        if not valid:
            print(f"未通过：{label}")
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
