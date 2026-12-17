"""Deterministic offline backend for contracts/control flow, not LLM quality evidence."""

import math

from .search import MOCK_ANGLES


class MockModel:
    mode = "mock"

    def __init__(self, scenario: str = "pass"):
        self.scenario = scenario

    def output(self, role: str, payload: dict) -> dict:
        if role == "search_plan":
            category = payload["category"]
            return {
                "intents": [
                    {"kind": kind, "query": f"{category} {subject}", "reason": subject}
                    for kind, subject in list(payload["intent_kinds"].items())[:3]
                ]
            }
        if role == "topic":
            request = payload["request"]
            category = request["category"]
            angle, detail = MOCK_ANGLES.get(
                category,
                (f"{category}的入门清单", "用具体操作演示入门步骤"),
            )
            return {
                "title": f"{angle}：一个可实践的小方法",
                "target_audience": request["audience"],
                "expected_heat": "medium",
                "heat_basis": "模型模拟估计：具体问题与可演示步骤可能便于理解，非平台统计。",
                "recommendation_reason": (
                    f"围绕{category}的日常需求，用可拍摄的步骤降低理解门槛。"
                ),
                "core_idea": detail,
                "source_ids": [payload["search"]["sources"][0]["source_id"]],
            }
        if role == "script_segment_timing":
            shots = payload["shots"]
            delta = payload["duration_seconds"] - sum(shot["duration_seconds"] for shot in shots)
            first = shots[0]
            return {
                "duration_updates": [
                    {
                        "local_index": 1,
                        "duration_seconds": first["duration_seconds"] + delta,
                    }
                ]
            }
        if role == "script_outline":
            first = payload["first_chapter"]
            return {
                "continuity": "使用同一桌面、对象和时间线，按步骤依次演示。",
                "chapters": [
                    {
                        "title": f"第 {index} 段",
                        "goal": f"完成步骤 {index} 并交代结果",
                        "duration_weight": 2 + index % 3,
                    }
                    for index in range(first, first + payload["chapter_count"])
                ],
            }
        if role in {"script", "script_segment"}:
            topic = payload["topic"]
            duration = payload.get("duration_seconds", topic["recommended_duration_seconds"])
            category = topic["category"]
            angle = topic.get("core_idea") or payload["chapter"]["goal"]
            count = max(3, math.ceil(duration / 10))
            base, rest = divmod(duration, count)
            lines = [
                f"{category}从哪开始？看这个小方法。",
                "先准备要演示的物品，记录当前状态。",
                "接着逐步操作，每次只改变一个条件。",
                "观察前后差异，把关键步骤写在字幕里。",
                "按照自己的场景调整，不确定的先查资料。",
            ]
            shots = []
            revised = bool(payload.get("review_feedback") or payload.get("human_feedback"))
            for index in range(count):
                last = index == count - 1
                ending = last and payload.get("chapter_index") == payload.get("chapter_count")
                line = "你会怎样应用？在评论区分享你的方法。" if ending else lines[index % 5]
                shots.append(
                    {
                        "shot_number": index + 1,
                        "visual": (
                            f"{angle}；桌面近景演示第{index + 1}步，字幕标注操作。"
                            if not ending
                            else "镜头拉回全景，展示步骤清单并留出评论问题。"
                        ),
                        "dialogue": line,
                        "duration_seconds": base + (index < rest),
                        "bgm": "轻节奏纯音乐，使用已授权素材并压低至人声下方",
                        "transition": "动作匹配切换" if not ending else "渐隐结束",
                        "purpose": "建立问题"
                        if index == 0
                        else ("引导互动" if ending else "演示步骤"),
                    }
                )
                if revised and not ending:
                    shots[-1]["visual"] += "补充修改：手部特写展示操作前后状态，字幕标出本步动作。"
            if role == "script_segment":
                index = payload["chapter_index"]
                if payload["previous_exit"]:
                    shots[0]["visual"] = f"承接{payload['previous_exit']}。{shots[0]['visual']}"
                return {
                    "shots": shots,
                    "exit_context": f"第 {index} 段已完成并保留操作对象",
                    "factual_source_ids": topic["source_ids"],
                }
            return {
                "title": topic["title"],
                "target_audience": topic["target_audience"],
                "hook": lines[0],
                "ending": shots[-1]["dialogue"],
                "shots": shots,
                "factual_source_ids": topic["source_ids"],
            }
        if role in {"review", "review_long"}:
            reject = self.scenario == "always_reject" or (
                self.scenario == "reject_once" and payload["script"]["revision"] == 1
            )
            names = ["relevance", "structure", "logic", "pacing", "audience", "facts_safety"]
            return {
                "dimensions": [
                    {
                        "dimension": name,
                        "score": 2 if reject else 4,
                        "reason": "模拟审核：需加强操作说明" if reject else "模拟审核：模板完整",
                    }
                    for name in names
                ],
                "issues": [f"模拟问题：第{payload['script']['revision']}项演示步骤不够具体"]
                if reject
                else [],
                "verified_resolutions": [
                    {"issue_id": item["id"], "evidence": "离线样例中已核验此步骤。"}
                    for item in payload.get("prior_blockers", [])
                ],
                "suggestions": ["为每步增加画面和字幕说明"] if reject else [],
                "overall_reason": "离线控制流测试结果，不代表真实内容质量。",
            }
        platform = payload["platform"]
        category = payload["category"]
        script = payload["approved_script"]
        title = script["title"]
        hook = script["hook"]
        formats = {
            "抖音": "竖屏演示，开场直接呈现问题",
            "小红书": "竖屏清单配图文笔记",
            "Bilibili": "步骤演示配章节说明",
        }
        return {
            "title": f"{category}实用清单｜{title}",
            "description": f"{hook} 本条为模拟素材生成的分发草案，待人工核对。",
            "tags": [category, "实用方法", "步骤演示"],
            "publishing_advice": "先小范围测试不同发布时间，依据真实反馈再调整；尚未发布。",
            "content_format": formats[platform],
        }

    async def ainvoke(self, role: str, schema: type, payload: dict):
        # ModelGateway validates fixture and provider outputs through the same schema.
        return self.output(role, payload)
