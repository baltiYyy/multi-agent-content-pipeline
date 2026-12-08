# 架构与接口协议

本项目模拟内容团队的文本与分镜生产。LangChain 负责 Prompt、结构化输出和搜索 Tool；LangGraph 负责节点调度、状态合并、条件路由、回退和人工暂停。四个 Agent 各自拥有独立职责，没有额外的自主工具循环。搜索由选题 Agent 确定性调用，平台适配采用真实的图并行分支。

真实模型提供商由 `LLM_PROVIDER` 明确选择。DeepSeek 路径采用官方 `ChatDeepSeek`、`DEEPSEEK_API_KEY` 与工具调用结构化输出；OpenAI 路径保留 `ChatOpenAI`。提供商配置或凭据不正确时明确失败，不使用另一提供商或 Mock 替代。模型 SDK 自带重试均关闭，统一由 ModelGateway 管理调用预算。

脚本 Prompt 按包含标点、英文和数字的字符数设置每秒不超过4字符的生成预算；审核代码的6字符/秒拒绝上限保持不变。修改时优先解决最新审核中的阻断项并重新核算所有镜头，避免为补充说明而让其他镜头再次超限。此约束来自真实集成中捕获的口播密度问题。

## 工作流

```mermaid
flowchart TD
    Start([START]) --> Topic[Topic Agent：搜索工具 → 选题]
    Topic -->|成功| Script[Script Agent：分镜生成 / 按反馈修改]
    Script -->|Schema 通过| Review[Review Agent：确定性规则 + 六维评估]
    Review -->|REJECT 且本轮次数小于上限| Script
    Review -->|PASS| Fan[Distribution Agent：并行分发适配]
    Review -->|REJECT 且达到上限，human 模式| Prepare[记录 awaiting_human]
    Review -->|REJECT 且达到上限，fail 模式| Failed[记录失败]
    Prepare --> Human{{人工节点 interrupt：脚本 + 全部审核历史}}
    Human -->|approve：确定性规则仍须通过| Fan
    Human -->|revise：有反馈且追加轮数未满| Reset[保存人工意见，重置本轮计数]
    Reset --> Script
    Human -->|abort| Cancel[取消]
    Human -->|追加轮数超限 / 规则仍失败| Failed
    Fan --> Douyin[抖音适配]
    Fan --> Red[小红书适配]
    Fan --> Bili[Bilibili 适配]
    Douyin --> Join[等待三分支汇合，按请求顺序整理]
    Red --> Join
    Bili --> Join
    Join -->|请求的平台全部成功| Success[生成方案；published=false]
    Join -->|任一请求平台失败| Failed
    Topic -->|工具 / 模型 / 协议错误| Failed
    Script -->|模型 / 协议错误| Failed
    Review -->|模型 / 协议错误| Failed
    Success --> End([END])
    Failed --> End
    Cancel --> End
```

未请求的平台分支立即返回空更新；汇合仍等待三个固定分支结束。各分支只写 reducer 字段，避免并行争写 `status`。通过屏障式测试验证三次模型调用实际重叠，而非只依赖流程图。

## 数据协议 1.0

业务模型均为 Pydantic v2，拒绝额外字段，清理字符串首尾空白并验证必填文本。关键字段通过结构化对象传递，没有自然语言关键字段解析。`Draft` 是模型生成协议，`Result` 由代码补充受控元数据，防止模型编造关联 ID、执行时间或来源信息。

| 协议 | 核心字段及约束 |
|---|---|
| `ContentRequest` | category、brief、audience、duration_seconds（15–300 秒）、platforms（非空、唯一、限定三平台） |
| `SearchInput` / `SearchBundle` | category/query；provider、mode、searched_at、sources；空搜索结果明确失败 |
| `Source` | source_id、title、url、snippet、published_at、retrieved_at、is_mock；模拟标记与搜索模式一致 |
| `TopicDraft` / `TopicResult` | title、target_audience、expected_heat、heat_basis、recommendation_reason、core_idea、source_ids；Result 增加 category、推荐时长、完整搜索记录和 generation_mode |
| `Shot` | shot_number、visual、dialogue、duration_seconds、bgm、transition、purpose；镜头号连续，必填字段完整 |
| `ScriptDraft` / `ScriptResult` | title、target_audience、total_duration_seconds、hook、ending、shots、factual_source_ids；时长和严格一致；Result 增加 revision、generation_mode |
| `ReviewAssessment` / `ReviewResult` | 六维评分、issues、suggestions、overall_reason；Result 增加 PASS/REJECT、rule_issues、attempt、script_revision、evaluation_mode |
| `PlatformDraft` / `PlatformPlan` | title、description、tags、publishing_advice、content_format；Plan 的 platform 与 generation_mode 由代码写入 |
| `DistributionResult` | plans、approval、mode=plan_only、published=false；只在全部请求平台完成后产生 |
| `HumanDecision` / `HumanRecord` | action=approve/revise/abort、reviewer、feedback；修改必须有意见；Record 增加时间和脚本版本 |
| `ErrorInfo` | node、kind、message、attempts、created_at；业务审核拒绝不属于 API 错误 |
| `TraceEvent` | node、action、attempts、detail、created_at；成功事件保留实际调用次数 |

四类业务 `Result` 均携带 `run_id`、`schema_version=1.0`、UTC `created_at`。Source 的 `published_at` 保留搜索服务原始日期文本，`retrieved_at` 是系统检索时间，两者不能混用。原始模型输出和 HTTP 响应不写入错误信息，以免带出凭据或服务端敏感内容。

选题引用必须属于实际检索结果；脚本来源必须属于选题来源。引用校验仅证明来源 ID 可追踪，不能证明来源可信或断言得到来源支持。真实搜索只代表一周内新闻检索线索，不声称是平台热榜。

### PipelineState

`PipelineState` 为 LangGraph `TypedDict`，其中业务值是经过校验的 Pydantic 对象：

- 业务数据：request、topic、script、distribution、scripts（全部版本）、reviews（全部审核）。
- 执行控制：run_id、schema_version、started_at、status、review_attempts、review_in_cycle、human_revisions、approval。
- 人工输入与审计：human_feedback、human_decisions。
- 并行追加字段：platform_plans、errors、events 使用 `operator.add` reducer。节点只提交增量，不原地修改共享对象。

status 取值为 running、awaiting_human、succeeded、failed、cancelled。`review_attempts` 是单次运行内已完成的自动审核总数；`review_in_cycle` 在人工要求追加修改时归零；模型重试不增加内容审核次数。

## 审核默认规则

这是当前工程的默认方案，**并非导师指定的正式评分标准**。

1. Pydantic 阻止缺字段、非法时长、镜头号不连续、总时长不匹配的对象进入 State。
2. 审核代码检查选题/受众一致、需求总时长、来源集合、每镜头默认 2–20 秒、台词密度不超过每秒 6 字符。密度仅是粗略预警，不能代替配音测量。
3. LLM 按 relevance、structure、logic、pacing、audience、facts_safety 六维给 0–5 分，默认各维至少 3 分。任一低分、有实质问题或确定性规则失败，即 REJECT。评分达标且 issues 为空时，可选 suggestions 随 PASS 结果保留，不单独触发修改循环。
4. REJECT 后，Script Agent 收到当前脚本、最近一轮的去重问题与建议、已引用事实片段，以及有关的人工反馈。旧版本可在运行记录回看。低分却缺少修改建议时，代码补充对应维度。

## Agent 输入与 Token 记录

| 节点 | 传给模型的内容 |
|---|---|
| Topic | 创作需求、各候选来源的 ID、标题、URL、发文日期、来源模式及清洗后的原文片段 |
| Script | Brief、选题标题、受众、创意、目标时长、已引用原文。修订时加入当前版本及最新意见 |
| Review | Brief、精简选题、当前分镜、已引用原文、确定性规则问题和评分阈值 |
| Distribution | 已通过脚本的台词、画面、时长、开场与结尾、目标平台和脚本引用元数据 |

Tavily 的 Markdown 正文只在搜索适配器内用于选段。清洗去掉链接地址、菜单项、Cookie 提示、页脚和重复文本，并按标题、查询、Tavily 相关片段和限定条件排序。每条最多 3,200 字符，保留原顺序和出处。结果仅保存选段和原文本长度。来源 ID 仍由搜索适配器生成。创作输入和来源只作为数据传入，平台适配以通过的脚本为事实边界。

ModelGateway 记录每次尝试的角色、平台、调用用时、结果和服务商返回的 input/output/total tokens。结构化解析失败仍可记录该次模型响应的用量。未收到读数时保存 null。多平台并行各有记录，人工恢复累加同一次任务的调用和实际执行时间。等待人工的时间不计入执行耗时。历史文件的旧格式提供总量和逐次基本用量。

CLI 和 Streamlit 共同使用 ContentPipeline.run、resume 和 JSON 导出格式。成功导出以 distribution.plans 提供平台结果，失败导出可以展示仍有效的部分草案。Streamlit 用 LangGraph tasks 流标记实际开始、成功、拒绝及失败，最终分镜和指标来自图输出。下载文件可用于回看已有结果。

## 失败、重试和终止

| 情况 | 行为 |
|---|---|
| 模型超时、连接错误、429、5xx | 默认最多 3 次总调用，线性短退避；SDK 自带重试关闭 |
| 结构化生成 Schema 失败 | 同一模型预算内重新生成，附通用校验反馈 |
| 401、403、其他不可重试模型状态 | 立即返回 model 错误 |
| 搜索超时、连接错误、429、5xx | 默认最多 2 次总调用；真实失败不静默转 Mock |
| 空搜索结果 | 在工具总调用预算内重试；仍为空则返回明确 tool 错误 |
| 畸形搜索响应、其他 HTTP 错误 | 返回 tool 错误，停止下游 |
| 选题未知来源等生成后的业务协议失败 | 返回 schema 错误并结束，不把错误引用带往下游 |
| 内容不通过 | 最多 3 次自动审核；默认人工暂停，可配置直接失败 |
| 平台适配部分失败 | 保留已生成的局部草案，但整体 failed，distribution 不产生 |

不捕获程序缺陷等所有异常：未知编程错误会暴露，避免伪装成可恢复 API 故障。`attempts` 表示总调用次数，配置值包含首次调用。recursion_limit 根据内容审核和人工追加轮数上界计算，作为 LangGraph 的最后约束。

## 人工介入与恢复

触发条件：某一自动审核轮已达到 max_review_attempts，且仍 REJECT。先独立写入 awaiting_human，再进入 `interrupt`。中断载荷包含 run_id、当前脚本、完整审核历史、允许操作和决策 JSON Schema。

- approve：记录 human_override，保留原自动拒绝记录，重新检查确定性规则，通过后才生成分发方案。
- revise：必须给反馈；默认最多追加 1 轮，每轮仍最多 3 次自动审核。总审核最多 6 次。
- abort：记录 cancelled 并结束。

恢复必须在**同一 `ContentPipeline` 实例**上，以原 run_id 调用 `resume`；内部使用 `Command(resume=...)`。无效决策在恢复前校验，检查点保持可用。人工节点在恢复时重新执行，因此 `interrupt` 之前不写副作用。

项目采用 `InMemorySaver`。CLI `--interactive` 可在同进程完成暂停与继续。Streamlit 保留当前浏览器会话的待审任务和实例，每次执行重新创建当前事件循环使用的模型连接。导出 JSON 可回看结果，恢复入口由持有同一个内存检查点的会话提供。退出进程后检查点释放。

## 参考文档

- [LangGraph Graph API](https://docs.langchain.com/oss/python/langgraph/graph-api)
- [LangGraph Interrupts](https://docs.langchain.com/oss/python/langgraph/interrupts)
- [LangGraph Streaming](https://docs.langchain.com/oss/python/langgraph/streaming)
- [LangChain ChatOpenAI 结构化输出](https://docs.langchain.com/oss/python/integrations/chat/openai)
- [Tavily Search HTTP API](https://docs.tavily.com/documentation/api-reference/endpoint/search)

实现按安装环境中实际稳定版本验证，完整版本记录见 requirements-lock.txt。
