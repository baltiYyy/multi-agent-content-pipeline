# 架构与协作协议

## 编排、依赖与 Shared Memory

`workflow.py` 负责 LangGraph 节点、条件边、检查点与运行审计。它接受 `PipelineServices`，也兼容既有的 `backend`、`search_provider` 注入参数。`services.py` 负责装配 Mock 或真实模型、结构化调用网关、搜索适配器及会话生命周期。Agent 接收 `StructuredModel` 协议，可独立替换各自的实现。模型凭据和 HTTP 客户端留在适配器中。

`PipelineState` 是按 `run_id` 隔离的任务级 Shared Memory。类型化业务记录包含 `request`、检索计划、证据与排序、选题、脚本版本、审核历史、人工决定、改稿任务、分发草案和状态。节点从中取所需字段并交给 Agent，Agent 返回业务结果，Graph 节点提交状态。并行分支通过 reducer 合并事件、错误和平台草案。导出后可回看历史 JSON，恢复需要同一控制台会话或同一 Python 实例里的 `InMemorySaver` 检查点。跨运行长期记忆和向量数据库不在本实现中。

| Agent | 读取 | 写入与独立能力 |
|---|---|---|
| Topic | 品类、Brief、受众、目标时长 | 先生成 `SearchPlan`，按意图并发查找来源，清洗、去重、排序并校验引用 ID。计划、检索与选题各自落检查点 |
| Script | 精简选题、引用证据、目标时长与当前改稿任务引用的脚本及反馈 | 写入下一份 `ScriptResult`，校验镜头号和时长合计，完成对应改稿交接 |
| Review | Brief、当前脚本、引用证据、确定性规则和阈值 | 合并本地规则与六维审核，标注严重问题，保存 `ReviewResult`；驳回时建立改稿任务并更新候选 |
| Distribution | 已通过或经明确人工批准的脚本、目标平台和引用元数据 | 运行独立平台适配分支，校验请求平台与输出一一对应，按请求顺序汇总草案 |

`RevisionTask` 用 `review_attempt` 指向审核记录，`base_revision` 指向审核所评脚本，人工任务另存 `human_decision_index`。Script 只消费当前未完成任务，把新脚本与 `result_revision` 同步写回。审核反馈、人工意见和版本正文各自保持一份，任务只保留关联。审核未通过时，自动流程不会分发。人工批准仍须通过确定性规则，原自动审核结果保留。

~~~mermaid
flowchart TD
    Start([START]) --> Plan["Topic · 规划意图"]
    Plan --> Retrieve["Topic · Tavily 并发检索与 Top-N"]
    Retrieve --> Topic["Topic · 选题与出处"]
    Topic --> Script["Script · 编写或修改"]
    Script --> Review["Review · 本地校验与六维评估"]
    Review -->|PASS| Fan["Distribution · 并行适配"]
    Review -->|REJECT，仍有次数| Task["RevisionTask · 关联审核与脚本版本"]
    Task --> Script
    Review -->|REJECT，达到上限| Candidate["保留 NOT_APPROVED 最佳稿"]
    Candidate -->|human| Human{"人工处理"}
    Candidate -->|fail| Failed([失败，保留产物])
    Human -->|要求修改| Task
    Human -->|批准且符合规则| Fan
    Human -->|取消| Cancelled([已取消])
    Human -.->|规则冲突或修订耗尽| Failed
    Fan -->|请求的平台均完成| End([END 成功])
    Plan -.->|模型或预算错误| Failed
    Retrieve -.->|检索或预算错误| Failed
    Topic -.->|引用或预算错误| Failed
    Script -.->|模型或预算错误| Failed
    Review -.->|模型或预算错误| Failed
    Fan -.->|任一平台或预算错误| Failed
~~~

[LangGraph 节点原图](workflow.mmd)

## 多意图检索与上下文

1. 规划器输出 3–5 个互补意图，从一手公告、技术说明、应用案例、媒体解读和限制中选择。Pydantic 检查类型及规范化查询唯一性。当前日期提供给规划器，制片指令不进入 Tavily 查询。
2. 最多三路并发。公告、案例与媒体检索使用 Tavily 新闻模式、最近一周。技术说明与限制使用通用检索，保留返回日期用于评分。每路按 `MAX_TOOL_ATTEMPTS` 有限重试，所有请求都计入 Run 次数。
3. 删除常见跟踪参数和片段、规范化主机与路径，合并常见 URL 变体，保留实际发布方链接和业务参数。去重后只保留一份正文摘录。
4. 将关键词匹配与 Tavily 相关分结合，过滤无匹配且低相关的来源。总分以相关性 60%、来源类型 18%、时效 12%、证据完整性 10% 加权。时效在 30 天内递减，缺日期时给中低分。来源类型按已知域名和路径判别，技术媒体、技术文档、发布方公告区别赋权。正文完整性由摘录长度和日期辅助判断。
5. 取可配置的 Top-N。明确要求最近一周新闻时，有效日期的新闻结果优先入选，第一条引用必须从中选择。较早的文档可以作为背景；缺少合格新闻时保留检索记录并报告失败。记录每路请求结果、来源 URL、发文日期、综合分、分项分、命中意图及筛选原因。命中官方来源只说明出处可追溯，案例所称效果仍待人工或独立证据核验。某路失败而其他路有可用证据时可继续，所有路失败或预算触发时明确终止。
6. Tavily 网页正文按现有规则清洗菜单、Cookie、页脚和重复文本，每条摘录上限 3,200 字符。选题只接收 Top-N，编导和审核只接收选题引用的证据，分发只读所需镜头及出处元数据。Mock 模拟同样的规划、检索、排序与筛选，但检索分和来源均为离线样例。

## Run 级预算

默认总 Token 45,000，累计执行 180 秒，搜索请求 8 次，每轮自动审核 3 次。配置见 [环境变量模板](../.env.example)。Streamlit 的「单次运行资源预算」和 CLI 参数可覆盖该次 Run 的上限。人工恢复沿用同一 Run 的限制和账目。

模型调用前按消息模板、序列化输入和 Schema 预估输入。估算按非 ASCII 字符 1.5 Token、ASCII 字符 0.5 Token，加 512 Token 的封装余量，并连同每角色最大输出一起预留。这个参数取自本项目已观察的请求与响应，实际用量以服务商为准。DeepSeek 请求携带实际输出上限。并行平台分支可同时使用已获配额；空间暂时不足时等待其他调用结算，再按剩余容量发起请求。响应返回后释放预留，结构化解析失败也计入。无用量的真实调用保留预算估算并单独计数。Mock 无真实服务商 Token 读数，搜索次数与时长仍受限。

每次请求、等待配额及重试退避都受累计执行时限约束。人工暂停再恢复时继续累计，等待操作的时间不计入。预算终止的状态为 `failed`，错误分别记录为 `budget_tokens`、`budget_time` 或 `budget_search`，并保留已完成阶段。服务商计量只能在响应后核实，实际用量超出估算时可能小幅越界。达到上限后停止后续请求，已发送的外部请求由服务商处理。

可用余额等于上限减去服务商已报告用量、在途预留和未报告请求保留额度，最低显示为零。每次模型请求持有独立预留，结算时一次性释放，用量缺失的已发送请求才保留额度。`execution.budget` 记录触发节点、当前及峰值在途预留以及可用余额。发送前因 Token 预算被拦截时，`token_block` 记录输入估算和最低输出需求。Streamlit 分开展示审核退回与预算停机。Review 只收到当前稿，省略与选题或首尾镜头相同的字段，保留有差异的文本和事实证据。

## 审核与候选稿

脚本验证包括原选题标题和受众、总目标时长、分镜顺序、时长范围、引用 ID 与每秒 6 字符的口播密度上限。审核从相关性、结构、逻辑、节奏、受众与事实安全评分。任何阻断问题或低于阈值的维度都会驳回，可选建议仍能在通过时保留。

每次驳回后在已审核的脚本中重算候选。先看是否同时满足事实安全阈值且没有严重或确定性问题，再看事实安全分、严重问题数、阻断问题数和其余五维总分；同分时保留较早审核的版本。候选记录只引用脚本版本与审核轮次，导出时由 JSON 和 Markdown 一并提供对应审核、评分、修改建议及未解决风险。自动通过时清除候选标记；人工处理失败或取消保留原候选。显式人工批准检查的是当前脚本，历史未通过候选保留原标签。

## 编导交付物与历史兼容

`deliverables.py` 由同一结构化脚本生成累计起止秒数，供页面比例条、分镜 CSV、XLSX 和 Markdown 共用。素材类型按画面关键词辅助归类，共用 BGM 合并镜头号；清单包含制作建议、授权、事实核验与待准备状态。CSV 使用 UTF-8 BOM，XLSX 包含分镜与素材两张表。ZIP 同时包含分镜 CSV、XLSX、素材 CSV、脚本 Markdown 和原始 Run JSON。导出不调用模型。

历史 JSON 可以继续打开，旧记录缺少的规划、预算及交接不补造。公开仓库保留验证摘要与界面截图，完整真实 Run、导出文件和本机密钥留在本地。

参考 [LangGraph Graph API](https://docs.langchain.com/oss/python/langgraph/use-graph-api)、[DeepSeek Chat Completions](https://api-docs.deepseek.com/api/create-chat-completion/)、[Tavily Search](https://docs.tavily.com/documentation/api-reference/endpoint/search)。
