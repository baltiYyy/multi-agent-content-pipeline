# Multi-Agent Content Production Pipeline

用四个 Agent 模拟短视频内容团队的选题、编导、审核与分发流程。输入创作 Brief、目标受众、时长和平台，即可得到带来源的选题、逐镜脚本、审核记录和平台运营草案。目标时长默认支持 15–1,800 秒，上限可配置。项目提供 Streamlit 控制台和共享同一工作流的 CLI。

## 核心功能

| Agent | 职责 |
|---|---|
| Topic Agent | 按品类规划 3–5 个检索意图，分路调用 Tavily，应用来源白名单并从 Top-N 策划选题 |
| Script Agent | 90 秒以内单次生成，较长脚本按内容加权规划章节并逐段生成，接收指定版本及审核反馈改稿 |
| Review Agent | 校验引用、时长和口播密度，给出六维评分、严重问题及改稿任务 |
| Distribution Agent | 并行生成抖音、小红书、Bilibili 草案，汇合同一批准脚本的方案 |

LangGraph 的任务级 Shared Memory 保存 Brief、检索依据、脚本版本、审核和交接。Graph 接收注入的 Agent 服务，模型网关和搜索适配器由组合入口装配。自动审核达到次数上限或检测到连续两轮严重问题未改善时，默认暂停等候人工。最佳未通过候选稿保留为 `NOT_APPROVED`，可连同审核意见下载。

## 技术栈

| 技术 | 用途 |
|---|---|
| Python 3.11+、Pydantic | 运行环境、配置和结构化数据校验 |
| LangChain、DeepSeek | 提示词、模型调用和结构化输出 |
| LangGraph | 四 Agent 编排、条件分支、并行分发和中断恢复 |
| Tavily | 按检索意图查询新闻或通用资料，提供可追溯来源 |
| Streamlit、pytest | 可视化控制台、自动化测试与 AppTest |

## 系统架构

~~~mermaid
flowchart TD
    Start([START]) --> Plan["Topic · 规划多意图"]
    Plan --> Retrieve["品类白名单 · 并发检索 · Top-N"]
    Retrieve --> Topic["Topic · 绑定来源与选题"]
    Topic --> Script["Script · 单段或大纲与逐段编写"]
    Script --> Review["Review · 六维、必要时分窗和全局复核"]
    Review -->|通过| Distribution["Distribution Agent"]
    Review -->|REJECT，允许继续| Revise["按定位修订章节 · 保留其他章节"]
    Revise --> Script
    Review -->|REJECT，达到上限或未收敛| Candidate["保留最佳 NOT_APPROVED 候选"]
    Candidate --> Limit{"自动审核停止策略"}
    Limit -->|human| Human["Human Review"]
    Limit -->|fail| Failed([停止 · 保留有效产物])
    Human -->|批准且符合规则| Distribution
    Human -->|要求修改| Revise
    Human -->|取消| Cancelled([已取消])
    Human -.->|违反规则或达到人工修改上限| Failed
    Distribution -->|全部平台完成| Success([END 成功])
    Plan -.->|生成或预算终止| Failed
    Retrieve -.->|检索或预算终止| Failed
    Topic -.->|生成失败| Failed
    Script -.->|生成失败| Failed
    Revise -.->|修改失败| Failed
    Review -.->|调用失败| Failed
    Distribution -.->|任一平台失败| Failed
    Budget["章节成本推荐 · Token 与时长上限"] -.-> Script
    Budget -.-> Review
    Review -.-> Memory["Shared Memory · 脚本版本、审核与交接"]
    Failed -.->|预算终止或可处理异常| Incomplete["INCOMPLETE · 交付清单与下载"]
~~~

数据协议、重试策略和检查点详见 [架构文档](docs/architecture.md)。[工作流原图](docs/workflow.mmd) 由 LangGraph 导出。

## 项目界面

![60 秒真实任务回放的 Streamlit 控制台](docs/assets/dashboard.png)

首页与审核页回放最新 60 秒 DeepSeek Flash + Tavily 成功记录，展示两次改稿和第三轮通过。分镜图保留此前 120 秒分章示例。降级交付图回放历史 Token 预检停机，展示未审核版本、最佳候选和 ZIP 下载。

<details>
<summary>120 秒分镜、章节与时间轴</summary>

![120 秒分镜、章节与比例时间轴](docs/assets/storyboard.png)

</details>
<details>
<summary>60 秒审核分级与跨轮问题追踪</summary>

![60 秒审核历史、Major 与 Minor 分级和问题编号](docs/assets/review.png)

</details>
<details>
<summary>降级交付与 ZIP 下载</summary>

![历史预算中断后的降级交付清单与下载入口](docs/assets/degradation.png)

</details>

## 长视频生成与审核

- 目标时长默认支持 15–1,800 秒，可用 `MAX_VIDEO_SECONDS` 调整。超过 90 秒时按内容结构分章，章节目标时长可不同。程序统一编号，从镜头时长累计实际总时长和时间轴，并校验是否符合目标。
- 长稿超过 300 秒或镜头文本超过 24,000 字符时，由审核窗口覆盖全部镜头，再检查全片结构、术语及叙事衔接。能定位为局部问题时，仅重写相关章节。预算中断时保留完整旧稿、已完成的连续章节、已有审核及候选稿。
- 审核完成后，每个脚本版本计一次业务审核。生成一份新完整稿计一次内容修订。Schema 重试计入模型调用和资源账目。人工要求修改后开启新的自动审核周期，沿用本 Run 原预算和累计账目。
- 审核按影响区分 Critical、Major、Minor。前两级阻断交付，Minor 作为可选优化保留。通过仍须满足六维最低分和既有确定性规则。
- 复审跟踪稳定的 Issue ID，标记待修复、已核验解决和回归。连续两轮阻断项与等级相同可提前转人工。局部修订优先保留无关章节和镜头，证据不足时收窄原结论。最佳未通过稿可连同审核意见下载。恢复待人工任务需要原会话内的检查点。

科技、数码、美食、旅行、旅游和教育使用各自的来源类型与检索规则，其他品类使用通用规则。排序、结构校验和事实审核共用品类白名单。详见 [架构与协作协议](docs/architecture.md)。

## 快速开始

在项目根目录运行。需要 Python 3.11 或以上。以下命令使用 Windows PowerShell，macOS / Linux 将解释器路径替换为 `.venv-pipeline/bin/python`。

~~~powershell
python -m venv .venv-pipeline
.\.venv-pipeline\Scripts\python.exe -m pip install -e ".[ui,dev]" -c requirements-lock.txt
~~~

### Mock 模式

Mock 模式可离线演示，无需配置密钥。CLI 默认生成 60 秒脚本及三个平台草案。第二条命令演示 180 秒分段脚本与自动改稿。

~~~powershell
.\.venv-pipeline\Scripts\python.exe -m content_pipeline run --category 科技 --llm-mode mock --search-mode mock --output runs/demo.json
.\.venv-pipeline\Scripts\python.exe -m content_pipeline run --category 教育 --duration 180 --llm-mode mock --search-mode mock --scenario reject_once --output runs/revision.json
~~~

### DeepSeek + Tavily 真实模式

若本地没有 `.env`，先复制 [环境变量模板](.env.example)。

~~~powershell
Copy-Item .env.example .env
~~~

在 `.env` 中填写 `DEEPSEEK_API_KEY` 和 `TAVILY_API_KEY`。`DEEPSEEK_MODEL` 可选择账号支持的模型，历史对照使用 `deepseek-v4-pro`。也可按需配置 `TAVILY_INCLUDE_DOMAINS`。保存后运行下面的命令。

~~~powershell
.\.venv-pipeline\Scripts\python.exe -m content_pipeline run --category 科技 --llm-mode real --llm-provider deepseek --search-mode tavily --duration 60 --platforms 抖音 小红书 Bilibili --output runs/live.json
~~~

CLI 会记录真实服务的执行状态和错误。密钥及原始运行文件分别通过 `.env` 和 `runs/` 保留在本地。

默认推荐量按调用结构计算。短稿计一次整稿，长稿按大纲批次和预计章节计费。审核预留覆盖首审与两轮修订复审，分发预算按所选平台数计算。

~~~text
Token / 执行秒数上限 = max(最低上限, 固定开销 + 大纲 + 初稿 + 首审 + 修订复审 + 平台适配 + 重试预留)
每轮自动审核次数 = min(12, 4 + ceil(视频秒数 / 90))
~~~

默认三个平台时，60 秒推荐 **99,500 Token / 353 秒**，180 秒推荐 **127,500 Token / 401 秒**，1,800 秒推荐 **859,500 Token / 1,994 秒**。真实样本覆盖 60、120、180 秒，范围外会显示外推标记。推荐值用于确定运行上限，实际 Token 取自服务商报告。29 份真实记录的成本拆分、各时长的对照和重放见 [预算策略](docs/budget_policy.md)。

| 预算或检索配置 | 默认 | CLI 参数 |
|---|---:|---|
| `MAX_RUN_TOKENS` | 按任务工作量推荐 | `--max-run-tokens` |
| `MAX_RUN_SECONDS` | 按任务工作量推荐 | `--max-run-seconds` |
| `MAX_SEARCH_CALLS` | 8 | `--max-search-calls` |
| `MAX_REVIEW_ATTEMPTS` | 按视频时长推荐 | `--max-review-attempts` |
| `SEARCH_TOP_N` | 3 | `--search-top-n` |
| `TOKEN_CALIBRATION_ENABLED` | `true` | 在 `.env` 中设置 |
| `TOKEN_HISTORY_DIR` | `runs` | 在 `.env` 中设置 |

Streamlit 修改视频时长或平台时会更新推荐。手填值和 CLI 参数优先，其次是显式环境值，最后是自动推荐。`RUN_BUDGET_FORMULA` 可分别配置 `tokens` 和 `seconds` 的阶段成本，旧版显式线性配置仍可读取。`REVIEW_BUDGET_FORMULA` 管理自动审核次数，`MAX_VIDEO_SECONDS` 管理目标时长上限。单轮手动审核上限支持 1–30 次。启动后沿用确定的 Run 上限。配置见 [环境变量模板](.env.example)。

例如，60 秒推荐 5 次、120–180 秒推荐 6 次、300 秒推荐 8 次，900 秒和 1,800 秒均推荐 12 次。一次业务审核对应一个完成审核的脚本版本，单个长稿的多个审核窗口和结构化输出重试另计。人工要求修改后开启新的自动审核轮，沿用本次上限、累计审核计数和原 Run 资源账目。发现严重问题持续且无改善时提前停止，按 `ON_REVIEW_LIMIT` 等待人工或结束，事实审核与通过条件照常执行。

### 中断与降级交付

Token 预检不通过时，系统拦截尚未发出的请求。已发送请求结算后如累计实耗超上限，系统停止后续请求。Run 时长耗尽、模型输出截断重试耗尽、结构化校验及可处理的 API 错误也可触发降级交付。原运行状态为 `failed`，独立清单 `delivery.status` 为 `INCOMPLETE`。输出截断与上下文超限分别记录。

交付包按实际产物收录检索意图和来源、选题、完整旧稿、连续已完成章节、版本匹配的审核意见、最佳未通过稿及已生成的平台草案。完整稿和部分稿分别标注，未完成审核的稿件保留未审核状态。Streamlit 的「降级交付」区提供 ZIP，CLI 在输出 JSON 旁保存 `*.incomplete.zip` 并返回退出码 1。包内含运行 JSON、Markdown 清单，以及有分镜时的 CSV、XLSX、素材清单和脚本 Markdown。

时长为累计执行时长，人工等待时间不计入。预算终止保留已完成阶段。Token 用量取自模型响应，Mock 无服务商实测读数。历史校准优先使用同模型、同任务、同档规模的数据，样本不足时可尝试相邻规模。Streamlit 导出的运行 JSON 放入本地 `runs/` 后可参与后续校准。无足够样本时使用保守默认。可设 `TOKEN_CALIBRATION_ENABLED=false` 停用。品类与来源规则默认在 [source_policy.py](src/content_pipeline/source_policy.py) 定义，可在 `Settings.source_policy` 注入规则，或通过 `SOURCE_POLICY` 传入完整 JSON 配置。

### Streamlit 控制台

~~~powershell
.\.venv-pipeline\Scripts\python.exe -m streamlit run streamlit_app.py
~~~

打开 [本机控制台](http://127.0.0.1:8501)。侧栏可新建任务或加载自带的 Mock 示例。真实运行请选择 **LLM 模式 → Real** 与 **搜索模式 → Tavily**。历史 JSON 上传后点「读取上传文件」。需要演示人工介入时，可在 Mock 模式选择「退回至人工审核」，在同一会话中提交决定。

「选题」显示检索意图与排序，「协作 Memory」显示改稿交接，「运行指标」显示实际用量、预算和终止原因。「分镜」可切换版本、按章节查看镜头、规划秒数和全片比例时间轴，并单独下载 CSV、双表 XLSX、素材 CSV、脚本 Markdown、原始 JSON 或完整 ZIP。CSV 带 UTF-8 BOM，素材默认待准备。候选稿下载在「审核」页。

CLI 也支持在等待人工处理时继续操作。

~~~powershell
.\.venv-pipeline\Scripts\python.exe -m content_pipeline run --category 科技 --llm-mode mock --search-mode mock --scenario always_reject --interactive --output runs/human_demo.json
~~~

## 测试与验证

| 检查 | 结果与证据 |
|---|---|
| 自动化与代码检查 | 167 项 pytest 通过，含 9 项 Streamlit AppTest。Ruff 检查、格式及 `pip check` 通过。[单次输出截断与异常交付验收](docs/test_report.md#单次输出截断与异常交付验收) |
| CLI 回归 | 8/8 通过，包含时长推荐、手动覆盖、达到上限、等待人工、人工批准和取消。[最终 CLI 摘要](reports/cli_validation.json) |
| 十品类 Mock 评估 | 10/10 通过离线端到端与规则检查，使用确定性模板和模拟检索。[Mock 评估数据](reports/mock_evaluation.json) |
| 最新 60 秒真实复测 | DeepSeek Flash + Tavily，推荐 99,500 Token / 353 秒，实耗 **52,482 Token / 58.94 秒**。13 次模型调用、5 次搜索、3 轮审核、2 次内容修订、2 次结构化重试，最终通过并生成三平台草案。截断恢复由自动化验证。[复测及覆盖范围](docs/test_report.md#单次输出截断与异常交付验收) |
| 历史真实长稿 | 120 秒完成三平台适配。180 秒完成分段与多轮修订，最终待人工处理。[120 秒复测](docs/structured_output_validation.md#验证) · [180 秒复测](docs/long_revision_budget_validation.md) |
| 长脚本与控制台 | 15–1,800 秒多个边界通过 Mock。900 秒验证逐窗审核和局部修订，1,800 秒验证生成、审核、时间轴和导出。动态审核与收敛以自动化测试和真实记录重放验证。[最终验证范围](docs/test_report.md#最终交付回归) |

~~~powershell
.\.venv-pipeline\Scripts\python.exe -m pytest -q
.\.venv-pipeline\Scripts\python.exe scripts/validate_cli.py --output-dir runs/cli_validation
.\.venv-pipeline\Scripts\python.exe -m content_pipeline evaluate --llm-mode mock --search-mode mock --output runs/mock_evaluation.json
.\.venv-pipeline\Scripts\ruff.exe check src tests scripts streamlit_app.py
.\.venv-pipeline\Scripts\ruff.exe format --check src tests scripts streamlit_app.py
~~~

## 性能记录

| 场景 | 指标 | 实验边界 |
|---|---|---|
| 60 秒初始同源优化 | 实际总 Token **217,336 → 21,615（−90.1%）** | 同模型、Brief、Tavily 检索条件与最终引用。[原始对照](docs/final_validation.md) |
| 历史用量校准 | 输入预算预估 **46,774 → 36,355（−22.3%）** | 同一已完成运行的离线估算重放，服务商原报告输入仍为 21,939。[估算对照](docs/test_report.md#历史真实-token-校准重放) |
| 180 秒分段优化 | 截至首轮审核的实际总 Token **76,623 → 35,361（−53.9%）** | 同 Brief、模型及预算的两次真实 Run，搜索结果、输出和重试次数可能不同。复测全程 69,289 Token，三次审核后待人工。[阶段账目](docs/long_revision_budget_validation.md#分阶段账目) |
| 120 秒真实端到端 | **36,141 Token，46.04 秒，12 次模型调用，0 次结构化重试** | DeepSeek Flash + Tavily，第二轮审核通过，生成抖音、小红书、Bilibili 草案。[真实复测](docs/structured_output_validation.md#验证) |

<details>
<summary>60 秒真实对照明细</summary>

真实对照均使用 `deepseek-v4-pro`、相同的科技类 60 秒任务、Tavily 检索条件、三条候选来源和同一引用来源。优化保留关键新闻证据，限制各 Agent 的输入范围，并仅向下游传递所需的内容与来源信息。

| 运行 | 输入 Token | 输出 Token | 总 Token | 模型调用 | 耗时 |
|---|---:|---:|---:|---:|---:|
| 原始基线 | 213,380 | 3,956 | **217,336** | 6 | 44.17 秒 |
| 同源优化 | 17,744 | 3,871 | **21,615** | 6 | 49.57 秒 |
| 多意图无模型重试 | 18,336 | 3,894 | **22,230** | 7 | 60.45 秒 |
| 最终新闻日期校验 | 21,939 | 4,971 | **26,910** | 8 | 103.13 秒 |

总 Token 下降 **90.1%**。用量取自 `real_run.json` 和 `optimized_final_run.json` 的模型响应记录。原始 JSON 留在本地，公开版保留 [逐次用量](reports/token_comparison.json) 和 [对照条件与质量复核](docs/final_validation.md)。

整改实测与同源优化使用相同模型、Brief、时长和最终引用来源，候选集合随多路检索变化。无模型重试时总 Token 比同源优化增加 2.85%；最终实测含一次审核结构化重试，总量比同源优化高 24.50%，比原始基线低 87.62%。

</details>

## 目录结构

~~~text
src/content_pipeline/     四 Agent、提示词、LangGraph、Pydantic、搜索适配和 CLI
streamlit_app.py          Streamlit 控制台
.streamlit/               页面样式与本机配置
tests/                    契约、工作流、适配器与界面测试
scripts/                  CLI 回归、真实集成与结果校验
docs/                     架构、演示、验证报告和界面截图
reports/                  Mock 示例、测试摘要与真实用量对照
.github/workflows/        GitHub Actions 测试矩阵
.env.example              环境变量模板
requirements-lock.txt     已验证的依赖约束
~~~

## 项目限制

- 分发仅生成运营草案，平台发布由人工另行处理。
- 系统输出分镜脚本，成片需要独立拍摄或制作。
- 预期热度为模型估计，真实传播表现需用平台数据验证。
- LLM 审核辅助定位结构和引用问题，发布前仍需人工事实核验。人工审批使用当前进程的内存检查点，导入的历史文件可供查看。
- 1,800 秒已通过 Mock 生成、审核及导出，真实模型的生成质量和资源消耗尚待验证。
- 新版审核策略已通过单次 60 秒真实端到端复测，整体自动通过率的变化需要更多可比样本。
- 输入预留为估算，历史校准可能与真实用量有差异。已发送的请求若消耗超过估算，累计用量可能越过上限，系统会停止后续请求。

## 许可证

仓库作为项目作品展示。当前未采用开源许可证，源代码复用、修改或再分发请先取得权利人许可。
