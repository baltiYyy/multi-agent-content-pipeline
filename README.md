# Multi-Agent Content Production Pipeline

用四个 Agent 模拟短视频内容团队的选题、编导、审核与分发流程。输入创作 Brief、目标受众、时长和平台，即可得到带来源的选题、逐镜脚本、审核记录和平台运营草案。目标时长支持 15–300 秒。项目提供 Streamlit 控制台和共享同一工作流的 CLI。

## 核心功能

| Agent | 职责 |
|---|---|
| Topic Agent | 按品类规划 3–5 个检索意图，分路调用 Tavily，应用来源白名单并从 Top-N 策划选题 |
| Script Agent | 90 秒以内单次生成，较长脚本先列大纲再按段生成，接收指定版本及审核反馈改稿 |
| Review Agent | 校验引用、时长和口播密度，给出六维评分、严重问题及改稿任务 |
| Distribution Agent | 并行生成抖音、小红书、Bilibili 草案，汇合同一批准脚本的方案 |

LangGraph 的任务级 Shared Memory 保存 Brief、检索依据、脚本版本、审核和交接。Graph 接收注入的 Agent 服务，模型网关和搜索适配器由组合入口装配。审核达到上限时默认暂停等候人工，最佳未通过候选稿保留为 `NOT_APPROVED`，可连同审核意见下载。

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
    Plan --> Retrieve["并发检索 · 去重排序 · Top-N"]
    Retrieve --> Topic["Topic · 绑定来源与选题"]
    Topic --> Script["Script · 单段或大纲与逐段编写"]
    Script --> Review["Review Agent"]
    Review -->|PASS| Distribution["Distribution Agent"]
    Review -->|REJECT，仍有审核次数| Revise["版本化改稿任务 → Script"]
    Revise --> Review
    Review -->|REJECT，达到上限| Candidate["保留最佳 NOT_APPROVED 候选"]
    Candidate --> Limit{"上限策略"}
    Limit -->|human| Human["Human Review"]
    Limit -->|fail| Failed([失败])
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
~~~

数据协议、重试策略和检查点详见 [架构文档](docs/architecture.md)。[工作流原图](docs/workflow.mmd) 由 LangGraph 导出。

## 项目界面

![Streamlit Dashboard](docs/assets/dashboard.png)

截图来自此前 Streamlit 界面回放的 DeepSeek Pro + Tavily 成功运行，展示四个 Agent 的实际状态和带来源的科技选题。运行结果源于导师整改阶段的真实验证。

[分镜与比例时长条](docs/assets/storyboard.png) · [导师整改实测](docs/mentor_validation.md)

## 导师反馈版本更新

- 科技、数码、美食、旅行、旅游和教育使用各自的来源与检索规则。其他品类使用通用规则。白名单由检索排序、数据校验与事实审核共用。
- 实际总时长从镜头逐一累加，独立保存目标值。超过 90 秒时按 60 秒左右的段落组织，合并后统一编号，导出沿用同一条时间轴。
- Run Token 上限仍为 45,000。真实模式可读取本地历史，按模型、任务和输入规模校准预留，并分别展示估算依据与实际用量。

详见 [来源规则与校准配置](docs/architecture.md) 和 [本版回归与历史校准重放](docs/test_report.md#导师反馈版本更新验收)。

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

| 预算或检索配置 | 默认 | CLI 参数 |
|---|---:|---|
| `MAX_RUN_TOKENS` | 45,000 | `--max-run-tokens` |
| `MAX_RUN_SECONDS` | 180 | `--max-run-seconds` |
| `MAX_SEARCH_CALLS` | 8 | `--max-search-calls` |
| `MAX_REVIEW_ATTEMPTS` | 3 | `--max-review-attempts` |
| `SEARCH_TOP_N` | 3 | `--search-top-n` |
| `TOKEN_CALIBRATION_ENABLED` | `true` | 在 `.env` 中设置 |
| `TOKEN_HISTORY_DIR` | `runs` | 在 `.env` 中设置 |

Streamlit 侧栏的「单次运行资源预算」可分别调整 Token、时长和搜索上限。留空时读取环境配置。本次预算停机后，到「分镜」下载脚本，或到「审核」下载最佳未通过稿和对应意见，供人工处理。

时长为累计执行时长，人工等待时间不计入。预算终止保留已完成阶段。Token 用量取自模型响应，Mock 无服务商实测读数。校准目录缺少合格样本时使用保守默认。可设 `TOKEN_CALIBRATION_ENABLED=false` 停用。品类与来源规则默认在 [source_policy.py](src/content_pipeline/source_policy.py) 定义，可在 `Settings.source_policy` 注入规则，或通过 `SOURCE_POLICY` 传入完整 JSON 配置。

### Streamlit 控制台

~~~powershell
.\.venv-pipeline\Scripts\python.exe -m streamlit run streamlit_app.py
~~~

打开 [本机控制台](http://127.0.0.1:8501)。侧栏可新建任务或加载自带的 Mock 示例。真实运行请选择 **LLM 模式 → Real** 与 **搜索模式 → Tavily**。历史 JSON 上传后点「读取上传文件」。需要演示人工介入时，可在 Mock 模式选择「退回至人工审核」，在同一会话中提交决定。

「选题」显示检索意图与排序，「协作 Memory」显示改稿交接，「运行指标」显示实际用量、预算和终止原因。「分镜」可切换版本、查看长视频章节和比例时间轴，并单独下载 CSV、双表 XLSX、素材 CSV、脚本 Markdown、原始 JSON 或完整 ZIP。CSV 带 UTF-8 BOM，素材默认待准备。候选稿下载在「审核」页。

CLI 也支持在等待人工处理时继续操作。

~~~powershell
.\.venv-pipeline\Scripts\python.exe -m content_pipeline run --category 科技 --llm-mode mock --search-mode mock --scenario always_reject --interactive --output runs/human_demo.json
~~~

## 测试与验证

| 检查 | 结果与证据 |
|---|---|
| 自动化与代码检查 | 87 项 pytest 通过，Ruff 检查与格式通过，环境通过 `pip check`。[本版验收](docs/test_report.md#导师反馈版本更新验收) |
| CLI 回归 | 6/6 通过，覆盖正常通过、退回后修改、达到上限失败、等待人工、人工批准、人工取消。[CLI 回归报告](reports/cli_validation.json) |
| 十品类 Mock 评估 | 10/10 通过离线端到端与规则检查，使用确定性模板和模拟检索。[Mock 评估数据](reports/mock_evaluation.json) |
| 真实集成记录 | 导师整改阶段使用 DeepSeek + Tavily 实跑成功，5 个检索意图、6 次 Tavily 调用、8 次模型调用，生成 60 秒六镜头及三平台草案，12 项机械校验通过。[整改实测](docs/mentor_validation.md) · [历史基线](docs/real_integration_report.md) |
| 长脚本与控制台 | 60、180、300 秒 Mock 通过。180 秒 CLI 复审通过。AppTest 覆盖长视频章节、时间轴与导出，并继续验证人工恢复、历史 JSON 导入和失败提示。[本版验收](docs/test_report.md#导师反馈版本更新验收) |

~~~powershell
.\.venv-pipeline\Scripts\python.exe -m pytest -q
.\.venv-pipeline\Scripts\python.exe scripts/validate_cli.py --output-dir runs/cli_validation
.\.venv-pipeline\Scripts\python.exe -m content_pipeline evaluate --llm-mode mock --search-mode mock --output runs/mock_evaluation.json
.\.venv-pipeline\Scripts\ruff.exe check src tests scripts streamlit_app.py
.\.venv-pipeline\Scripts\ruff.exe format --check src tests scripts streamlit_app.py
~~~

## Token 优化

真实对照均使用 `deepseek-v4-pro`、相同的科技类 60 秒任务、Tavily 检索条件、三条候选来源和同一引用来源。优化保留关键新闻证据，限制各 Agent 的输入范围，并仅向下游传递所需的内容与来源信息。

| 运行 | 输入 Token | 输出 Token | 总 Token | 模型调用 | 耗时 |
|---|---:|---:|---:|---:|---:|
| 原始基线 | 213,380 | 3,956 | **217,336** | 6 | 44.17 秒 |
| 同源优化 | 17,744 | 3,871 | **21,615** | 6 | 49.57 秒 |
| 多意图无模型重试 | 18,336 | 3,894 | **22,230** | 7 | 60.45 秒 |
| 最终新闻日期校验 | 21,939 | 4,971 | **26,910** | 8 | 103.13 秒 |

总 Token 下降 **90.1%**。用量取自 `real_run.json` 和 `optimized_final_run.json` 的模型响应记录。原始 JSON 留在本地，公开版保留 [逐次用量](reports/token_comparison.json) 和 [对照条件与质量复核](docs/final_validation.md)。

整改实测与同源优化使用相同模型、Brief、时长和最终引用来源，候选集合随多路检索变化。无模型重试时总 Token 比同源优化增加 2.85%；最终实测含一次审核结构化重试，总量比同源优化高 24.50%，比原始基线低 87.62%。

同一份历史真实运行用于校准重放。输入预留总量从 **46,774** 降到 **36,355**（**22.3%**），服务商报告输入 **21,939**。这是预算估算对照，实际用量和输出上限保持原值。本版 DeepSeek 和 Tavily 接口用 HTTP 替身验证。详见 [重放条件与逐任务对照](docs/test_report.md#历史真实-token-校准重放)。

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

- 分发功能生成平台适配方案，实际发布仍需人工操作。
- 系统输出分镜脚本，成片需要独立拍摄或制作。
- 预期热度为模型估计，真实传播表现需用平台数据验证。
- LLM 审核辅助定位结构和引用问题，发布前仍需人工事实核验。人工审批使用当前进程的内存检查点，导入的历史文件可供查看。
- 长脚本和多轮改稿需要更多调用。分段完成后才形成一版可审核稿。未完成的段落留在本次执行内，预算耗尽时保留此前已完成的版本。
- 输入预留为预测。若已发送请求实际用量超过估算，累计用量可越过上限，系统会停止后续请求。

## 许可证

仓库作为项目作品展示。当前未采用开源许可证，源代码复用、修改或再分发请先取得权利人许可。
