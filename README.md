# Multi-Agent Content Production Pipeline

用四个 Agent 模拟短视频内容团队的选题、编导、审核与分发流程。输入创作 Brief、目标受众、时长和平台，即可得到带来源的选题、逐镜脚本、审核记录和平台运营草案。项目提供 Streamlit 控制台和共享同一工作流的 CLI。

## 核心功能

| Agent | 职责 |
|---|---|
| Topic Agent | 用 Tavily 检索热点，筛选来源，生成选题、推荐理由与热度估计 |
| Script Agent | 按目标时长生成镜头画面、台词、配乐和转场，按审核意见修订 |
| Review Agent | 检查引用、时长及口播密度，给出六维评分、问题与修改建议 |
| Distribution Agent | 并行为抖音、小红书、Bilibili 生成标题、简介、标签和发布建议 |

审核驳回后回到 Script Agent，直至通过或达到自动审核上限。达到上限后，默认进入 Human-in-the-loop 人工处理，可批准、要求修改或取消。Streamlit 展示实际节点事件、回退路径、脚本版本和 Token 用量，支持导入与下载运行 JSON。

## 技术栈

| 技术 | 用途 |
|---|---|
| Python 3.11+、Pydantic | 运行环境、配置和结构化数据校验 |
| LangChain、DeepSeek | 提示词、模型调用和结构化输出 |
| LangGraph | 四 Agent 编排、条件分支、并行分发和中断恢复 |
| Tavily | 新闻检索与来源追溯 |
| Streamlit、pytest | 可视化控制台、自动化测试与 AppTest |

## 系统架构

~~~mermaid
flowchart TD
    Start([START]) --> Topic["Topic Agent"]
    Topic --> Script["Script Agent"]
    Script --> Review["Review Agent"]
    Review -->|PASS| Distribution["Distribution Agent"]
    Review -->|REJECT，仍有审核次数| Revise["Script Agent 修改"]
    Revise --> Review
    Review -->|REJECT，达到上限| Limit{"上限策略"}
    Limit -->|human| Human["Human Review"]
    Limit -->|fail| Failed([失败])
    Human -->|批准且符合规则| Distribution
    Human -->|要求修改| Revise
    Human -->|取消| Cancelled([已取消])
    Human -.->|违反规则或达到人工修改上限| Failed
    Distribution -->|全部平台完成| Success([END 成功])
    Topic -.->|检索或生成失败| Failed
    Script -.->|生成失败| Failed
    Revise -.->|修改失败| Failed
    Review -.->|调用失败| Failed
    Distribution -.->|任一平台失败| Failed
~~~

数据协议、重试策略和检查点详见 [架构文档](docs/architecture.md)。[工作流原图](docs/workflow.mmd) 由 LangGraph 导出。

## 项目界面

![Streamlit Dashboard](docs/assets/dashboard.png)

截图来自 Streamlit 打开的 DeepSeek + Tavily 成功运行记录，展示四个 Agent 的实际状态和带来源的科技选题。

## 快速开始

在项目根目录运行。需要 Python 3.11 或以上。以下命令使用 Windows PowerShell，macOS / Linux 将解释器路径替换为 `.venv-pipeline/bin/python`。

~~~powershell
python -m venv .venv-pipeline
.\.venv-pipeline\Scripts\python.exe -m pip install -e ".[ui,dev]" -c requirements-lock.txt
~~~

### Mock 模式

Mock 模式可离线演示，无需配置密钥。CLI 默认生成 60 秒脚本及三个平台草案。第二条命令演示一次自动退回和改稿。

~~~powershell
.\.venv-pipeline\Scripts\python.exe -m content_pipeline run --category 科技 --llm-mode mock --search-mode mock --output runs/demo.json
.\.venv-pipeline\Scripts\python.exe -m content_pipeline run --category 科技 --llm-mode mock --search-mode mock --scenario reject_once --output runs/revision.json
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

### Streamlit 控制台

~~~powershell
.\.venv-pipeline\Scripts\python.exe -m streamlit run streamlit_app.py
~~~

打开 [本机控制台](http://127.0.0.1:8501)。侧栏可新建任务或加载自带的 Mock 示例。真实运行请选择 **LLM 模式 → Real** 与 **搜索模式 → Tavily**。历史 JSON 上传后点「读取上传文件」。需要演示人工介入时，可在 Mock 模式选择「退回至人工审核」，在同一会话中提交决定。

CLI 也支持在等待人工处理时继续操作。

~~~powershell
.\.venv-pipeline\Scripts\python.exe -m content_pipeline run --category 科技 --llm-mode mock --search-mode mock --scenario always_reject --interactive --output runs/human_demo.json
~~~

## 测试与验证

| 检查 | 结果与证据 |
|---|---|
| 自动化与代码检查 | 51 项 pytest 通过，Ruff 检查与格式通过，锁定环境通过 `pip check` |
| CLI 回归 | 6/6 通过，覆盖正常通过、退回后修改、达到上限失败、等待人工、人工批准、人工取消。[CLI 回归报告](reports/cli_validation.json) |
| 十品类 Mock 评估 | 10/10 通过离线端到端与规则检查，使用确定性模板和模拟检索。[Mock 评估数据](reports/mock_evaluation.json) |
| 真实集成 | DeepSeek + Tavily 实跑成功，6 次模型调用，1 次审核通过，60 秒六镜头及三平台草案，12/12 项机械校验通过。[集成报告](docs/real_integration_report.md) · [演示输出](docs/demo_output.md) |
| 控制台与人工介入 | 浏览器验证 Mock 回退、脚本切换、真实历史 JSON 导入和下载。AppTest 覆盖人工恢复及失败提示。[工程验证](docs/final_validation.md) |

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

总 Token 下降 **90.1%**。用量取自 `real_run.json` 和 `optimized_final_run.json` 的模型响应记录。原始 JSON 留在本地，公开版保留 [逐次用量](reports/token_comparison.json) 和 [对照条件与质量复核](docs/final_validation.md)。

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

## 许可证

仓库作为项目作品展示。当前未采用开源许可证，源代码复用、修改或再分发请先取得权利人许可。
