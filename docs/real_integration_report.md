# 最终真实环境集成报告

执行日期：2026-12-08。机器证据使用 UTC 时间，最终运行 ID 为 `2cfc7e99-108e-44cd-92bb-b77dad8b11d5`。

## 最终结论

科技类、60秒、抖音/小红书/Bilibili 的真实工作流已完成，状态为 **succeeded**。最终使用 DeepSeek 官方 `deepseek-v4-pro` 与 Tavily 真实搜索，没有使用 Mock、人工覆盖或真实平台发布。

最终流程为：真实搜索 → 选题 → 完整分镜 → 第1次审核 PASS → 三平台并行适配 → END。另一次已归档的真实 Pro 运行实际经历了 `REJECT → 修改 → PASS`，共2次审核，证明真实模型路径中的回退也已跑通；它不是最终文件的审核次数。

| 项目 | 实际结果 |
|---|---|
| DEEPSEEK_API_KEY / TAVILY_API_KEY | 均可加载，仅记录存在性 |
| 提供商 / 请求模型 | DeepSeek / deepseek-v4-pro |
| 所有实际响应的模型名 | deepseek-v4-pro |
| 模型调用次数 | 6次，选题、脚本、审核各1次，平台适配3次 |
| 最终运行的模型重试 | 无，各事件 attempts=1 |
| 搜索 | Tavily / news / advanced / 最近一周 / Markdown正文 |
| 搜索返回 | 3条AWS官方文章；选题与脚本仅引用 tavily-1 |
| 搜索调用次数 | 1次 |
| 最终运行时间（UTC） | 2026-12-07 18:46:30 至 18:47:14 |
| 最终运行耗时 | 约44.17秒 |
| 模型服务报告的总 token 数 | 217336，包含提示词与输出，不代表账单金额 |
| 脚本 | 6镜头，3+9+12+12+15+9=60秒 |
| 自动审核 | 1次，PASS；无 issues、无确定性规则问题 |
| 通过时可选建议 | 2条，保留在结果中，不强制重写 |
| 分发 | 3份差异化方案，plan_only / published=false |
| 运行结果复核 | 12项机械检查全部通过 |
| 完整自动化测试 | 47 passed，覆盖率四舍五入86% |
| 其他检查 | Ruff与pip check通过 |

## 环境与必要修复

沿用独立 `.venv-pipeline`。安装官方 `langchain-deepseek` 后，解析得到的关键版本为：

| 依赖 | 版本 |
|---|---|
| Python | 3.13.16 |
| langchain-core | 1.9.2 |
| langchain-openai | 1.8.7 |
| langchain-deepseek | 1.2.1 |
| LangGraph | 1.2.19 |
| Pydantic | 2.14.2 |
| httpx | 0.28.1 |

完整固定版本见 `requirements-lock.txt`。未为此搭建前端、数据库或真实发布接口。

实际修复与调整如下：

1. **提供商配置**：原项目只读取 OpenAI 配置，现增加明确的 DeepSeek 选择及对应 SecretStr 密钥字段。真实运行必须明确选择提供商，不因密钥缺失切换到另一服务或 Mock。
2. **结构化输出兼容**：采用官方 ChatDeepSeek 与 function_calling，关闭思考模式；OpenAI 的 auto 仍解析为 json_schema。SDK内置重试关闭，保留项目统一的有限重试预算。鉴权与搜索错误增加安全的HTTP状态或错误类型，不输出服务端原始正文和凭据。
3. **检索词污染**：创作指令曾被拼入检索词，导致财经解读视频和聚合转载占多数。现使用简短品类新闻关键词，创作需求仍完整传给选题模型；本次验证额外限定官方科技发布方域名。
4. **搜索空结果**：真实检索曾间歇性返回空结果，已按失败保存。现空结果也进入有限工具重试，耗尽后仍失败。项目默认工具上限2次；本次验证显式设置最多3次、退避基数1秒，没有无限循环。
5. **来源上下文**：普通摘要中观察到网站导航噪声。现请求 Markdown 正文并优先使用其作为来源上下文；没有正文时使用服务真实返回的摘要。advanced 检索提高了本次正文获取质量。
6. **审核错误回退**：原实现将所有建议都当作拒绝条件，真实记录中曾出现 issues=[]、六维4–5分却仍被拒绝。现仅按实质问题、确定性规则或低分拒绝；可选建议随 PASS 保留。阈值仍为各维至少3分，自动审核仍最多3次，并新增正反回归用例验证。
7. **生成质量**：增加逐镜口播预算、标题/受众逐字保留、博客发文与产品上线日期的区分。Flash多轮运行仍出现日期或改写偏差，因此最终验证明确改用账号可用的 deepseek-v4-pro；没有静默模型替换。

## 来源、相关性和内容复核

最终检索返回3篇真实AWS官方文章：EyeBuyDirect智能导购案例、Multica研发协作案例、Kiro无障碍工程案例。均为2026-12-03或2026-12-07发布，处于检索日2026-12-07之前一周内。逐一直接访问均为HTTP 200，可见标题和页面发布日期与服务返回一致；证据见 `reports/source_verification.json`。

选题使用 **EyeBuyDirect AI智能导购**，与科技/AI/消费场景直接相关，引用仅为 tavily-1。与前几轮的财经二手解读相比，本次来源是方案参与方的第一方介绍。正文中的需求追问、带理由的镜片套餐、购买入口、处方与医疗诊断边界，能够对应脚本第3–5镜的叙事；未将另外两篇研发新闻的内容混入本片。

这里确认的是来源可追踪、正文能够支持案例叙述，而非独立验证产品效果。AWS是技术方案参与方，企业自述不等同于第三方测评；本次没有实测导购产品，也没有获得任何真实平台热度统计。expected_heat=medium 仍是模型估计。

分镜具有痛点提问、参数困扰、新闻事实、功能变化、建议和互动收尾，整体具备拍摄动作与台词。6镜时长严格合计60秒，镜头顺序连续。原始字符密度为2.56–5.00字符/秒（含英文数字标点），没有超过6字符/秒的代码上限；首镜15字符/3秒仍比Prompt中的4字符/秒目标偏紧，需要实录测时。没有把文本时长校验写成配音实测结论。

最终审核分数依次为：相关性5、结构5、逻辑5、节奏4、受众5、事实与安全5。审核提出两条可选建议：简化镜2的参数字幕、解释EyeBuyDirect企业名。它们没有被删除，原样保留于JSON与演示文档。

## 三平台适配差异

| 平台 | 实际输出的差异 |
|---|---|
| 抖音 | 9:16竖屏60秒；突出前三秒参数痛点、快速转折、购物场景与评论提问 |
| 小红书 | 3张图文笔记建议；按痛点/对话步骤/边界清单组织，长正文与收藏价值更明显 |
| Bilibili | 60秒横版解读；突出“问题→变化→边界”信息结构、来源说明和讨论 |

标题、正文、标签、发布建议与形式均独立生成；机械检查也验证了三个标题与形式不同。发布时间来自模型建议，不是平台统计。Bilibili建议中的“播放较为稳定”缺少本项目统计支持，应按同段注明的待实验建议处理，正式使用时需收紧措辞。当前没有发布任何内容。

## 实际执行与自动化结果

从项目根目录执行：

```powershell
.\.venv-pipeline\Scripts\python.exe -m pip install -e ".[dev]"
.\.venv-pipeline\Scripts\python.exe -u scripts/run_real_integration.py
.\.venv-pipeline\Scripts\python.exe scripts/check_real_run.py
.\.venv-pipeline\Scripts\python.exe -m pytest -q --tb=short --cov=content_pipeline --cov-report=term-missing --cov-report=json:reports/real_integration_coverage.json --junitxml=reports/real_integration_pytest.xml
.\.venv-pipeline\Scripts\ruff.exe check src tests scripts
.\.venv-pipeline\Scripts\ruff.exe format --check src tests scripts
.\.venv-pipeline\Scripts\python.exe -m pip check
```

该轮测试结果为 **47 passed in 4.15s**。交付前的复测结果见 [最终工程验证](final_validation.md)。各轮原始测试日志保留在本地。

47项测试包含原有40项和7项新增参数化用例，覆盖实际DeepSeek适配器的HTTP请求、鉴权失败不切换提供商、缺密钥明确失败、检索词不含分镜指令、可选建议不会造成无谓重写，以及低分/规则失败仍拒绝。原有Mock十品类、首次拒绝后修改、1/2/3次上限、工具/模型异常、人工恢复与并行适配均通过。

另以实际CLI执行了 Mock 的首次拒绝后修改场景，结果 succeeded、审核2次，保存至 `runs/regression_mock_revision_20261208.json`。原 `reports/mock_run.json`、`mock_revision.json` 和 `mock_evaluation.json` 保留未覆盖。

## 调试证据与交付文件

真实调试并非每次都成功。此前Flash运行出现了口播过密、来源强度不足、日期改写、审核建议误判等拒绝；Tavily亦出现过空结果。失败均按失败保存，没有补造选题、审核或平台方案。

最终文件之外共有9份真实运行归档：8份失败、1份此前成功。此前成功的 `real_attempt_f20603b8-8713-4a4a-898b-176693928633.json` 保留了真实 `REJECT → 修改 → PASS`（2次审核）；它当时采用普通摘要，后续为改善正文证据获取又执行了最终版本。所有归档位于 `runs/real_attempt_*.json`。

- `runs/real_run.json`：最终真实完整结果与模式、模型响应、用量、事件、来源正文、审核和分发方案。
- `docs/demo_output.md`：由最终JSON整理的选题、来源、完整分镜、审核与三平台方案。
- `reports/real_validation.json`：12项机械校验与逐镜时长/字符密度。
- `reports/source_verification.json`：三篇真实来源页面的直接访问核验。

真实调用从本地 `.env` 读取密钥。Git 忽略 `.env`、`runs/` 和原始测试日志，公开版提供演示输出及校验摘要。

## 限制与后续验证范围

本次最终通过证明了单个科技任务在真实服务上的完整运行；没有把首轮Mock十品类报告改称真实十品类结果。内容仍应经过实际配音测时与发布前编辑复核，平台建议未做账号实验，企业宣称的体验未独立测量。

本报告记录 Token 优化前的基线。[最终工程验证](final_validation.md) 提供清洗策略、可比条件与后续实测用量。本次验证范围为当前进程的人工检查点和平台草案。

接口参考：[LangChain ChatDeepSeek](https://docs.langchain.com/oss/python/integrations/chat/deepseek)、[DeepSeek官方接口](https://api-docs.deepseek.com/)、[Tavily Search](https://docs.tavily.com/documentation/api-reference/endpoint/search)。
