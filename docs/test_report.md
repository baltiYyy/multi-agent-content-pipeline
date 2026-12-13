# 测试与评估报告

导师整改后的全量结果、真实检索预算和浏览器导出见 [导师整改验收](mentor_validation.md)。

## 导师反馈版本更新验收

此次回归在 Windows 项目虚拟环境执行。完整原始真实 Run 与本版 CLI 样例留在本地。

| 检查 | 结果 |
|---|---|
| 完整 pytest | **87 通过**。含 Streamlit AppTest、已有审核回退与人工恢复、预算边界、候选稿与交付包 |
| 跨品类检索 | 科技、数码、美食、旅游、教育验证了 Tavily 查询模式、来源分类与白名单。自定义艺术品类验证了配置注入、筛选和事实审核。十品类 Mock 评估 **10/10** |
| 长视频 | 60 秒单次生成；180 秒分 3 段且首审退回后二审通过；300 秒分 5 段并审核通过。验证不同镜头数、分段时长错误重试、全局编号、跨段承接、连续时间轴、CSV/XLSX 与页面导出 |
| CLI | **6/6** 通过，另执行了 180 秒教育回退和 300 秒旅游任务。结果在 `runs/version_update/` |
| 预算校准 | 覆盖预估偏高、偏低、孤立异常、样本稀缺、重复记录、不同估算版本、校准后并行请求和实际超出上限 |
| 接口与静态检查 | DeepSeek 和 Tavily 使用 HTTP 替身。覆盖结构化分段输出、`max_tokens` 和有限重试。Ruff 检查、格式检查和 `pip check` 通过 |

本版使用历史真实用量做预算重放。本版的长脚本和跨品类测试在离线模式执行，复用 [历史 DeepSeek + Tavily 集成证据](mentor_validation.md)。

### 历史真实 Token 校准重放

本地检查了七份带输入估算和服务商计量的真实运行。四份旧版字节估算中位实际/预估比值在 0.248–0.281，被排除；三份字符估算在 0.450–0.473，共 23 条调用样本。对 `mentor_real_news_verified.json` 的 `deepseek-v4-pro` 输入估算重放，使用当前目录中的合格记录，包含被重放的记录本身。该重放说明估算与历史消耗的距离，独立的未来请求精度仍待验证。

| 阶段 | 原估算 | 校准后 | 服务商输入 |
|---|---:|---:|---:|
| 检索计划、选题、编导 | 22,861 | 22,861 | 10,425 |
| Review（两次调用） | 16,188 | 8,904 | 7,657 |
| 三平台 Distribution | 7,725 | 4,590 | 3,857 |
| 合计 | **46,774** | **36,355** | **21,939** |

输入预留合计减少 **22.3%**。Review 与 Distribution 有足够的同模型、同任务、同规模样本，其他三项使用保守默认。表中合计为逐调用输入估算之和，Run 按单次调用实时预留、结算和释放。模型实际累计总量仍为 26,910，默认上限 45,000。

## 上一版增量交付验收

| 检查 | 结果 |
|---|---|
| pytest | 67 项通过。新增覆盖 Review 预检停机、精确余额、并发预留释放、重复结算、人工恢复后累计用量与候选稿下载 |
| CLI 与离线评估 | 6 个 CLI 场景及 10 个 Mock 品类通过。自定义 28,000 Token 的 Mock 场景完成退回、改稿与复审通过 |
| 工程检查 | Ruff 静态和格式检查、`pip check` 通过 |
| 真实运行证据 | 导师整改阶段的成功记录通过 12 项机械检查。交付阶段用该记录在当前 Streamlit 页面截图，模型和检索调用沿用已有记录。[控制台截图](assets/dashboard.png) |

预算排障使用保存的真实停机记录和受控用量复现。历史请求实际消耗 28,938 Token，第二稿的 Review 在提交前被拦截，当时剩余 16,062 Token。当前实现能在离线重放中为同一稿件完成预留，并在停机时保留稿件、历史审核和候选稿。

## 首轮 Mock 验证归档

本文件保留 2026-11-02 的首轮 Mock 验证记录。2026-12-08 的 DeepSeek/Tavily 真实集成与新增回归结果见 [真实集成报告](real_integration_report.md)，生成内容见 [演示输出](demo_output.md)。下文“未执行真实 API”仅描述当时状态。

执行日期：2026-11-02（Australia/Sydney）。原始机器记录使用 UTC 时间戳。环境为 Windows、Python 3.13.16、独立 `.venv-pipeline`。完整依赖版本见 `requirements-lock.txt`。

## 验证边界

本次所有流程与内容测试均实际执行，没有使用真实 LLM 或真实热点服务。模型后端为确定性 Mock，检索来源为明确标记的合成素材。真实接口仅使用 HTTP MockTransport 和模型替身检查请求/输出映射，不等于外部 API 验证。

| 类型 | 本次状态 | 证据与含义 |
|---|---|---|
| Mock 单元/集成测试 | 40 项通过 | 协议、分支、计数和错误策略 |
| Python 代码覆盖率 | 86%（四舍五入） | pytest 覆盖统计包含 CLI 模块 |
| 实际 CLI 子进程测试 | 6/6 通过 | [CLI 回归摘要](../reports/cli_validation.json) 保留交付前复测结果 |
| 十品类端到端 Mock 评估 | 10/10 成功 | `reports/mock_evaluation.json`；每类保留完整搜索、选题、脚本和审核 |
| 真实适配器的替身测试 | 通过 | 只验证 ChatOpenAI 参数与结构化协议、Tavily HTTP 映射和状态码策略 |
| 真实 LLM 调用 | 未执行 | 需有效模型密钥、可用模型及外部网络 |
| 真实热点搜索 | 未执行 | 需 Tavily 密钥及外部网络 |
| Ruff 检查与格式 | 通过 | src、tests、scripts |
| 依赖一致性 | 通过 | `pip check`：No broken requirements found |

## 实际执行命令

以下命令在项目根目录执行。

```powershell
python -m venv .venv-pipeline --without-pip
python -m pip --python .\.venv-pipeline\Scripts\python.exe install -e ".[dev]"
python -m pip --python .\.venv-pipeline\Scripts\python.exe install pip
.\.venv-pipeline\Scripts\python.exe -m pytest -q --tb=short --cov=content_pipeline --cov-report=term-missing --cov-report=json:reports/coverage.json --junitxml=reports/pytest.xml
.\.venv-pipeline\Scripts\python.exe -m content_pipeline run --category 科技 --llm-mode mock --search-mode mock --output reports/mock_run.json
.\.venv-pipeline\Scripts\python.exe -m content_pipeline run --category 美食 --llm-mode mock --search-mode mock --scenario reject_once --output reports/mock_revision.json
.\.venv-pipeline\Scripts\python.exe -m content_pipeline evaluate --llm-mode mock --search-mode mock --output reports/mock_evaluation.json
.\.venv-pipeline\Scripts\python.exe scripts/validate_cli.py
.\.venv-pipeline\Scripts\ruff.exe check src tests scripts
.\.venv-pipeline\Scripts\ruff.exe format --check src tests scripts
.\.venv-pipeline\Scripts\python.exe -m pip check
```

常规安装可直接 `python -m venv .venv-pipeline`。本次环境的 ensurepip / pip 临时目录权限受限，使用项目内 `.tmp` 作为 TEMP/TMP，并通过外层 pip 给新环境安装依赖及 pip。沙箱中 asyncio 初始化卡在 Windows socketpair 的本机连接，诊断后在允许本机回环的执行环境完成异步测试；没有因此调用外部模型或搜索 API。

## 自动化测试覆盖

- 输入和业务协议：空白字段、非法平台、重复平台、异常时长、缺镜头字段、镜头编号、镜头时长求和、未知来源、人工修改缺反馈。
- Agent 结构化输出：四个角色分别返回不合法结果，准确触发有限 Schema 重试，且不会进入后续成功状态。
- State 与路由：run_id 关联、历史保留、重复运行 ID 拒绝、请求平台过滤、审核 PASS/REJECT 分支。
- 审核回退：第一次拒绝后保留选题，第二次脚本接收上一版及具体审核建议，并生成修改后的画面。
- 内容审核上限：分别验证 1、2、3 次上限，无多执行一次的问题。
- 人工节点：真实 interrupt 产生载荷；无效决策不破坏检查点；approve、revise、abort 均验证；人工追加修改计数、上限和再次审核均验证。
- 人工批准边界：保留自动拒绝记录；不能跳过确定性规则失败。
- 工具异常：连接失败、HTTP 401/429/500、空结果、缺响应字段；没有静默使用 Mock 替代失败的真实接口。
- 模型异常：暂时连接错误恢复、认证错误立即失败、Schema 校验后携带反馈重试。
- 并行适配：屏障测试要求三个分支同时到达才继续；任一平台失败时整体 failed，局部方案保留但不产生成功分发结果。

初次执行暴露了 LangGraph msgpack 对 Pydantic HttpUrl 的序列化不兼容。已将 URL 序列化为字符串，并为检查点配置项目模型的明确类型白名单。最终回归结果覆盖完整运行与人工恢复，未保留此失败项。

## CLI 实测

| 场景 | 最终状态 | 审核次数 | 退出码 |
|---|---|---:|---:|
| 正常通过 | succeeded | 1 | 0 |
| 首次拒绝后修改 | succeeded | 2 | 0 |
| 连续拒绝并直接失败 | failed | 3 | 1 |
| 连续拒绝等待人工 | awaiting_human | 3 | 2 |
| 连续拒绝后人工批准 | succeeded | 3 | 0 |
| 连续拒绝后人工取消 | cancelled | 3 | 1 |

[CLI 回归摘要](../reports/cli_validation.json) 保留各场景的状态、审核次数和退出码。`validate_cli.py` 启动实际 CLI 进程，并保存各场景的完整结果到指定目录。

## 十品类选题与脚本评估

每类都执行 `Topic → Script → Review → 三平台适配`，默认需求为 60 秒。每类检索一条明确标记的合成素材，预期热度均为 medium，热度依据说明为模拟估计。完整来源、推荐理由和输出见 JSON 中各 case 的 result。

| 品类 | 实际选题方向 | 端到端 | 时长 / 镜头 | Schema、引用与规则 |
|---|---|---|---|---|
| 科技 | AI 助手的任务拆解 | 成功 | 60 秒 / 6 | 通过 |
| 美食 | 家常炒饭的备料顺序 | 成功 | 60 秒 / 6 | 通过 |
| 旅行 | 周末轻装出行清单 | 成功 | 60 秒 / 6 | 通过 |
| 健身 | 办公间隙的轻活动 | 成功 | 60 秒 / 6 | 通过 |
| 时尚 | 基础款衣物的搭配 | 成功 | 60 秒 / 6 | 通过 |
| 游戏 | 游戏设置的整理 | 成功 | 60 秒 / 6 | 通过 |
| 教育 | 知识卡片的复习 | 成功 | 60 秒 / 6 | 通过 |
| 汽车 | 出发前的物品检查 | 成功 | 60 秒 / 6 | 通过 |
| 影视娱乐 | 用分镜观察叙事 | 成功 | 60 秒 / 6 | 通过 |
| 数码产品 | 手机桌面的整理 | 成功 | 60 秒 / 6 | 通过 |

实测机械指标：10/10 个品类包含品类关键词与非空推荐理由；10/10 引用来自对应搜索结果；10/10 来源模式标记一致；10/10 镜头求和为 60 秒，每镜头 10 秒；10/10 无默认节奏或台词密度规则问题；每例完成 1 次自动审核、3 份平台方案。上述维度全部通过。

内容分析：选题方向与品类日常需求具有直观对应关系，推荐理由集中于“具体问题 + 可演示步骤”，可用于验证完整性和输入输出关联。脚本包含开场、准备、操作、观察、应用、互动，画面字段包含对应品类的演示创意。通用台词与等长镜头明显重复，不能证明专业深度、自然口语、信息节奏或真实创作能力。Mock 审核的 4 分为测试预设，不能作为内容质量评分引用。

“编造热点”检查只验证来源 ID、模拟标记和系统受控元数据；本次没有将合成数据宣称为真实热搜。自动检查不能判断任意文本的事实真伪，也没有独立人工评估。真实搜索时仍需核查新闻日期、证据支持程度与模型新增断言。

## 未验证项与下一步

最终没有失败的自动化用例。真实模型、Tavily 网络服务、Linux/Python 3.11 CI 尚未在本机执行，仓库仅提供对应集成与 CI 配置。

下一步优先配置真实凭据并使用相同命令重跑十品类；以人工标注样本评价相关性、事实支持、口播可读性与分镜可拍摄性；按导师反馈校准审核阈值。需要跨进程恢复时再接入持久检查点，保留当前的人工决策审计协议。
