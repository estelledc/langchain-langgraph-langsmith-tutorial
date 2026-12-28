# Agent Engineering Labs（15 篇可执行实验）

这套实验不按框架 API 手册排顺序，而是按真实工程问题推进：先用最简单的离线 Python 流水线把数据结构、工具安全、状态流转、检索引用和自动化评测做扎实，再决定要不要引入更重的运行时或可选扩展。

## 第一阶段：基础数据结构与工具安全（00–02）

先决定要不要上 Agent，再用强类型契约和白名单 AST 工具把输入输出与安全边界锁死在代码里。

| 实验 | 状态 | 核心产物 | 解决什么问题 |
|---|---|---|---|
| [00-no-agent-baseline · Agent、Workflow 与普通程序](00-no-agent-baseline/README.md) | `executable` | TrustedResearchWorkflow | 这个问题是不是用普通固定流水线就能解，根本不需要 Agent？ |
| [01-typed-io · 强类型输入输出与状态不变量](01-typed-io/README.md) | `executable` | 领域数据结构（FrozenModel + RunResult 校验器） | 哪些业务不变量应该在构造对象时直接抛错，而不是指望模型或调用方自觉遵守？ |
| [02-tool-contracts · 工具接口定义、安全计算与错误分类](02-tool-contracts/README.md) | `executable` | ToolSpec、ToolErrorCode 与 SafeCalculator | 查不到结果（NOT_FOUND）、非法输入（INVALID_INPUT）和系统异常为什么不能都返回一句自然语言？ |

## 第二阶段：运行时、预算与上下文隔离（03–07）

把权限和预算挡在模型调用之前，再把同一任务分别跑在 LangChain create_agent、LangGraph 状态图和人工审批中断流上。

| 实验 | 状态 | 核心产物 | 解决什么问题 |
|---|---|---|---|
| [03-langchain-agent · 接入 LangChain create_agent](03-langchain-agent/README.md) | `implemented` | LangChainResearchRuntime | 标准“思考 → 调工具 → 结构化输出”循环就能解决的问题，怎么把它关进可测试的安全外壳里？ |
| [04-middleware-budget · 权限策略、审批边界与预算上限](04-middleware-budget/README.md) | `executable` | ToolPolicy 与预算拦截逻辑 | 为什么“请在 Prompt 里写明不要越权”在工程上根本靠不住？ |
| [05-context-engineering · 上下文隔离与敏感信息边界](05-context-engineering/README.md) | `executable` | RunContext 与 safe_evidence 提示注入过滤器 | 哪些数据可以写进可持久化状态快照，哪些必须隔离在单次运行时上下文里？ |
| [06-langgraph-runtime · 用 LangGraph 实现显式状态图](06-langgraph-runtime/README.md) | `executable` | LangGraphResearchRuntime | 引入自定义状态图多写了哪些代码，具体换来了哪些能力？ |
| [07-persistence-hitl · 状态持久化、人工审批中断与恢复](07-persistence-hitl/README.md) | `executable` | build_approval_graph 与可注入 Checkpointer | 传了同一个 `thread_id`，在什么条件下才真的能从上次中断的地方继续执行？ |

## 第三阶段：证据优先检索与长期记忆（08–09）

把检索原文变成带哈希的不可信 Evidence，强制绑定引用 ID；把单次对话状态和跨会话长期记忆彻底分开。

| 实验 | 状态 | 核心产物 | 解决什么问题 |
|---|---|---|---|
| [08-evidence-first-rag · 证据优先检索与引用校验](08-evidence-first-rag/README.md) | `executable` | FixtureSearchAdapter 与引用完整性核对 | 如何用确定性代码证明回答里的结论确实来自检索证据，而不是模型顺手编造的？ |
| [09-memory-engineering · 长期记忆分层与审批写入](09-memory-engineering/README.md) | `executable` | InMemoryStore（带审批与版本控制的记忆存储） | 哪些对话内容有资格沉淀成长期记忆，怎么防止一次错误对话永久污染后续所有会话？ |

## 第四阶段：观测、四态评测、部署与可选扩展（10–14）

用动作级 Trace 和确定性评测器建好回归门禁，配置本地 LangGraph Server 与 CI，并在需要时按需接入 Deep Agents。

| 实验 | 状态 | 核心产物 | 解决什么问题 |
|---|---|---|---|
| [10-observability · 结构化追踪（Trace）与指标记录](10-observability/README.md) | `executable` | TraceRecorder、TraceEvent 与 RunMetrics | 拿到一条失败的运行记录后，怎么在 30 秒内定位是权限拦截、检索未命中还是引用校验失败？ |
| [11-agent-evals · 状态、单步、轨迹与归因的确定性评测](11-agent-evals/README.md) | `executable` | 五类确定性 Grader 与四态汇总统计 | 哪些 Agent 失败完全可以用确定性代码 100% 判定，根本不需要花钱请 LLM 当裁判？ |
| [12-regression-engineering · 回归测试集与版本化验证报告](12-regression-engineering/README.md) | `executable` | 分层 JSONL 数据集、SuiteRunner 与 VerificationPassport | 怎么确保今天修好的一个 Agent Bug，下周改 Prompt 或升框架时不会悄悄复发？ |
| [13-deployment · LangGraph Server 蓝图与 CI 验证流水线](13-deployment/README.md) | `configured` | langgraph.json、deployment.py 与 .github/workflows/ci.yml | 本地单测绿了、CI 全绿了、线上服务真能扛流量，这三件事之间到底差什么？ |
| [14-deep-agents · Deep Agents 可选扩展与延迟加载边界](14-deep-agents/README.md) | `implemented` | 延迟加载的 Deep Agents 适配器（adapters/deepagents.py） | 怎么在不污染核心依赖和主干 CI 的前提下，接入规划、文件系统上下文或子 Agent 等重型 Harness？ |

## 状态说明

- `executable`：离线代码与自动化测试已完整就位，拉下来无需 API Key 即可运行。
- `implemented`：核心适配代码与离线 Mock 测试已就位；接入真实大模型或可选扩展时按需安装 extra 验证。
- `configured`：本地服务入口（`langgraph.json`）与 CI 校验已配好，不等同于已上线生产环境。
