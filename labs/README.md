# Agent Engineering Labs（25 篇实验指南）

这套实验不按框架 API 手册排顺序，而是按真实工程问题推进：先用最简单的离线 Python 流水线把数据结构、工具安全、状态流转、检索引用和自动化评测做扎实，再决定要不要引入更重的框架或前沿扩展。

## 核心实验（00–14）

从普通 Python 流水线起步，逐层建立输入输出类型校验、工具安全、状态流转、检索引用、长期记忆、观测追踪和自动化回归测试。

| 实验 | 当前状态 | 核心产物 | 解决什么问题 |
|---|---|---|---|
| [00-no-agent-baseline · Agent、Workflow 与普通程序](00-no-agent-baseline/README.md) | `executable` | TrustedResearchWorkflow | 这个问题是不是用普通固定流水线就能解，根本不需要 Agent？ |
| [01-typed-io · 强类型输入输出与状态不变量](01-typed-io/README.md) | `executable` | 领域数据结构（FrozenModel + RunResult 校验器） | 哪些业务不变量应该在构造对象时直接报错，而不是指望模型或调用方自觉遵守？ |
| [02-tool-contracts · 工具接口定义、安全计算与错误分类](02-tool-contracts/README.md) | `executable` | ToolSpec、FixtureSearchAdapter 与 SafeCalculator | 查不到结果（NOT_FOUND）、非法输入（INVALID_INPUT）和系统异常为什么不能都返回一句自然语言？ |
| [03-langchain-agent · 接入 LangChain create_agent](03-langchain-agent/README.md) | `implemented` | LangChainResearchRuntime | 标准工具循环已经能解决的问题，还有必要自己手写复杂状态图吗？ |
| [04-middleware-budget · 权限策略、中间件与预算上限](04-middleware-budget/README.md) | `executable` | ToolPolicy 与预算检查逻辑 | 为什么“请在 Prompt 里写明不要越权”在工程上根本靠不住？ |
| [05-context-engineering · 上下文隔离与敏感信息边界](05-context-engineering/README.md) | `executable` | RunContext 与安全证据过滤 | 哪些数据应该送进模型上下文，哪些只能留在代码运行时里？ |
| [06-langgraph-runtime · 用 LangGraph 实现显式状态图](06-langgraph-runtime/README.md) | `executable` | LangGraphResearchRuntime | 引入自定义状态图多写了哪些代码，具体换来了哪些能力？ |
| [07-persistence-hitl · 状态持久化、人工审批中断与恢复](07-persistence-hitl/README.md) | `executable` | build_approval_graph 与可注入 Checkpointer | 传了同一个 `thread_id`，在什么条件下才真的能从上次中断的地方继续执行？ |
| [08-evidence-first-rag · 证据优先检索与引用校验](08-evidence-first-rag/README.md) | `executable` | FixtureSearchAdapter 与引用核对 | 如何用代码证明回答里的结论确实来自检索证据，而不是模型顺手编造的？ |
| [09-memory-engineering · 长期记忆分层与审批写入](09-memory-engineering/README.md) | `executable` | InMemoryStore（带审批与版本控制的记忆存储） | 哪些对话内容有资格沉淀成长期记忆，怎么防止一次错误对话永久污染后续会话？ |
| [10-observability · 结构化追踪（Trace）与指标记录](10-observability/README.md) | `executable` | TraceRecorder 与 RunMetrics | 拿到一条失败的运行记录后，怎么在 30 秒内定位是权限拦截、工具查不到还是引用校验失败？ |
| [11-agent-evals · 状态、单步、轨迹与归因的确定性评测](11-agent-evals/README.md) | `executable` | 五类确定性 Grader 与四态汇总 | 哪些 Agent 失败完全可以用代码 100% 判定，根本不需要花钱请 LLM 当裁判？ |
| [12-regression-engineering · 回归测试集与版本化验证报告](12-regression-engineering/README.md) | `executable` | 分层 JSONL 数据集与 SuiteRunner | 怎么确保今天修好的一个 Agent Bug，下周改 Prompt 或升框架时不会悄悄复发？ |
| [13-deployment · LangGraph Server 配置与 CI 验证流水线](13-deployment/README.md) | `configured` | langgraph.json、deployment.py 与 GitHub Actions 工作流 | 本地构建通过、CI 全绿和线上服务真正可用，这三件事之间还差什么？ |
| [14-production-loop · 线上 Trace 回流到离线回归集](14-production-loop/README.md) | `scaffold` | 线上回流流程设计（当前为设计草案） | 真实线上流量里的报错 Trace，怎么安全、可追溯地变成下一版代码的回归测试？ |

## 前沿扩展（f01–f10）

针对长上下文、多 Agent 协作、代码沙箱、外部协议（MCP / A2A）和线上路由的进阶专题——先在基线数据上测出收益，再决定是否引入生产架构。

| 实验 | 当前状态 | 核心产物 | 解决什么问题 |
|---|---|---|---|
| [f01-filesystem-context · 用文件系统卸载长上下文](f01-filesystem-context/README.md) | `scaffold` | 文件系统上下文实验设计（当前为设计草案） | 把中间结果写到文件再按需读取，比直接塞进长 Prompt 到底省了多少成本、召回率有没有下降？ |
| [f02-context-compaction · 上下文压缩策略对比](f02-context-compaction/README.md) | `scaffold` | 压缩策略对照实验设计（当前为设计草案） | 压缩上下文省下的 Token，是否抵得过关键约束或数字被摘要丢掉的风险？ |
| [f03-agent-skills · 按需加载的 Agent Skills 与供应链安全](f03-agent-skills/README.md) | `scaffold` | Skill 安全加载设计（当前为设计草案） | 引入外部 Skill 到底是在复用知识，还是在给系统开一个提示注入后门？ |
| [f04-deep-agents · Deep Agents 可选适配器](f04-deep-agents/README.md) | `implemented` | 延迟加载的 Deep Agents 适配器 | 更重的 Harness 架构具体在哪些长任务上跑赢了普通 LangGraph，代价是什么？ |
| [f05-subagents · 子 Agent（Subagents）与上下文隔离](f05-subagents/README.md) | `scaffold` | 单/多 Agent 对比实验设计（当前为设计草案） | 拆成多个子 Agent 带来的并行收益，是否超过了协调成本和新增的错误面？ |
| [f06-sandboxed-code · 沙箱化代码执行](f06-sandboxed-code/README.md) | `scaffold` | 沙箱威胁模型与边界设计（当前为设计草案） | 允许 Agent 写并跑代码时，宿主机之外必须补齐哪些安全隔离？ |
| [f07-mcp · MCP 外部工具边界适配](f07-mcp/README.md) | `scaffold` | MCP 适配层设计（当前为设计草案） | 怎么享受 MCP 工具生态的便利，同时守住内部类型校验、权限控制和安全隔离？ |
| [f08-a2a · A2A 跨服务远程 Agent 协作](f08-a2a/README.md) | `scaffold` | 远程 Agent 协作设计（当前为设计草案） | 眼前这个协作场景真的需要跨网络远程协议，还是其实就是一个进程内的普通函数调用？ |
| [f09-online-evals · 线上抽样评测与告警](f09-online-evals/README.md) | `scaffold` | 线上评测策略设计（当前为设计草案） | 线上哪些指标掉下来应该立刻报警，哪些只需要抽样进人工复核队列？ |
| [f10-adaptive-routing · 基于数据指标的模型与架构自适应路由](f10-adaptive-routing/README.md) | `scaffold` | 路由基准实验设计（当前为设计草案） | 路由策略在用户提问分布变化时会怎么失效，怎么防止成本悄悄失控？ |

## 状态说明

- `executable`：已完成离线代码实现与自动化测试，拉下来直接可跑。
- `implemented`：核心代码已写好，但涉及外部模型或可选扩展，需要按需安装 extra 或配置 API Key 实测。
- `configured`：本地服务入口与 CI 校验已配好，不等同于已上线生产环境。
- `scaffold`：前沿或生产闭环专题，当前提供架构设计、失效模式与取舍分析，不虚标为已完成代码。

> 历史版本说明：早期 4 周 16 篇的 LangChain Tutorial Zero 已归档在 Git 标签 [`v1-legacy`](https://github.com/estelledc/langchain-langgraph-langsmith-tutorial/tree/v1-legacy)。
