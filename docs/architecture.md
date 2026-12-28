# 系统架构

这个项目的核心设计原则只有一句话：**把确定性规则写死在 Python 代码里，只把真正需要理解与综合的工作交给大模型。**

## 分层与依赖方向

```mermaid
flowchart TD
    Domain["domain：数据结构与不变量（纯 Pydantic）"] --> Application["application：权限校验、上下文、策略过滤"]
    Application --> Capabilities["capabilities：工具、检索、记忆接口"]
    Capabilities --> Workflow["确定性 Workflow"]
    Capabilities --> LC["LangChain create_agent"]
    Capabilities --> LG["自定义 LangGraph"]
    Capabilities --> DA["Deep Agents（可选扩展）"]
    Workflow --> Result["统一输出 RunResult"]
    LC --> Result
    LG --> Result
    DA --> Result
    Result --> Eval["Trace → 数据集 → 确定性评测 → 回归检查"]
```

代码依赖严格单向收敛，外层适配可以随时换，内层核心保持稳定：

```text
domain ← application ← capabilities ← runtimes / adapters
```

- `src/agent_lab/domain/` 只依赖标准库和 Pydantic，绝对不 import LangChain、LangGraph、LangSmith、Deep Agents 或任何模型 SDK。
- 无论底层跑的是普通 Python 函数、LangChain Agent 还是 LangGraph 状态图，输入都是同一个 `RunRequest`，输出都是同一个 `RunResult`。

## 代码管什么，模型管什么

很多 Agent 系统不稳定，是因为把“必须 100% 遵守的规则”写进了 Prompt，指望模型自觉听话。本仓库把职责切得很清楚：

| 交给确定性代码（100% 严格执行） | 交给大模型（发挥语言与规划能力） |
|---|---|
| 输入输出 Schema 校验、用户权限与能力白名单 | 理解模糊的用户提问 |
| 工具副作用标记、幂等键、超时与重试上限 | 开放式规划与动态选择工具 |
| 模型调用次数、工具调用次数与最大步数预算 | 综合多条检索证据生成可读结论 |
| 检索结果去注入过滤与引用 ID 完整性核对 | 组织自然语言解释与追问 |
| 状态流转、人工审批中断点与评测断言 | — |

## 上下文、会话状态与长期记忆怎么分

聊天记录不是长期记忆，密钥也不能塞进状态快照。项目把运行时数据按生命周期分成五类：

| 数据类别 | 存活范围 | 存放位置 | 典型内容 |
|---|---|---|---|
| **Runtime Context** | 单次调用（不可序列化） | `RunContext` | 用户 ID、租户 ID、权限集合、数据库/API 客户端、密钥 |
| **Thread State** | 单次会话 / 任务线程 | LangGraph State + Checkpointer | 当前任务请求、已查到的候选证据、执行轨迹、审批中断点 |
| **Semantic Memory** | 跨会话持久化 | Memory Store | 经审批确认的长期事实与用户偏好 |
| **Episodic Memory** | 跨会话持久化 | Memory Store | 经过筛选的历史成功或失败执行摘要 |
| **Procedural Memory** | 版本化配置 / 代码 | 仓库文件或受控配置 | 系统 Prompt、权限策略、工作流定义、Skill 说明 |

## 什么时候选哪种运行时

不要因为某个框架更新、更复杂就默认用它，按实际需求选最轻的方案：

| 你的任务特征 | 推荐方案 |
|---|---|
| 步骤完全固定、不需要模型临场决策 | 普通 Python Workflow（`TrustedResearchWorkflow`） |
| 需要模型自主决定调哪个工具，但流程简单 | LangChain `create_agent`（`LangChainResearchRuntime`） |
| 需要显式条件分支、状态断点恢复或人工审批（HITL） | 自定义 LangGraph（`LangGraphResearchRuntime` / `approval.py`） |
| 超长任务、需要文件系统卸载上下文或验证子 Agent 收益 | Deep Agents 可选扩展（`adapters/deepagents.py`） |

## 架构决策记录（ADR）

每项关键设计取舍都有对应的短文档记录原因与边界：

- [ADR 0001：框架与模块边界](adrs/0001-framework-boundaries.md)
- [ADR 0002：输入输出数据结构与不变量](adrs/0002-domain-contracts.md)
- [ADR 0003：评测状态与分级规则](adrs/0003-evaluation-semantics.md)
- [ADR 0004：上下文与长期记忆分层](adrs/0004-memory-model.md)
- [ADR 0005：工具权限与执行安全](adrs/0005-tool-security.md)
- [ADR 0006：模型提供商与可选依赖策略](adrs/0006-provider-strategy.md)
