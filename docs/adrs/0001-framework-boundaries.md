# ADR 0001：框架与模块边界

状态：已采纳

## 决策

项目采用单向收敛的分层结构：

```text
domain ← application ← capabilities ← runtimes / adapters
```

- `domain`：只依赖 Python 标准库和 Pydantic，定义请求、预算、证据、引用、错误和结果模型。
- `application`：负责权限检查、提示注入过滤、引用核对和单次调用上下文，不感知具体模型提供商。
- `capabilities`：定义工具、检索、记忆和审批的接口规范与本地实现。
- `runtimes`：分别用普通 Workflow、LangChain `create_agent`、自定义 LangGraph 和 Deep Agents 实现同一套任务接口。
- `evaluation`：直接读取统一的 `RunResult` 做确定性断言，不绑定任何外部追踪平台。

## 为什么这样做

大模型框架的 API 迭代很快，但如果把业务数据结构、失败样例和回归测试直接绑死在某个框架的对象（比如框架专属的 `Message` 或 `AgentState`）上，每次升级框架都要重写整个测试集。

把领域模型抽到最内层之后：
- LangChain `create_agent` 只负责“标准工具调用循环”；
- LangGraph 只负责“需要显式状态、条件路由、断点恢复或人工审批的图”；
- Deep Agents 只作为可选实验扩展，在长任务或上下文隔离确实测出收益时再启用。

## 硬约束

- 核心包绝不默认 `import deepagents` 或具体模型厂商 SDK。
- 可选适配器必须延迟 `import`，缺依赖时返回清晰的安装命令提示。
- 所有运行时都必须接收同一个 `RunRequest` 并返回同一个 `RunResult`，确保能在同一批用例上横向对比。
