# 03-langchain-agent · 接入 LangChain create_agent

> 当前状态：`implemented` — 已实现（代码已就位，真实模型路径需单独配置 API 验证）

在代码层权限与预算外壳内部接入 LangChain 标准模型-工具循环，并强制要求返回带引用编号的结构化结果。

- **核心问题**：标准工具循环已经能解决的问题，还有必要自己手写复杂状态图吗？
- **前置实验**：[02-tool-contracts](../02-tool-contracts/README.md)
- **关键产物**：LangChainResearchRuntime
- **覆盖能力**：`create-agent`, `structured-output`, `tool-loop`

## 1. 为什么朴素做法会出问题

直接把工具列表和系统提示丢给 `create_agent`，不注入预算限制也不校验结构化输出，模型可能在工具报错后无限重试烧光 Token，或者在最终回答里编造不存在的引用编号。

## 2. 输入 → 处理 / 状态 → 输出

输入：`RunRequest` + 显式注入的 `BaseChatModel` + `RunContext`
处理：先由代码检查 `max_model_calls >= 1` 与权限 → 调用 `create_agent` 执行模型-工具循环并收集结构化输出 → 对引用编号执行确定性校验。
输出：统一的 `RunResult`（模型服务异常时明确落入 `ErrorLayer.PROVIDER`，不伪装成普通业务失败）。

预期可观察的关键步骤：

```text
validate → agent → verify
```

## 3. 代码入口与动手运行

相关源码与测试文件：

- [`src/agent_lab/runtimes/langchain_agent.py`](../../src/agent_lab/runtimes/langchain_agent.py)
- [`tests/security/test_security_boundaries.py`](../../tests/security/test_security_boundaries.py)

运行命令：

```bash
uv run pytest tests/security/test_security_boundaries.py
```

**预期现象**：离线安全测试会验证模型预算为 0 时直接拦截、外部检索输出被标记为不可信、不会触发未授权工具调用；如需跑真实模型，需先执行 `uv sync --extra provider-openai` 并显式传入模型实例。

## 4. 主动制造失败与检查点

不要只跑正常路径，重点核对以下失败场景：

- `model-budget-zero`
- `provider-error`
- `invalid-citation`

确定性校验断言：

- `model-is-injected`
- `provider-error-is-not-score`
- `tool-output-untrusted`

关联评测集：`live-provider-candidate`

## 5. 工程代价与取舍

`create_agent` 集成快、样板代码少，适合简单的“思考 → 调工具 → 回答”循环；但一旦需要精细的分支路由、人工审批挂起或状态断点恢复，就该切到 LangGraph。

[返回全部实验目录](../README.md)
