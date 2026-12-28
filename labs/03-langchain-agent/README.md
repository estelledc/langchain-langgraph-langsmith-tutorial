# 03-langchain-agent · 接入 LangChain create_agent

> 当前状态：`implemented` — 已实现（离线单测已覆盖，真实模型或可选扩展按需配置验证）

在代码层权限与预算外壳内部接入 LangChain `create_agent`，用中间件限制调用次数，并对结构化输出做确定性引用核对。

- **核心问题**：标准“思考 → 调工具 → 结构化输出”循环就能解决的问题，怎么把它关进可测试的安全外壳里？
- **前置实验**：[02-tool-contracts](../02-tool-contracts/README.md)
- **关键产物**：LangChainResearchRuntime
- **覆盖能力**：`create-agent`, `structured-output`, `tool-loop`

## 1. 为什么朴素做法会出问题

直接把工具和 Prompt 塞给 `create_agent`，既不配调用次数上限，也不校验模型输出的引用编号，结果模型在工具报错时无限循环烧光 Token，或者在最终答案里编造 `[fx-does-not-exist]` 骗过上层。

## 2. 输入 → 处理 / 状态 → 输出

- **输入**：`RunRequest` + 显式依赖注入的 `BaseChatModel` + `SearchPort` + `RunContext`
- **处理**：
  1. 进入 `create_agent` 前先执行 `ToolPolicy.authorize()` 与 `request.budget.max_model_calls >= 1` 硬检查。
  2. 挂入 `ModelCallLimitMiddleware(run_limit=max_model_calls)`、`ToolCallLimitMiddleware(run_limit=max_tool_calls)`、`trusted_research_system_prompt()` 与 `ToolStrategy(ModelResearchAnswer)`。
  3. 拦截工具调用采集到的原始 `Evidence`：先过 `safe_evidence()` 去注入，再过 `validate_citations()` 核对模型返回的每个 `evidence_id`。
- **输出**：与其他运行时结构完全一致的 `RunResult`（上游 SDK 报错明确落入 `ErrorLayer.PROVIDER` 且 `retryable=True`）。

预期可观察的关键步骤：

```text
validate → agent → verify
```

## 3. 最小可跟算例

在离线测试中用 Mock `create_agent` 验证三条关键边界分支：

```text
分支 A（预算为 0）：RunRequest(budget=Budget(max_model_calls=0))
  → 根本不调用 create_agent → RunResult(status="blocked", termination_reason="model_budget_exhausted", tool_calls=())

分支 B（模型编造引用）：工具返回 fx-langgraph-memory-v1，模型输出 citations=[{"evidence_ids": ["fx-does-not-exist"]}]
  → validate_citations() 返回 False → RunResult(status="failed", termination_reason="citation_contract_failed", errors=[INVALID_CITATION])

分支 C（模型接口超时）：agent.invoke() 抛出 TimeoutError("upstream timeout")
  → RunResult(status="failed", termination_reason="agent_runtime_error", errors=[ErrorLayer.PROVIDER, retryable=True])
```

## 4. 代码入口与动手运行

相关源码与测试文件：

- [`src/agent_lab/runtimes/langchain_agent.py`](../../src/agent_lab/runtimes/langchain_agent.py)
- [`src/agent_lab/prompts.py`](../../src/agent_lab/prompts.py)
- [`src/agent_lab/data/prompts/trusted_research_system_v1.txt`](../../src/agent_lab/data/prompts/trusted_research_system_v1.txt)
- [`src/agent_lab/adapters/models.py`](../../src/agent_lab/adapters/models.py)
- [`tests/security/test_security_boundaries.py`](../../tests/security/test_security_boundaries.py)

运行命令：

```bash
uv run pytest tests/security/test_security_boundaries.py
```

**预期现象**：离线安全测试全部通过，覆盖零模型预算、越权/写操作审批、正常带引用输出、上游 Provider 异常、查无证据拒答、提示注入隔离、缺结构化输出与伪造引用拦截；接入真实模型时再执行 `uv sync --extra provider-openai` 并显式传入模型实例。

## 5. 主动制造失败与检查点

不要只跑正常路径，重点核对以下失败场景：

- `model-budget-zero`
- `unauthorized-tool`
- `approval-required`
- `provider-error`
- `invalid-citation`

确定性校验断言：

- `model-is-injected`
- `provider-error-stays-provider-layer`
- `fabricated-citation-fails`

对应的测试与评测文件：

- [`tests/security/test_security_boundaries.py`](../../tests/security/test_security_boundaries.py)

## 6. 失效边界与工程代价

`create_agent` 样板代码少、上手快，适合简单的工具循环；但一旦需要显式条件路由、人工审批挂起恢复或细粒度状态快照，就应该切换到 LangGraph。

[返回全部实验目录](../README.md)
