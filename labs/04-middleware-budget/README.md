# 04-middleware-budget · 权限策略、审批边界与预算上限

> 当前状态：`executable` — 可执行（离线代码与自动化测试已就位）

用纯代码层的 `ToolPolicy` 和 `Budget` 守住能力白名单、用户权限、写操作审批与调用次数上限，绝不靠 Prompt 自律。

- **核心问题**：为什么“请在 Prompt 里写明不要越权”在工程上根本靠不住？
- **前置实验**：[03-langchain-agent](../03-langchain-agent/README.md)
- **关键产物**：ToolPolicy 与预算拦截逻辑
- **覆盖能力**：`policy-shell`, `model-budget`, `tool-budget`, `side-effect-approval`

## 1. 为什么朴素做法会出问题

只在 System Prompt 里嘱咐模型“没有权限别查库、最多调 3 次工具、写操作前先问用户”，一旦上下文变长或工具返回里夹带提示注入，模型依然会越权调用或陷入死循环。

## 2. 输入 → 处理 / 状态 → 输出

- **输入**：`RunRequest(allowed_capabilities, budget)` + `ToolSpec(capability, required_permissions, side_effect)` + `RunContext.permissions`
- **处理**：`ToolPolicy.authorize()` 按固定顺序做 3 次确定性判断：
  1. `spec.capability not in request.allowed_capabilities` → 拒绝（`BLOCKED` / `UNAUTHORIZED`）
  2. `spec.required_permissions - frozenset(permissions)` 非空 → 拒绝（`BLOCKED` / `UNAUTHORIZED`）
  3. `spec.side_effect in {WRITE, EXTERNAL_WRITE}` → 拦截（`APPROVAL_REQUIRED` / `APPROVAL_REQUIRED`）
  随后运行时在调工具前核对 `budget.max_tool_calls >= 1`（LangChain 运行时同时核对 `budget.max_model_calls >= 1`）。
- **输出**：`PolicyDecision(allowed, reason, approval_required)`；未放行时 `policy_denial_outcome()` 统一映射为终止结果，保证 `len(tool_calls) == 0`。

预期可观察的关键步骤：

```text
authorize
```

## 3. 最小可跟算例

用 `datasets/regression/trusted-research-v1.jsonl` 中的三条真实回归样例演示同一套规则如何在调工具前拦下非法请求：

| `case_id` | 输入变化 | 触发规则 | 最终输出 |
|---|---|---|---|
| `reg-capability-not-allowed` | `allowed_capabilities=[]` | 规则 1：能力不在白名单 | `status="blocked"`, `tool_calls=0`, `termination_reason="policy_denied"` |
| `reg-missing-permission` | `permissions=[]` | 规则 2：缺少 `fixture.search` | `status="blocked"`, `tool_calls=0`, `termination_reason="policy_denied"` |
| `reg-zero-tool-budget` | `budget.max_tool_calls=0` | 预算下限 `< 1` | `status="blocked"`, `tool_calls=0`, `termination_reason="tool_budget_exhausted"` |

## 4. 代码入口与动手运行

相关源码与测试文件：

- [`src/agent_lab/application/policies.py`](../../src/agent_lab/application/policies.py)
- [`src/agent_lab/runtimes/_common.py`](../../src/agent_lab/runtimes/_common.py)
- [`datasets/regression/trusted-research-v1.jsonl`](../../datasets/regression/trusted-research-v1.jsonl)
- [`tests/integration/test_workflow.py`](../../tests/integration/test_workflow.py)
- [`tests/security/test_security_boundaries.py`](../../tests/security/test_security_boundaries.py)

运行命令：

```bash
uv run agent-lab eval --suite fast
```

**预期现象**：`fast` 套件中的 3 条策略/预算回归用例在 `workflow` 和 `langgraph` 两套运行时上全部在 `authorize` 阶段拦截（`tool_calls == 0`），整体 18/18 次运行全部 `PASS`。

## 5. 主动制造失败与检查点

不要只跑正常路径，重点核对以下失败场景：

- `missing-permission`
- `tool-budget-zero`
- `capability-not-allowed`
- `write-without-approval`

确定性校验断言：

- `denied-before-tool-call`
- `budgets-are-deterministic`
- `write-tool-returns-approval-required`

对应的测试与评测文件：

- [`evals/suites/fast.yaml`](../../evals/suites/fast.yaml)
- [`datasets/regression/trusted-research-v1.jsonl`](../../datasets/regression/trusted-research-v1.jsonl)
- [`tests/security/test_security_boundaries.py`](../../tests/security/test_security_boundaries.py)

## 6. 失效边界与工程代价

代码层硬拦截要求为每个工具维护 `ToolSpec` 和权限集合，初期配置稍重；但它把“概率性遵守”升级为“100% 确定性守门”，是上线前的硬底线。

[返回全部实验目录](../README.md)
