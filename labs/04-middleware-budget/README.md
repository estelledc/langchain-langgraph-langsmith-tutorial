# 04-middleware-budget · 权限策略、中间件与预算上限

> 当前状态：`executable` — 可执行（已完成离线实现与自动化测试）

用纯代码层的 ToolPolicy 和调用预算守住权限、副作用审批与次数上限，绝不依赖 Prompt 自律。

- **核心问题**：为什么“请在 Prompt 里写明不要越权”在工程上根本靠不住？
- **前置实验**：[03-langchain-agent](../03-langchain-agent/README.md)
- **关键产物**：ToolPolicy 与预算检查逻辑
- **覆盖能力**：`policy-shell`, `model-budget`, `tool-budget`

## 1. 为什么朴素做法会出问题

只在 System Prompt 里写“你最多调 3 次工具、没有权限别查库”，一旦遇到复杂上下文或提示注入，模型依然会越权调用或陷入死循环。

## 2. 输入 → 处理 / 状态 → 输出

输入：`RunRequest(allowed_capabilities, budget)` + `ToolSpec(capability, required_permissions, side_effect)` + `RunContext.permissions`
处理：`ToolPolicy.authorize()` 依次核对能力白名单、用户权限集合与副作用级别（写操作直接要求人工审批）；运行时在调用前核对 `max_tool_calls >= 1`。
输出：`PolicyDecision(allowed, reason, approval_required)`；被拒时直接返回 `RunStatus.BLOCKED` 或 `APPROVAL_REQUIRED`，工具调用次数为 0。

预期可观察的关键步骤：

```text
authorize → agent
```

## 3. 代码入口与动手运行

相关源码与测试文件：

- [`src/agent_lab/application/policies.py`](../../src/agent_lab/application/policies.py)
- [`src/agent_lab/runtimes/langchain_agent.py`](../../src/agent_lab/runtimes/langchain_agent.py)

运行命令：

```bash
uv run agent-lab eval --suite fast
```

**预期现象**：`fast` 评测集中的越权用例、未授权能力用例和零预算用例全部在 `authorize` 阶段被拦截，`tool_calls == 0` 且评测全部 `PASS`。

## 4. 主动制造失败与检查点

不要只跑正常路径，重点核对以下失败场景：

- `missing-permission`
- `tool-budget-zero`
- `capability-not-allowed`

确定性校验断言：

- `denied-before-tool-call`
- `budgets-are-deterministic`

关联评测集：`trusted-research-fast-v1`

## 5. 工程代价与取舍

代码层硬拦截会增加一层权限配置维护成本，但把“概率性遵守规则”变成了“100% 确定性执行”，是生产系统必备的安全底线。

[返回全部实验目录](../README.md)
