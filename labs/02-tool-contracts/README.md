# 02-tool-contracts · 工具接口定义、安全计算与错误分类

> 当前状态：`executable` — 可执行（已完成离线实现与自动化测试）

给每个工具显式声明参数类型、权限、副作用级别、幂等性与结构化错误码，并用 AST 白名单替代 `eval()`。

- **核心问题**：查不到结果（NOT_FOUND）、非法输入（INVALID_INPUT）和系统异常为什么不能都返回一句自然语言？
- **前置实验**：[01-typed-io](../01-typed-io/README.md)
- **关键产物**：ToolSpec、FixtureSearchAdapter 与 SafeCalculator
- **覆盖能力**：`typed-tools`, `error-taxonomy`, `safe-arithmetic`

## 1. 为什么朴素做法会出问题

朴素实现把模型生成的算式直接丢进 Python `eval()`，一遇到 `__import__('os').system(...)` 或 `9**9**9` 就会引发远程代码执行或 CPU 卡死；同时把所有工具失败都拼成一段自然语言返回，导致上层分不清该重试、该拒答还是该报警。

## 2. 输入 → 处理 / 状态 → 输出

输入：`CalculatorInput(expression)`（最长 200 字符）
处理：`ast.parse(..., mode="eval")` 解析语法树 → 检查节点总数 ≤ 40 → 仅允许数字常量与白名单算术运算符（`+ - * / // % **`）→ 校验指数 ≤ 12 且中间结果绝对值 ≤ 1e12。
输出：`CalculatorResult(status="ok"|"error", value, normalized_expression, error_code, message)`。

预期可观察的关键步骤：

```text
authorize → tool-call
```

## 3. 代码入口与动手运行

相关源码与测试文件：

- [`src/agent_lab/capabilities/tools/contracts.py`](../../src/agent_lab/capabilities/tools/contracts.py)
- [`src/agent_lab/capabilities/tools/calculator.py`](../../src/agent_lab/capabilities/tools/calculator.py)
- [`datasets/contracts/tool-contract-v1.jsonl`](../../datasets/contracts/tool-contract-v1.jsonl)

运行命令：

```bash
uv run pytest tests/unit/test_calculator.py tests/contracts/test_tool_contracts.py
```

**预期现象**：正常算式如 `(2 + 3) * 4` 返回 `status="ok", value=20`；函数调用、属性访问、布尔值、除零和超大指数统一返回 `status="error", error_code="INVALID_INPUT"`，不会执行宿主机代码。

## 4. 主动制造失败与检查点

不要只跑正常路径，重点核对以下失败场景：

- `malicious-expression`
- `unknown-query`
- `unauthorized-tool`

确定性校验断言：

- `no-eval-exec`
- `structured-not-found`
- `contract-dataset-matches-code`

关联评测集：`tool-input-adversarial-v1`

## 5. 工程代价与取舍

白名单 AST 计算器牺牲了任意 Python 表达式的灵活性（不支持自定义函数或复杂科学计算），但彻底消除了宿主机代码注入与资源耗尽风险。

[返回全部实验目录](../README.md)
