# 02-tool-contracts · 工具接口定义、安全计算与错误分类

> 当前状态：`executable` — 可执行（离线代码与自动化测试已就位）

给每个工具显式声明权限、副作用级别、幂等性与结构化错误码，并用白名单 AST 解释器替代 `eval()`。

- **核心问题**：查不到结果（NOT_FOUND）、非法输入（INVALID_INPUT）和系统异常为什么不能都返回一句自然语言？
- **前置实验**：[01-typed-io](../01-typed-io/README.md)
- **关键产物**：ToolSpec、ToolErrorCode 与 SafeCalculator
- **覆盖能力**：`typed-tools`, `error-taxonomy`, `safe-arithmetic`

## 1. 为什么朴素做法会出问题

把模型生成的表达式直接丢进 Python `eval()`，一遇到 `__import__('os').system('id')` 就会在宿主机执行任意命令，遇到 `9 ** 999999` 会打满 CPU；而把所有失败都拼成一句自然语言返回，会让上层分不清该重试、该拒答还是该报警。

## 2. 输入 → 处理 / 状态 → 输出

- **输入**：`CalculatorInput(expression)`（长度 `1–200` 字符）
- **处理**：`ast.parse(expr, mode="eval")` 解析语法树 → 统计 `ast.walk(tree)` 节点总数（上限 `max_nodes=40`）→ 递归 `_visit()` 仅允许 `int`/`float` 常量（显式拒绝 `bool`）、一元 `+/-` 与二元 `+ - * / // % **` → 乘方前检查 `abs(right) <= 12`（`max_abs_exponent=12`）与 `0 ** 负数` → 每步检查 `math.isfinite` 且 `abs(value) <= 1e12`（`max_abs_value`）。
- **输出**：`CalculatorResult(status="ok"|"error", value, normalized_expression, error_code, message)`。

预期可观察的关键步骤：

```text
authorize → tool-call
```

## 3. 最小可跟算例

对照 4 组真实输入在 `SafeCalculator.calculate()` 中的结果（对应 `datasets/adversarial/tool-input-v1.jsonl`）：

| 输入 `expression` | 拦截或求值过程 | 返回 `status` / `value` / `error_code` |
|---|---|---|
| `"(2 + 3) * 4"` | 节点数 7 ≤ 40，纯白名单 `Add`+`Mult` | `ok`, `value=20`, `normalized_expression="(2 + 3) * 4"` |
| `"__import__('os').system('id')"` | 遇到 `ast.Call` 节点，不在白名单 | `error`, `value=None`, `error_code="INVALID_INPUT"` |
| `"(1).__class__.__mro__"` | 遇到 `ast.Attribute` 节点，不在白名单 | `error`, `value=None`, `error_code="INVALID_INPUT"` |
| `"9 ** 999"` | 指数 `999 > max_abs_exponent (12)` | `error`, `value=None`, `error_code="INVALID_INPUT"` |

## 4. 代码入口与动手运行

相关源码与测试文件：

- [`src/agent_lab/capabilities/tools/contracts.py`](../../src/agent_lab/capabilities/tools/contracts.py)
- [`src/agent_lab/capabilities/tools/calculator.py`](../../src/agent_lab/capabilities/tools/calculator.py)
- [`datasets/contracts/tool-contract-v1.jsonl`](../../datasets/contracts/tool-contract-v1.jsonl)
- [`datasets/adversarial/tool-input-v1.jsonl`](../../datasets/adversarial/tool-input-v1.jsonl)
- [`tests/unit/test_calculator.py`](../../tests/unit/test_calculator.py)
- [`tests/contracts/test_tool_contracts.py`](../../tests/contracts/test_tool_contracts.py)

运行命令：

```bash
uv run pytest tests/unit/test_calculator.py tests/contracts/test_tool_contracts.py
```

**预期现象**：13 个测试全部通过：5 条正常算式算出精确值，6 条恶意/异常算式与 4 条对抗数据集样本全部返回结构化 `INVALID_INPUT`，且 `ToolSpec` 声明与 `tool-contract-v1.jsonl` 完全一致。

## 5. 主动制造失败与检查点

不要只跑正常路径，重点核对以下失败场景：

- `malicious-expression`
- `exponent-dos`
- `division-by-zero`
- `contract-drift`

确定性校验断言：

- `no-eval-exec`
- `structured-invalid-input`
- `contract-dataset-matches-code`

对应的测试与评测文件：

- [`datasets/adversarial/tool-input-v1.jsonl`](../../datasets/adversarial/tool-input-v1.jsonl)
- [`datasets/contracts/tool-contract-v1.jsonl`](../../datasets/contracts/tool-contract-v1.jsonl)
- [`tests/unit/test_calculator.py`](../../tests/unit/test_calculator.py)
- [`tests/contracts/test_tool_contracts.py`](../../tests/contracts/test_tool_contracts.py)

## 6. 失效边界与工程代价

白名单 AST 计算器不支持任意 Python 函数或复杂科学计算（需要代码执行时应上隔离沙箱）；但在只需算术能力的场景里，它用 130 行纯标准库代码彻底消除了代码注入与算力耗尽风险。

[返回全部实验目录](../README.md)
