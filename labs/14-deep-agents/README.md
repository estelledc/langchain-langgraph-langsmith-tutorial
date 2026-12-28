# 14-deep-agents · Deep Agents 可选扩展与延迟加载边界

> 当前状态：`implemented` — 已实现（离线单测已覆盖，真实模型或可选扩展按需配置验证）

通过延迟 `import` 的可选适配器接入 Deep Agents，把实验性重框架关在核心依赖之外，只在长任务确实测出收益时再启用。

- **核心问题**：怎么在不污染核心依赖和主干 CI 的前提下，接入规划、文件系统上下文或子 Agent 等重型 Harness？
- **前置实验**：[06-langgraph-runtime](../06-langgraph-runtime/README.md)
- **关键产物**：延迟加载的 Deep Agents 适配器（adapters/deepagents.py）
- **覆盖能力**：`optional-dependency`, `lazy-import`, `deep-agent-boundary`

## 1. 为什么朴素做法会出问题

把尚在快速演进的实验性框架写死进核心依赖，上游一改接口就把整个主干测试拖垮；或者在 2 步检索就能答完的简单问题上也启动规划器和子 Agent，平白多花几倍延迟和 Token。

## 2. 输入 → 处理 / 状态 → 输出

- **输入**：显式传入的 `model`、`tools`、`system_prompt` 和可选 `subagents`
- **处理**：`create_experimental_deep_agent()` 在函数体内延迟执行 `from deepagents import create_deep_agent`；若未安装 `experimental` extra，捕获 `ImportError` 并抛出带安装命令提示的 `RuntimeError`；若已安装，则透传参数（`subagents or []`）创建 Harness。
- **输出**：延迟构建的 Deep Agent 实例，或清晰的安装提示错误。

预期可观察的关键步骤：

```text
lazy-import → create-deep-agent
```

## 3. 最小可跟算例

离线测试验证缺依赖与已安装两条路径（`test_optional_adapters_fail_with_install_hint_and_delegate_when_present`）：

```text
路径 1（默认离线环境，未装 experimental extra）：
  调用 create_experimental_deep_agent(model=..., tools=[], system_prompt="test")
  → 抛出 RuntimeError("experimental 未安装；运行 `uv sync --extra experimental`")

路径 2（安装了 experimental extra 后）：
  调用 create_experimental_deep_agent(model=m, tools=["t1"], system_prompt="sys")
  → 委托给 deepagents.create_deep_agent(model=m, tools=["t1"], system_prompt="sys", subagents=[])
```

## 4. 代码入口与动手运行

相关源码与测试文件：

- [`src/agent_lab/adapters/deepagents.py`](../../src/agent_lab/adapters/deepagents.py)
- [`src/agent_lab/adapters/models.py`](../../src/agent_lab/adapters/models.py)
- [`pyproject.toml`](../../pyproject.toml)
- [`tests/security/test_security_boundaries.py`](../../tests/security/test_security_boundaries.py)

运行命令：

```bash
uv run pytest tests/security/test_security_boundaries.py -k optional_adapters
# 如需安装真实 Deep Agents 包（uv.lock 锁定 deepagents 0.6.12）：
# uv sync --extra experimental
```

**预期现象**：默认离线环境下不装 `deepagents` 和 `langchain-openai` 也能全量通过测试；缺包时报错信息直接给出对应的 `uv sync --extra ...` 命令。

## 5. 主动制造失败与检查点

不要只跑正常路径，重点核对以下失败场景：

- `missing-extra`
- `dependency-drift`
- `needless-delegation`

确定性校验断言：

- `core-never-imports-deepagents`
- `clear-install-hint-on-missing-extra`

对应的测试与评测文件：

- [`tests/security/test_security_boundaries.py`](../../tests/security/test_security_boundaries.py)

## 6. 失效边界与工程代价

把重型 Harness 放进可选扩展能保护主干稳定性和最小安装体积；真正启用 Deep Agents 前，应先用同一批回归数据集对照单图 LangGraph 基线测出准确率、延迟和 Token 账单的净收益。

[返回全部实验目录](../README.md)
