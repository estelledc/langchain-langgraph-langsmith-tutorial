# f04-deep-agents · Deep Agents 可选适配器

> 当前状态：`implemented` — 已实现（代码已就位，真实模型路径需单独配置 API 验证）

通过延迟加载的可选适配器接入 Deep Agents，在同一批任务上验证“规划 + 文件系统 + 子 Agent”是否真的带来收益。

- **核心问题**：更重的 Harness 架构具体在哪些长任务上跑赢了普通 LangGraph，代价是什么？
- **前置实验**：[f03-agent-skills](../f03-agent-skills/README.md)
- **关键产物**：延迟加载的 Deep Agents 适配器
- **覆盖能力**：`deep-agent`, `planning`, `context-offload`

## 1. 为什么朴素做法会出问题

把实验性框架直接写进核心依赖，一旦上游包更新或接口变动就拖垮整个主干 CI；或者在 2 步就能答完的简单查询上也启动规划器和子 Agent，平白多花 5 倍时间和 Token。

## 2. 输入 → 处理 / 状态 → 输出

输入：`RunRequest` + 显式注入的模型与工具
处理：`src/agent_lab/adapters/deepagents.py` 在调用时延迟 `import deepagents`；未安装 `experimental` 扩展时直接抛出带安装提示的明确错误；安装后映射到同一 `RunResult`。
输出：与核心运行时结构一致的 `RunResult`，便于直接进同一套评测脚本横向对比。

预期可观察的关键步骤：

```text
plan → delegate → synthesize
```

## 3. 代码入口与动手运行

相关源码与测试文件：

- [`src/agent_lab/adapters/deepagents.py`](../../src/agent_lab/adapters/deepagents.py)
- [`docs/adrs/0006-provider-strategy.md`](../../docs/adrs/0006-provider-strategy.md)

运行命令：

```bash
uv run pytest tests/unit/test_domain.py
# 如需安装并体验 Deep Agents 扩展：
# uv sync --extra experimental
```

**预期现象**：默认离线环境下不依赖 `deepagents` 即可通过全部测试；安装 `experimental` 扩展后才启用该适配器。

## 4. 主动制造失败与检查点

不要只跑正常路径，重点核对以下失败场景：

- `dependency-drift`
- `context-bloat`
- `needless-delegation`

确定性校验断言：

- `optional-dependency`
- `same-domain-outcome`

关联评测集：`frontier-deepagents-candidate`

## 5. 工程代价与取舍

Deep Agents 适合多步骤、需要拆解子任务和落盘中间产物的复杂长任务，但在短平快查询上会显著增加调用次数、延迟和调试难度。

[返回全部实验目录](../README.md)
