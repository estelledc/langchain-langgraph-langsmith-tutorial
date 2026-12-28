# f10-adaptive-routing · 基于数据指标的模型与架构自适应路由

> 当前状态：`scaffold` — 设计草案（提供问题拆解、数据流与取舍说明，尚未接入默认代码实现）

用真实评测集上的准确率、延迟和成本数据来决定何时走轻模型/Workflow、何时升级重模型/复杂图，并设置回滚阈值。

- **核心问题**：路由策略在用户提问分布变化时会怎么失效，怎么防止成本悄悄失控？
- **前置实验**：[f09-online-evals](../f09-online-evals/README.md)
- **关键产物**：路由基准实验设计（当前为设计草案）
- **覆盖能力**：`adaptive-routing`, `cost-quality-tradeoff`

## 1. 为什么朴素做法会出问题

拍脑袋写个分类器把“看起来简单”的问题路由给小模型，上线后没有持续对照基线评测，结果复杂边缘问题被误判走弱分支，用户投诉激增却查不出原因。

## 2. 输入 → 处理 / 状态 → 输出

输入：`RunRequest` → 轻量特征分类器（或规则路由）
处理：根据任务复杂度路由到 `workflow` / 小模型 / 强模型，同时保留小比例对照流量跑固定基线，持续比较两者的通过率、P95 延迟和单次成本。
输出：带路由决策标签的 `RunResult` 与可触发自动回滚的质量/成本对比指标。

预期可观察的关键步骤：

```text
classify → route → run → compare
```

## 3. 代码入口与动手运行

相关源码与测试文件：

- [`docs/adrs/0003-evaluation-semantics.md`](../../docs/adrs/0003-evaluation-semantics.md)

运行命令：

```bash
uv run agent-lab eval --suite fast
```

**预期现象**：当前为前沿设计实验；可先用 `fast` 评测集对比 `workflow` 与 `langgraph` 在同一批用例上的表现，建立路由基线。

## 4. 主动制造失败与检查点

不要只跑正常路径，重点核对以下失败场景：

- `distribution-shift`
- `cost-spike`
- `silent-quality-drop`

确定性校验断言：

- `baseline-comparison`
- `rollback-threshold`

关联评测集：`frontier-routing-candidate`

## 5. 工程代价与取舍

自适应路由在流量大、任务难度分化明显时能大幅降本提速，但引入了分类器误判风险和额外维护成本；中小流量场景直接选一个稳妥基线往往更划算。

[返回全部实验目录](../README.md)
