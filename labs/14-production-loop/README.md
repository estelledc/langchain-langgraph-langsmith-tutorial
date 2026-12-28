# 14-production-loop · 线上 Trace 回流到离线回归集

> 当前状态：`scaffold` — 设计草案（提供问题拆解、数据流与取舍说明，尚未接入默认代码实现）

设计一套安全的回流流程：把线上真实失败经过筛选、脱敏和人工复核后，沉淀为离线回归用例。

- **核心问题**：真实线上流量里的报错 Trace，怎么安全、可追溯地变成下一版代码的回归测试？
- **前置实验**：[13-deployment](../13-deployment/README.md)
- **关键产物**：线上回流流程设计（当前为设计草案）
- **覆盖能力**：`trace-backtest`, `promotion-review`, `privacy-filter`

## 1. 为什么朴素做法会出问题

直接把生产日志里的原始用户输入和上下文复制到 Git 仓库当测试用例，导致用户隐私、API Token 或客户机密泄露进代码库；或者把合成数据混进生产数据集导致指标失真。

## 2. 输入 → 处理 / 状态 → 输出

输入：线上报警或抽检发现的失败 Trace
处理：归类根因（工具 / 路由 / 证据 / 模型）→ 剥离 PII 与凭证（脱敏）→ 抽取最小复现输入与预期状态 → 经负责人复核后写入 `datasets/regression/` → 下次 CI 自动回归。
输出：可离线复现、不含敏感信息的新增回归用例。

预期可观察的关键步骤：

```text
observe → triage → redact → review → promote → regress
```

## 3. 代码入口与动手运行

相关源码与测试文件：

- [`docs/verification.md`](../../docs/verification.md)
- [`docs/adrs/0003-evaluation-semantics.md`](../../docs/adrs/0003-evaluation-semantics.md)

运行命令：

```bash
uv run agent-lab passport --suite fast --output verification-passport.json
```

**预期现象**：当前仓库为离线实验环境，不含真实生产流量；运行 `passport` 可查看报告中如何显式标注 `unknowns`（未执行的线上验证项），避免把离线结果冒充线上结果。

## 4. 主动制造失败与检查点

不要只跑正常路径，重点核对以下失败场景：

- `raw-trace-committed`
- `fixture-promoted-as-production`
- `missing-owner-review`

确定性校验断言：

- `promotion-is-reviewed`
- `source-tier-preserved`

关联评测集：`production-candidate`

## 5. 工程代价与取舍

强制脱敏和人工复核会放慢用例入库速度，但这是把真实故障转化为长期资产、同时不触发数据合规事故的必要代价。

[返回全部实验目录](../README.md)
