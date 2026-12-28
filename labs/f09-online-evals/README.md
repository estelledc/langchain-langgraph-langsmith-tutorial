# f09-online-evals · 线上抽样评测与告警

> 当前状态：`scaffold` — 设计草案（提供问题拆解、数据流与取舍说明，尚未接入默认代码实现）

对真实线上流量配置抽样率、预算上限和隐私脱敏规则，把评测器异常与业务失败分开告警。

- **核心问题**：线上哪些指标掉下来应该立刻报警，哪些只需要抽样进人工复核队列？
- **前置实验**：[14-production-loop](../14-production-loop/README.md)
- **关键产物**：线上评测策略设计（当前为设计草案）
- **覆盖能力**：`online-eval`, `sampling`, `alerting`

## 1. 为什么朴素做法会出问题

对 100% 线上请求同步跑昂贵的 LLM Judge，把接口延迟和账单直接翻倍；更糟的是 Judge 接口限流报错时直接触发“业务质量暴跌”误报，把值班同学半夜吵醒。

## 2. 输入 → 处理 / 状态 → 输出

输入：异步旁路采集的脱敏线上 Trace
处理：按流量分层抽样 → 先跑零成本确定性规则（引用完整、无越权、无超时），再对抽样样本跑语义评测 → 分别监控业务 `FAIL` 率与评测器 `ERROR` 率。
输出：趋势看板、分级告警以及待人工复核的异常样本池。

预期可观察的关键步骤：

```text
sample → evaluate → alert → promote
```

## 3. 代码入口与动手运行

相关源码与测试文件：

- [`docs/adrs/0003-evaluation-semantics.md`](../../docs/adrs/0003-evaluation-semantics.md)

运行命令：

```bash
uv run pytest tests/integration/test_evaluation.py
```

**预期现象**：当前为前沿设计实验；运行离线评测单测可验证“评测器异常归入 `ERROR`、不污染业务通过率”的核心逻辑。

## 4. 主动制造失败与检查点

不要只跑正常路径，重点核对以下失败场景：

- `biased-sample`
- `privacy-leak`
- `judge-outage`

确定性校验断言：

- `sampling-explicit`
- `errors-separated`

关联评测集：`frontier-online-eval-candidate`

## 5. 工程代价与取舍

线上抽样评测能尽早发现离线测试覆盖不到的分布偏移，但需要持续投入抽样成本、脱敏合规和误报治理。

[返回全部实验目录](../README.md)
