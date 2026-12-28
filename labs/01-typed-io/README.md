# 01-typed-io · 强类型输入输出与状态不变量

> 当前状态：`executable` — 可执行（已完成离线实现与自动化测试）

用 Pydantic 不可变模型定义 RunRequest、Budget、Evidence 和 RunResult，在代码层直接拦截非法状态。

- **核心问题**：哪些业务不变量应该在构造对象时直接报错，而不是指望模型或调用方自觉遵守？
- **前置实验**：[00-no-agent-baseline](../00-no-agent-baseline/README.md)
- **关键产物**：领域数据结构（FrozenModel + RunResult 校验器）
- **覆盖能力**：`typed-request`, `typed-outcome`, `evidence-hash`

## 1. 为什么朴素做法会出问题

用裸 `dict` 或纯字符串在模块间传数据，容易出现“状态写了 `completed` 却没答案”“引用了根本不存在的来源编号”“拼错字段名被静默忽略”等线上隐蔽 Bug。

## 2. 输入 → 处理 / 状态 → 输出

输入：原始字典或参数 → 构造 `RunRequest` / `Evidence.from_content()` / `Citation` / `RunResult`
处理：`FrozenModel`（`extra="forbid", frozen=True`）禁止多余字段与运行期篡改；`Evidence.from_content()` 自动计算规范化 UTF-8 的 SHA-256 哈希；`RunResult.validate_result_contract()` 强制检查 `completed` 非空答案、证据 ID 唯一、引用 ID 全部存在。
输出：通过校验的不可变领域对象，或立刻抛出 `pydantic.ValidationError`。

预期可观察的关键步骤：

```text
validate
```

## 3. 代码入口与动手运行

相关源码与测试文件：

- [`src/agent_lab/domain/models.py`](../../src/agent_lab/domain/models.py)
- [`tests/unit/test_domain.py`](../../tests/unit/test_domain.py)

运行命令：

```bash
uv run pytest tests/unit/test_domain.py
```

**预期现象**：所有非法构造（空答案的 `completed`、重复 `evidence_id`、悬空引用、多余未知字段）都会在单测中被 `ValidationError` 拦截。

## 4. 主动制造失败与检查点

不要只跑正常路径，重点核对以下失败场景：

- `missing-answer`
- `missing-evidence-id`
- `duplicate-evidence-id`

确定性校验断言：

- `invalid-contract-fails`
- `completed-requires-answer`

关联评测集：`trusted-research-fast-v1`

## 5. 工程代价与取舍

强类型建模前期会多写一些数据结构代码，变更字段时需要同步更新测试；换来的是运行时错误大幅前移，并且所有运行时共用同一份评测输入输出。

[返回全部实验目录](../README.md)
