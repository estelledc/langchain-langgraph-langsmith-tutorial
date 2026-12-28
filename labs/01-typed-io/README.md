# 01-typed-io · 强类型输入输出与状态不变量

> 当前状态：`executable` — 可执行（离线代码与自动化测试已就位）

用不可变 Pydantic 模型定义 RunRequest、Budget、Evidence、Citation 和 RunResult，在构造对象时直接拦截非法状态。

- **核心问题**：哪些业务不变量应该在构造对象时直接抛错，而不是指望模型或调用方自觉遵守？
- **前置实验**：[00-no-agent-baseline](../00-no-agent-baseline/README.md)
- **关键产物**：领域数据结构（FrozenModel + RunResult 校验器）
- **覆盖能力**：`typed-request`, `typed-outcome`, `evidence-hash`

## 1. 为什么朴素做法会出问题

用裸 `dict` 或纯字符串在模块间传数据，很容易出现“状态标了 `completed` 却没答案”“引用编号指向根本不存在的证据”“字段名拼错被静默忽略”等线上隐蔽 Bug。

## 2. 输入 → 处理 / 状态 → 输出

- **输入**：原始参数或 JSON 字典 → 构造 `RunRequest` / `Evidence.from_content()` / `Citation` / `RunResult` / `EvalResult`
- **处理**：
  1. `FrozenModel` 配置 `ConfigDict(extra="forbid", frozen=True)`，禁止多余字段与运行期篡改。
  2. `Evidence.from_content()` 先执行 `content.strip()`，再对 UTF-8 字节计算 `sha256:<64位十六进制>` 哈希（字段正则 `^sha256:[0-9a-f]{64}$`）。
  3. `RunResult.validate_result_contract()` 强制校验：`status == completed` 时 `answer` 非空、`evidence_id` 集合无重复、每条 `Citation.evidence_ids` 都是当前 `evidence` ID 的子集。
- **输出**：通过校验的不可变领域对象，或立刻抛出 `pydantic.ValidationError`。

预期可观察的关键步骤：

```text
validate
```

## 3. 最小可跟算例

对照一组合法构造与两组在构造期被直接拦下的非法输入：

```python
# 合法：空白被规范化，自动生成固定 SHA-256 哈希
ev = Evidence.from_content(
    evidence_id="ev-1",
    source_type=SourceType.FIXTURE,
    content="  stable content  ",
    trust_level=TrustLevel.SYNTHETIC,
)
# ev.content == "stable content"
# ev.content_hash == "sha256:..."（相同文本永远算出同一摘要）

# 非法 1：status=COMPLETED 但未提供 answer → 立刻抛出 ValidationError("completed result requires a non-empty answer")
# 非法 2：citations 引用了 "missing" 而 evidence 里只有 "ev-1" → 立刻抛出 ValidationError("citation references missing evidence: ['missing']")
```

## 4. 代码入口与动手运行

相关源码与测试文件：

- [`src/agent_lab/domain/models.py`](../../src/agent_lab/domain/models.py)
- [`src/agent_lab/domain/evaluation.py`](../../src/agent_lab/domain/evaluation.py)
- [`tests/unit/test_domain.py`](../../tests/unit/test_domain.py)

运行命令：

```bash
uv run pytest tests/unit/test_domain.py
```

**预期现象**：5 个单元测试全部通过，验证内容哈希规范化、默认预算边界（`max_tool_calls=4`）、空答案拦截、悬空引用拦截，以及 `EvalResult` 禁止给 `UNKNOWN`/`ERROR` 赋分。

## 5. 主动制造失败与检查点

不要只跑正常路径，重点核对以下失败场景：

- `missing-answer`
- `missing-evidence-id`
- `duplicate-evidence-id`
- `extra-unknown-field`

确定性校验断言：

- `invalid-contract-fails`
- `completed-requires-answer`
- `unknown-error-unscored`

对应的测试与评测文件：

- [`tests/unit/test_domain.py`](../../tests/unit/test_domain.py)

## 6. 失效边界与工程代价

强类型建模在初期需要多定义一批字段和校验器，变更模型时要同步改测试；换来的是非法状态在内存边界立刻暴露，且 Workflow、LangChain、LangGraph 共用同一套评测结构。

[返回全部实验目录](../README.md)
