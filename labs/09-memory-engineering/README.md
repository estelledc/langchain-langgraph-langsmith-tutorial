# 09-memory-engineering · 长期记忆分层与审批写入

> 当前状态：`executable` — 可执行（离线代码与自动化测试已就位）

把跨会话长期记忆拆成语义、情景、程序性三类，并为写入加上命名空间隔离、版本号自增和审批人校验。

- **核心问题**：哪些对话内容有资格沉淀成长期记忆，怎么防止一次错误对话永久污染后续所有会话？
- **前置实验**：[08-evidence-first-rag](../08-evidence-first-rag/README.md)
- **关键产物**：InMemoryStore（带审批与版本控制的记忆存储）
- **覆盖能力**：`semantic-memory`, `episodic-memory`, `procedural-memory`, `versioned-write`

## 1. 为什么朴素做法会出问题

把每一轮聊天总结无条件写进全局向量库，结果用户随口一句玩笑、一次工具报错甚至网页里的提示注入都被永久记住，还会跨用户/跨租户串味且无法回滚。

## 2. 输入 → 处理 / 状态 → 输出

- **输入**：`MemoryWrite(namespace=("users", "u-1"), key="explanation-style", kind=MemoryKind.SEMANTIC, value=..., evidence_ids=..., approved_by=...)`
- **处理**：`InMemoryStore(require_approval=True).put()` 先检查 `approved_by` 是否为空 → 为空直接返回 `MemoryWriteStatus.APPROVAL_REQUIRED` 且不落库；有审批人则按 `(namespace, key)` 查找旧记录，写入 `version = previous.version + 1`（首次为 `1`）的新 `MemoryRecord`；`search(namespace, query)` 严格只扫描匹配 `namespace` 的键。
- **输出**：`MemoryWriteResult(status="stored"|"approval_required", message, record)`。

预期可观察的关键步骤：

```text
approval → memory-write
```

## 3. 最小可跟算例

跟踪 `test_memory_write_requires_approval_and_versions_updates` 的 4 次调用：

```text
1. put(namespace=("users","u-1"), key="explanation-style", value="先讲直觉，再讲定义", approved_by=None)
   → status="approval_required", store.get(...) is None（未落库）
2. put(..., value="先讲直觉，再讲定义", approved_by="u-1")
   → status="stored", record.version == 1
3. put(..., value="先讲例子，再讲定义", approved_by="u-1")
   → status="stored", record.version == 2
4. search(("users","u-1"), "例子") → 返回 version=2 记录；search(("users","u-2"), "例子") → ()（跨用户完全隔离）
```

## 4. 代码入口与动手运行

相关源码与测试文件：

- [`src/agent_lab/capabilities/memory/store.py`](../../src/agent_lab/capabilities/memory/store.py)
- [`tests/unit/test_memory.py`](../../tests/unit/test_memory.py)
- [`docs/architecture.md`](../../docs/architecture.md)

运行命令：

```bash
uv run pytest tests/unit/test_memory.py
```

**预期现象**：长期记忆单元测试通过，验证缺审批拒绝写入、同键更新版本号 `1 → 2` 递增以及不同命名空间完全隔离。

## 5. 主动制造失败与检查点

不要只跑正常路径，重点核对以下失败场景：

- `unapproved-write`
- `namespace-leak`
- `stale-version`

确定性校验断言：

- `approval-required`
- `namespace-isolated`
- `updates-versioned`

对应的测试与评测文件：

- [`tests/unit/test_memory.py`](../../tests/unit/test_memory.py)

## 6. 失效边界与工程代价

审批门禁与命名空间会让写入流程变重，且 `InMemoryStore` 仅存活于单进程内存（上线需替换为持久化数据库 Store）；但它守住了“不把未核实的外部文本和脏对话写进长期记忆”的底线。

[返回全部实验目录](../README.md)
