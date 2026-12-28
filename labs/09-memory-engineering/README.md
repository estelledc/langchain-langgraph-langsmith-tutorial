# 09-memory-engineering · 长期记忆分层与审批写入

> 当前状态：`executable` — 可执行（已完成离线实现与自动化测试）

把单次会话状态与跨会话的语义、情景、程序性记忆分开，并为长期记忆写入加上命名空间隔离、版本号和审批校验。

- **核心问题**：哪些对话内容有资格沉淀成长期记忆，怎么防止一次错误对话永久污染后续会话？
- **前置实验**：[08-evidence-first-rag](../08-evidence-first-rag/README.md)
- **关键产物**：InMemoryStore（带审批与版本控制的记忆存储）
- **覆盖能力**：`semantic-memory`, `episodic-memory`, `procedural-memory`, `versioned-write`

## 1. 为什么朴素做法会出问题

把每一轮聊天总结无条件写进全局向量库，结果用户随口开的玩笑、一次工具报错甚至外部网页里的提示注入都被当成“永久事实”，跨用户串味且无法回滚。

## 2. 输入 → 处理 / 状态 → 输出

输入：`MemoryWrite(namespace, key, kind, value, evidence_ids, approved_by)`
处理：`InMemoryStore.put()` 在开启审批时检查 `approved_by` 是否为空 → 为空返回 `APPROVAL_REQUIRED`；通过则按 `(namespace, key)` 写入并自动递增 `version`；`search()` 严格限制在指定 `namespace` 内检索。
输出：`MemoryWriteResult(status, message, record)`（含自增版本号与来源证据 ID）。

预期可观察的关键步骤：

```text
approval → memory-write
```

## 3. 代码入口与动手运行

相关源码与测试文件：

- [`src/agent_lab/capabilities/memory/store.py`](../../src/agent_lab/capabilities/memory/store.py)
- [`tests/unit/test_memory.py`](../../tests/unit/test_memory.py)

运行命令：

```bash
uv run pytest tests/unit/test_memory.py
```

**预期现象**：缺少 `approved_by` 的写入会被拒绝；同一 `(namespace, key)` 再次更新时版本号从 1 升到 2；不同 `namespace` 之间搜索完全隔离。

## 4. 主动制造失败与检查点

不要只跑正常路径，重点核对以下失败场景：

- `unapproved-write`
- `namespace-leak`
- `stale-version`

确定性校验断言：

- `approval-required`
- `namespace-isolated`
- `updates-versioned`

关联评测集：`memory-contract-tests`

## 5. 工程代价与取舍

引入审批和命名空间隔离会让写入流程变重，但能避免“脏记忆滚雪球”——记住错误事实比忘记事实的修复成本高得多。

[返回全部实验目录](../README.md)
