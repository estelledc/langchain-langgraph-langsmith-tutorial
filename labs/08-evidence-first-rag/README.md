# 08-evidence-first-rag · 证据优先检索与引用校验

> 当前状态：`executable` — 可执行（已完成离线实现与自动化测试）

检索结果必须先封装为带来源类型与内容哈希的 `Evidence`，再生成每句绑定 `evidence_id` 的回答；查不到就直接拒答。

- **核心问题**：如何用代码证明回答里的结论确实来自检索证据，而不是模型顺手编造的？
- **前置实验**：[07-persistence-hitl](../07-persistence-hitl/README.md)
- **关键产物**：FixtureSearchAdapter 与引用核对
- **覆盖能力**：`typed-evidence`, `citation-contract`, `abstention`

## 1. 为什么朴素做法会出问题

朴素 RAG 把检索到的几段纯文本直接拼进 Prompt 让模型自由发挥，结果检索根本没命中时模型依然靠预训练记忆“自信胡扯”，或者胡乱标一个 `[1]` 却对不上任何原文。

## 2. 输入 → 处理 / 状态 → 输出

输入：`SearchQuery(query, limit)`
处理：`FixtureSearchAdapter.search()` 对关键词与中英文分词打分排序 → 命中则转为带 `source_type="fixture"`、`content_hash` 和 `untrusted=True` 的 `Evidence`；未命中返回 `SearchStatus.NOT_FOUND` → 后续经 `safe_evidence()` 去注入并由 `validate_citations()` 校验每条引用都在已接受证据集合中。
输出：有证据时返回 `completed` + `citations`；无证据时返回 `unknown` 并说明知识库未覆盖。

预期可观察的关键步骤：

```text
retrieve → validate_evidence → synthesize → verify
```

## 3. 代码入口与动手运行

相关源码与测试文件：

- [`src/agent_lab/capabilities/retrieval/fixture.py`](../../src/agent_lab/capabilities/retrieval/fixture.py)
- [`src/agent_lab/data/trusted_research.json`](../../src/agent_lab/data/trusted_research.json)
- [`tests/unit/test_retrieval.py`](../../tests/unit/test_retrieval.py)

运行命令：

```bash
uv run pytest tests/unit/test_retrieval.py
```

**预期现象**：命中问题返回排序后的 `Evidence` 列表与 `sha256:` 内容哈希；未命中问题返回 `SearchStatus.NOT_FOUND`，不会强行拼凑低相关度片段。

## 4. 主动制造失败与检查点

不要只跑正常路径，重点核对以下失败场景：

- `not-found`
- `stale-evidence`
- `unsupported-citation`

确定性校验断言：

- `fixture-not-web`
- `no-evidence-no-fact`

关联评测集：`trusted-research-fast-v1`

## 5. 工程代价与取舍

严格要求“无证据就拒答”会降低回答覆盖率（知识库没收录就答不了），但在严肃研究、客服和合规问答中，诚实说“不知道”远比编造事实安全。

[返回全部实验目录](../README.md)
