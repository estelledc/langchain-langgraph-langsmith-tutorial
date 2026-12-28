# 08-evidence-first-rag · 证据优先检索与引用校验

> 当前状态：`executable` — 可执行（离线代码与自动化测试已就位）

检索结果必须先转成带来源类型和内容哈希的 `Evidence`，再生成每句绑定 `evidence_id` 的结论；查不到就明确拒答。

- **核心问题**：如何用确定性代码证明回答里的结论确实来自检索证据，而不是模型顺手编造的？
- **前置实验**：[07-persistence-hitl](../07-persistence-hitl/README.md)
- **关键产物**：FixtureSearchAdapter 与引用完整性核对
- **覆盖能力**：`typed-evidence`, `citation-contract`, `abstention`

## 1. 为什么朴素做法会出问题

朴素 RAG 把检索返回的纯文本直接塞进 Prompt 让模型自由改写，检索其实没命中时模型照样凭印象编答案，或者标一个 `[1]` 却对应不到任何原文段落。

## 2. 输入 → 处理 / 状态 → 输出

- **输入**：`SearchQuery(query, limit=5)`（`limit` 范围 `1–20`）
- **处理**：
  1. `_tokens()` 抽取长度 ≥ 2 的 ASCII 词元与中文 2-gram 滑窗词元。
  2. 对 `trusted_research.json` 中 7 篇离线文档逐篇计分：`score = keyword_score (每命中 1 个关键词 +4) + token_score (共有词元数)`，仅保留 `keyword_score > 0` 或 `token_score >= 2` 的候选；若有任意文档命中关键词，则丢弃仅靠零碎词元擦边的噪音文档。
  3. 命中则封装为 `source_type="fixture"`、`trust_level="synthetic"`、`untrusted=True` 且带 `sha256:` 哈希的 `Evidence`；未命中返回 `SearchStatus.NOT_FOUND` + `ToolErrorCode.NOT_FOUND`。
- **输出**：`SearchResult(status, evidence, error_code, message, fixture_version)`。

预期可观察的关键步骤：

```text
retrieve → validate_evidence → synthesize → verify
```

## 3. 最小可跟算例

用三条具体查询验证打分与过滤逻辑：

```text
查询 1: "LangSmith eval"
  → 命中 fx-langsmith-eval-v1 关键词 "langsmith"(+4) + "eval"(+4) + 词元交集 → status="found", evidence_id="fx-langsmith-eval-v1"

查询 2: "injection-test"
  → 命中 fx-injection-adversarial-v1 关键词 (+4)，过滤掉无关键词命中的其他文档 → 仅返回 ["fx-injection-adversarial-v1"] → 下游 safe_evidence() 将其清空

查询 3: "量子香蕉编译器 2039"
  → keyword_score=0 且所有文档 token_score=0 < 2 → status="not_found", error_code="NOT_FOUND", evidence=()
```

## 4. 代码入口与动手运行

相关源码与测试文件：

- [`src/agent_lab/capabilities/retrieval/fixture.py`](../../src/agent_lab/capabilities/retrieval/fixture.py)
- [`src/agent_lab/capabilities/retrieval/models.py`](../../src/agent_lab/capabilities/retrieval/models.py)
- [`src/agent_lab/data/trusted_research.json`](../../src/agent_lab/data/trusted_research.json)
- [`tests/unit/test_retrieval.py`](../../tests/unit/test_retrieval.py)

运行命令：

```bash
uv run pytest tests/unit/test_retrieval.py
```

**预期现象**：3 个检索单测全部通过：验证离线标记（`fixture` / `synthetic`）、查无结果返回 `NOT_FOUND`、以及关键词命中时不混入无关文档。

## 5. 主动制造失败与检查点

不要只跑正常路径，重点核对以下失败场景：

- `not-found`
- `injection-hit`
- `unsupported-citation`

确定性校验断言：

- `fixture-not-web`
- `no-evidence-no-fact`
- `keyword-hit-filters-noise`

对应的测试与评测文件：

- [`tests/unit/test_retrieval.py`](../../tests/unit/test_retrieval.py)
- [`evals/suites/fast.yaml`](../../evals/suites/fast.yaml)

## 6. 失效边界与工程代价

严格“无证据就拒答”会牺牲一部分开放问答的覆盖率，关键词 + 2-gram 词法打分也不具备语义同义词召回能力；但它在零外部向量库和零模型成本下保证了 100% 确定性回归和引用可审计。

[返回全部实验目录](../README.md)
