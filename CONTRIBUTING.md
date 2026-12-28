# 贡献指南

最有价值的贡献不是再堆一个框架 Demo，而是把一个真实失败场景固化成可复现的单元测试或回归用例。

## 欢迎提交的改动

- **新增回归 / 对抗 / 能力用例**：分别写入 `datasets/{regression,adversarial,capability}/`，并保证 `case_id` 全局唯一。
- **工具契约与安全修复**：补齐输入输出类型、权限校验、副作用标记或错误码，并同步 `datasets/contracts/`。
- **评测器改进**：减少误判/漏判，保持 `PASS / FAIL / UNKNOWN / ERROR` 四态语义（不得把异常折算为 `0.5`）。
- **实验文档优化**：改进 `curriculum/labs.yaml` 的算例与说明，重新生成 `labs/`。

## 禁止提交的内容

- 让 `src/agent_lab/domain/` 反向依赖 LangChain、LangGraph、Deep Agents 或具体模型 SDK。
- 提交真实 API Key、本机绝对路径、未脱敏线上 Trace 或个人数据。
- 把离线 fixture 结果或单次冒烟测试表述为“线上生产已验证”。

## 本地交付前必跑

```bash
uv sync --frozen
uv run agent-lab verify
```

若修改了 `curriculum/labs.yaml` 或 `scripts/generate_curriculum.py`，先重新生成并核对同步：

```bash
uv run python scripts/generate_curriculum.py
uv run python scripts/check_docs.py
```

提 PR 时请写清：哪项可观察行为发生变化、根因在哪一层、修复前哪个测试/用例会失败，以及哪些外部项仍处于 `UNKNOWN`。
