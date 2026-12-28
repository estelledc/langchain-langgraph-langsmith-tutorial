# 贡献指南

相比多写一个框架 Demo，最有价值的贡献是把一个真实的失败场景变成可复现的测试用例或回归数据。

## 欢迎提交的改动

- **新增能力用例（capability case）**：定义系统应该具备、但目前还做不到的行为。
- **新增回归用例（regression case）**：把已经复现并修好的 Bug 固定到数据集里，防止以后再犯。
- **工具定义与安全修复**：补齐输入输出类型、错误码、权限校验、副作用标记或幂等键。
- **评测器（Grader）改进**：减少误判、漏判，或者修复会导致 `UNKNOWN` / `ERROR` 的逻辑问题。
- **实验文档优化**：让读者能更直观地看懂输入输出、复现故障并理解工程取舍。
- **兼容性更新**：升级依赖时附带干净环境安装和受影响运行时的验证结果。

## 不建议提交的改动

- 只加一个模型厂商的调用示例，没有独立任务和确定性验收条件。
- 把离线 fixture 结果、单次冒烟测试或 CI 通过说成“已验证线上效果”。
- 用 LLM 当裁判去检查本来就能用代码 100% 判定的规则（如 Schema、权限、预算、调用次数、引用是否存在）。
- 提交真实 API Key、未脱敏的 Trace、个人数据或内网地址。
- 让 `src/agent_lab/domain/` 反向依赖 MCP、Deep Agents 或具体模型 SDK。

## 本地验证流程

```bash
uv sync --frozen
uv run agent-lab verify
```

如果修改了 `curriculum/labs.yaml` 或 `scripts/generate_curriculum.py`，需要重新生成实验页面并核对：

```bash
uv run python scripts/generate_curriculum.py
uv run python scripts/check_curriculum.py
```

## 提交 PR 时请说明

1. 哪项可观察行为发生了变化？
2. 问题根因在哪一层（输入输出结构、工具、上下文、状态、运行时、模型提供商，还是评测器）？
3. 哪个单元测试或数据集用例在修复前会失败？
4. 还有哪些外部依赖或线上行为目前处于未验证（`UNKNOWN`）状态？
5. 这次改动是否增加了延迟、成本、权限范围或维护复杂度？
