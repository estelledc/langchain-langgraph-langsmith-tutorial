# 从 V1 到 V2 的变化说明

早期版本（V1）是一套 4 周 16 篇的 LangChain 入门教程，目前已经冻结在 Git 标签 [`v1-legacy`](https://github.com/estelledc/langchain-langgraph-langsmith-tutorial/tree/v1-legacy)，主分支现已完全切换为 V2（Agent Engineering Lab），不再在仓库目录中保留重复的 V1 副本或旧 Jekyll 站点外壳。

## 核心工程改造对照

| 维度 | V1（已归档至 `v1-legacy`） | V2（当前主分支） |
|---|---|---|
| 依赖管理 | `requirements.txt`（含无法解析的旧版本） | `pyproject.toml` + `uv.lock`（锁死可复现环境） |
| 仓库组织 | `tutorial/` 讲义 + `final/` 示例脚本 + Jekyll 站点壳 | `src/` 核心库 + `curriculum/` 元数据 + `labs/` 25 篇实验 + `tests/` + `datasets/` + `evals/` |
| 离线搜索 | 伪装成联网的 mock `web_search` | 明确标明 `source_type="fixture"` 的 `FixtureSearchAdapter` |
| 计算器工具 | 模型输出直接进 `eval()` | `SafeCalculator` 白名单 AST 解析 + 节点数/指数上限 |
| 状态表达 | 只靠对话 `messages` 列表传状态 | 强类型 `RunRequest`、`Evidence`、`Citation`、`Artifact` 与 `RunResult` |
| 评测方式 | 少量人工/模型对最终文本打分 | 状态、引用归因、执行轨迹、工具调用、策略合规五类确定性评测器 |
| 评测器报错处理 | 报错时折算成 `0.5` 分 | 明确返回 `ERROR` 且不带分数，单独统计报错率 |
| CI 校验 | 仅做语法检查 | 干净安装 + Ruff + Mypy + Pytest（覆盖率 ≥85%）+ 课程/链接检查 + 18 次离线评测 |
