# ADR 0006：模型提供商与可选依赖策略

状态：已采纳

## 决策

默认安装和 CI 校验完全离线，不依赖任何付费模型 API。真实大模型、云端追踪和实验性框架全部通过可选依赖（extras）和显式依赖注入（传入 `BaseChatModel` 实例）接入。

## 依赖分组

- **核心依赖（默认安装）**：Pydantic、PyYAML、LangChain、LangGraph 与本地领域代码。
- **`provider-openai`**：OpenAI 兼容模型适配器。
- **`eval-cloud`**：LangSmith 云端追踪与评测客户端。
- **`persistence`**：SQLite Checkpointer 持久化后端。
- **`experimental`**：Deep Agents 可选适配器。
- **`server`**：本地 `langgraph dev` 调试服务 CLI。
- **`dev`（默认开发组）**：`pytest`、`pytest-cov`、`mypy`、`ruff`、`jsonschema`。

## 版本锁与隔离原则

- `pyproject.toml` 声明兼容版本区间，`uv.lock` 锁死可复现环境。
- CI 和本地安装统一使用 `uv sync --frozen`，避免不同时间安装拉到不兼容的新小版本。
- 离线单测和回归评测严禁读取 `.env` 或发起外部网络请求；真实模型测试只在明确配置凭证和预算后手动触发。
