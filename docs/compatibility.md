# 依赖版本与兼容性

`pyproject.toml` 声明兼容的版本范围，`uv.lock` 锁死当前测试通过的精确版本，确保任何机器上执行 `uv sync --frozen` 装出来的环境完全一致。

| 组件 | `pyproject.toml` 声明范围 | 当前锁定基线 | 是否默认安装 |
|---|---|---|---|
| Python | `>=3.11,<3.14` | 3.13（兼容 3.11 / 3.12） | 是 |
| LangChain | `>=1.3,<2` | 1.3.14 | 是 |
| LangGraph | `>=1.2,<2` | 1.2.9 | 是 |
| LangSmith | `>=0.10,<1` | 0.10.10 | 作为传递依赖安装；云端上报默认关闭 |
| Pydantic | `>=2.13,<3` | 2.13.4 | 是 |
| `langchain-openai` | `>=1.4,<2` | 由 `uv.lock` 固定 | 可选（`provider-openai`） |
| `langgraph-checkpoint-sqlite` | `>=3.1,<4` | 由 `uv.lock` 固定 | 可选（`persistence`） |
| `deepagents` | `>=0.6,<1` | 由 `uv.lock` 固定 | 可选（`experimental`） |
| `langgraph-cli[inmem]` | `>=0.4.31,<1` | 由 `uv.lock` 固定 | 可选（`server`） |

## 升级依赖的标准步骤

1. 在独立分支修改 `pyproject.toml` 或运行 `uv lock --upgrade-package <package>`。
2. 运行 `uv sync --frozen` 确认干净环境可完整解析安装。
3. 运行 `uv run agent-lab verify` 确认全部单测、类型检查、文档校验和 18 次离线评测通过。
4. 如果改动涉及外部模型或云端服务，单独跑一次 live 测试并记录通过率、`UNKNOWN` 比例与报错率。
5. 同步更新本页表格中的锁定版本说明。

> 注：早期 V1 教程中的 `langchain-community==1.0.4` 在 PyPI 上已无法正常解析，现已随 V1 归档至 `v1-legacy` 标签，不再作为当前仓库的依赖。
