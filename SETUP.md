# 环境安装、依赖版本与可选扩展

## 1. 默认离线环境（无需 API Key）

支持 Python `3.11–3.13` 和 [uv](https://docs.astral.sh/uv/)。仓库通过 `.python-version` 默认使用 Python `3.12`（如需切换 `3.11` 或 `3.13`，加 `--python 3.13` 即可）。

```bash
git clone https://github.com/estelledc/langchain-langgraph-langsmith-tutorial.git
cd langchain-langgraph-langsmith-tutorial
uv sync --frozen
uv run agent-lab run --goal "LangSmith 的评测闭环是什么？"
uv run agent-lab eval --suite fast
```

默认路径不读取 `.env`，不发网络请求，也不上传任何 Trace。如果本地缓存已就绪，可直接加 `--offline` 离线运行。

## 2. 运行全部本地校验

```bash
uv run agent-lab verify
```

这条命令会按顺序执行：
1. `ruff format --check` 与 `ruff check`（代码格式与静态检查）
2. `mypy src/agent_lab`（严格类型检查）
3. `pytest --cov=agent_lab --cov-fail-under=85`（单元测试、集成测试与全包分支覆盖率）
4. `scripts/check_docs.py`（检查 `curriculum/labs.yaml` 与 15 篇实验文档同步、源码/测试引用存在性及 Markdown 相对链接）
5. `git diff --check`（检查空白字符与冲突标记）
6. `agent-lab eval --suite fast`（18 次离线评测断言）

## 3. 核心依赖与锁定基线

`pyproject.toml` 声明兼容区间，`uv.lock` 锁死测试通过的精确版本，保证任意机器执行 `uv sync --frozen` 装出一致环境：

| 组件 | `pyproject.toml` 声明范围 | 当前锁定版本（`uv.lock`） | 是否默认安装 |
|---|---|---|---|
| Python | `>=3.11,<3.14` | 3.12（CI 覆盖 3.11 / 3.13） | 是 |
| LangChain | `>=1.3,<2` | `1.3.14` | 是 |
| LangGraph | `>=1.2,<2` | `1.2.9` | 是 |
| LangSmith | `>=0.10,<1` | `0.10.10` | 作为传递依赖安装；云端上报默认关闭 |
| Pydantic | `>=2.13,<3` | `2.13.4` | 是 |
| `langchain-openai` | `>=1.4,<2` | `1.4.1` | 可选（`provider-openai`） |
| `langgraph-checkpoint-sqlite` | `>=3.1,<4` | `3.1.0` | 可选（`persistence`） |
| `deepagents` | `>=0.6,<1` | `0.6.12` | 可选（`experimental`） |
| `langgraph-cli[inmem]` | `>=0.4.31,<1` | `0.4.31` | 可选（`server`） |

按需安装可选扩展：

```bash
uv sync --extra provider-openai  # OpenAI 兼容模型接口（src/agent_lab/adapters/models.py）
uv sync --extra eval-cloud       # LangSmith 云端追踪与评测
uv sync --extra persistence      # SQLite checkpointer 持久化
uv sync --extra experimental     # Deep Agents 可选适配器（src/agent_lab/adapters/deepagents.py）
uv sync --extra server           # 本地 LangGraph Server CLI
uv sync --all-extras             # 安装全部可选扩展
```

未安装对应扩展时，调用可选适配器会延迟 `import` 并直接抛出带安装命令提示的 `RuntimeError`，不会影响主干离线运行。

### 升级依赖的标准步骤

1. 在独立分支修改 `pyproject.toml` 或运行 `uv lock --upgrade-package <package>`。
2. 在支持的 Python 版本（`3.11` / `3.12` / `3.13`）上执行 `uv sync --frozen` 确认干净环境可解析安装。
3. 运行 `uv run agent-lab verify` 确认全部单测、类型检查、文档校验和 18 次离线评测通过。
4. 若涉及真实模型或外部服务，单独做 live 实测并记录通过率、`UNKNOWN` 比例与报错率，同步更新上表。

## 4. 接入真实模型（Live Provider）

复制 `.env.example` 为 `.env`，填入你有权使用的 API 凭证（`.env` 已在 `.gitignore` 中，切勿提交）。所有模型实例都通过依赖注入传入运行时（例如 `LangChainResearchRuntime(model=..., search=...)`），核心包不隐式读取全局环境变量。

跑真实模型实验时，建议同步记录：模型名与温度、Prompt/数据集/评测器版本、多次运行的通过率 / `UNKNOWN` 率 / `ERROR` 率，以及接口错误、Token 与耗时。单次冒烟测试只能证明“接口连通了一次”，不能证明稳定可用。

## 5. 本地启动 LangGraph Server

根目录的 `langgraph.json` 已注册 `trusted_research` 图（入口为 `src/agent_lab/deployment.py:graph`）。安装 `server` 扩展后可在本地拉起调试服务：

```bash
uv sync --extra server
uv run langgraph dev --no-browser
```

本地 `inmem` 调试服务重启即丢状态且不含鉴权；生产部署必须额外配置外部数据库、认证授权与任务队列。
