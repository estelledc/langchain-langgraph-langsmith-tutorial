# 环境安装与运行说明

## 1. 默认离线环境（无需 API Key）

需要 Python 3.11–3.13 和 [uv](https://docs.astral.sh/uv/)。仓库通过 `.python-version` 默认指向 Python 3.13（本地如只有 3.11 或 3.12，可通过 `--python 3.12` 指定）。

```bash
git clone https://github.com/estelledc/langchain-langgraph-langsmith-tutorial.git
cd langchain-langgraph-langsmith-tutorial
uv sync --frozen
uv run agent-lab run --goal "LangSmith 的评测闭环是什么？"
uv run agent-lab eval --suite fast
```

默认路径不读取 `.env`，不发网络请求，也不上传任何 Trace。

## 2. 运行全部本地校验

```bash
uv run agent-lab verify
```

这条命令会按顺序执行：
1. `ruff format --check` 与 `ruff check`（代码格式与静态检查）
2. `mypy src/agent_lab`（严格类型检查）
3. `pytest --cov=agent_lab --cov-fail-under=85`（单元测试、集成测试与覆盖率）
4. `scripts/check_curriculum.py`（检查 `curriculum/labs.yaml` 与 25 篇实验文档同步）
5. `scripts/check_site.py`（检查 Markdown 文档结构与本地相对链接）
6. `git diff --check`（检查空白字符与冲突标记）
7. `agent-lab eval --suite fast`（18 次离线评测断言）

## 3. 按需安装可选扩展

基础环境只装离线核心依赖。要体验真实模型、SQLite 持久化或本地 LangGraph Server 时，再按需加 extra：

```bash
uv sync --extra provider-openai  # OpenAI 兼容模型接口
uv sync --extra eval-cloud       # LangSmith 云端追踪与评测
uv sync --extra persistence      # SQLite checkpointer 持久化
uv sync --extra experimental     # Deep Agents 实验适配器
uv sync --extra server           # 本地 LangGraph Server CLI
uv sync --all-extras             # 安装全部可选扩展
```

安装这些扩展不会影响离线校验，也不会在未经显式调用时发起外部请求。

## 4. 接入真实模型（Live Provider）

复制 `.env.example` 为 `.env`，填入你有权使用的 API 凭证（`.env` 已在 `.gitignore` 中，切勿提交）。

跑真实模型实验时，建议把以下信息一起记下来，方便后续复现和对比：
- 使用的模型提供商、模型名与温度等参数；
- Prompt、数据集和评测器版本；
- 多次运行的通过率、无法判断比例（`UNKNOWN`）和评测器报错率（`ERROR`）；
- 接口错误、Token 消耗与耗时。

单次冒烟测试只能说明“接口连通了一次”，不能说明模型在全量场景下稳定可用。

## 5. 本地启动 LangGraph Server

仓库根目录的 `langgraph.json` 已注册 `trusted_research` 图。安装 `server` 扩展后可在本地拉起调试服务：

```bash
uv sync --extra server
uv run langgraph dev --no-browser
```

如果要上生产环境，还需要额外配置鉴权、外部数据库和任务队列，不能直接把本地开发服务当作线上部署。
