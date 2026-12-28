# 13-deployment · LangGraph Server 蓝图与 CI 验证流水线

> 当前状态：`configured` — 已配置（本地图导出与 CI 校验已就位，线上部署需额外配置鉴权与持久化）

通过 `langgraph.json` 导出编译好的状态图，并用统一 CI 流水线区分“本地校验通过”与“生产服务就绪”。

- **核心问题**：本地单测绿了、CI 全绿了、线上服务真能扛流量，这三件事之间到底差什么？
- **前置实验**：[12-regression-engineering](../12-regression-engineering/README.md)
- **关键产物**：langgraph.json、deployment.py 与 .github/workflows/ci.yml
- **覆盖能力**：`agent-server-blueprint`, `ci-verification`

## 1. 为什么朴素做法会出问题

把“本地 `langgraph dev` 起来了”或者“GitHub Actions 全绿”直接等同于“生产已部署可用”，结果上线后才发现内存 Checkpointer 重启丢数据、接口没有鉴权、环境变量漏配。

## 2. 输入 → 处理 / 状态 → 输出

- **输入**：`langgraph.json` 声明 `"trusted_research": "./src/agent_lab/deployment.py:graph"`
- **处理**：`deployment.py` 导出 `checkpointer=None` 的已编译图（由 Agent Server 在运行时注入持久化后端）；`.github/workflows/ci.yml` 在 Python `3.11` / `3.13` 矩阵上依次跑 `uv sync --frozen`、`uv run agent-lab verify` 与 `agent-lab passport` 产物上传。
- **输出**：本地可启动的调试图入口 + CI 产出的可追溯验证证据包。

预期可观察的关键步骤：

```text
lint → typecheck → test → docs-check → eval
```

## 3. 最小可跟算例

`uv run agent-lab verify` 串联 6 道离线门禁的实测顺序：

```text
1. ruff format --check & ruff check  → 代码格式与静态规则 0 告警
2. mypy src/agent_lab                → strict 模式全包 0 类型错误
3. pytest --cov=agent_lab            → 全包分支覆盖率 ≥ 85%（含 adapters、deployment 与 langchain_agent）
4. python scripts/check_docs.py      → 15 篇实验同步 + 源码/测试路径存在 + 0 断链
5. git diff --check                  → 无冲突标记与行尾空白错误
6. agent-lab eval --suite fast       → 18 次离线评测 100% PASS
```

## 4. 代码入口与动手运行

相关源码与测试文件：

- [`langgraph.json`](../../langgraph.json)
- [`src/agent_lab/deployment.py`](../../src/agent_lab/deployment.py)
- [`.github/workflows/ci.yml`](../../.github/workflows/ci.yml)
- [`scripts/check_docs.py`](../../scripts/check_docs.py)

运行命令：

```bash
uv run agent-lab verify
# 如需本地启动 LangGraph 调试服务（需按需安装 server 扩展）：
# uv sync --extra server && uv run langgraph dev --no-browser
```

**预期现象**：`agent-lab verify` 6 道检查全绿；单元测试同时验证 `deployment.py:graph` 可直接调用并产出带引用结论。

## 5. 主动制造失败与检查点

不要只跑正常路径，重点核对以下失败场景：

- `build-only-claimed-live`
- `missing-persistence`
- `unverified-endpoint`

确定性校验断言：

- `compiled-graph-exported`
- `offline-verify-green`

对应的测试与评测文件：

- [`evals/suites/fast.yaml`](../../evals/suites/fast.yaml)
- [`tests/security/test_security_boundaries.py`](../../tests/security/test_security_boundaries.py)

## 6. 失效边界与工程代价

本地 `inmem` 调试服务启动快、零外部依赖，但不含鉴权且进程退出即丢状态；生产部署必须补齐外部持久化数据库、认证鉴权、限流熔断与线上健康检查。

[返回全部实验目录](../README.md)
