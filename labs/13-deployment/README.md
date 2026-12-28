# 13-deployment · LangGraph Server 配置与 CI 验证流水线

> 当前状态：`configured` — 已配置（本地服务与 CI 配置已就位，线上部署需额外配置鉴权与持久化）

通过 `langgraph.json` 导出编译好的状态图，并把本地/CI 校验与真正的线上部署状态清楚分开。

- **核心问题**：本地构建通过、CI 全绿和线上服务真正可用，这三件事之间还差什么？
- **前置实验**：[12-regression-engineering](../12-regression-engineering/README.md)
- **关键产物**：langgraph.json、deployment.py 与 GitHub Actions 工作流
- **覆盖能力**：`agent-server-blueprint`, `ci-verification`

## 1. 为什么朴素做法会出问题

把“本地能跑通”或者“CI 单元测试绿了”直接等同于“生产服务已就绪”，结果上线后才发现缺少鉴权、数据库持久化没配，或者环境变量漏了。

## 2. 输入 → 处理 / 状态 → 输出

输入：`langgraph.json` 指向 `src/agent_lab/deployment.py:graph`
处理：导出已编译的 `LangGraphResearchRuntime.graph` 供 `langgraph dev` 加载；GitHub Actions 在 Python 3.11 / 3.13 矩阵上执行 `uv sync --frozen`、`agent-lab verify` 并上传 `verification-passport.json`。
输出：本地可调试的 Graph 服务入口，以及 CI 产出的可追溯校验产物。

预期可观察的关键步骤：

```text
build → test → deploy → verify
```

## 3. 代码入口与动手运行

相关源码与测试文件：

- [`langgraph.json`](../../langgraph.json)
- [`src/agent_lab/deployment.py`](../../src/agent_lab/deployment.py)
- [`.github/workflows/pages.yml`](../../.github/workflows/pages.yml)

运行命令：

```bash
uv run agent-lab verify
# 如需本地拉起 LangGraph 调试服务（需先安装可选依赖）：
# uv sync --extra server && uv run langgraph dev --no-browser
```

**预期现象**：`agent-lab verify` 依次通过格式、Lint、类型检查、Pytest 覆盖率、课程与文档链接检查和 18 次离线评测；安装 `server` 扩展后可在本地启动调试端口。

## 4. 主动制造失败与检查点

不要只跑正常路径，重点核对以下失败场景：

- `build-only-claimed-live`
- `missing-persistence`
- `unverified-url`

确定性校验断言：

- `compiled-graph-exported`
- `deployment-receipt-required`

关联评测集：`trusted-research-fast-v1`

## 5. 工程代价与取舍

本地 `inmem` 调试服务启动快、零外部依赖，但进程重启就会丢状态且无鉴权；生产部署必须额外引入外部数据库、队列、限流和线上健康检查。

[返回全部实验目录](../README.md)
