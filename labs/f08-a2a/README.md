# f08-a2a · A2A 跨服务远程 Agent 协作

> 当前状态：`scaffold` — 设计草案（提供问题拆解、数据流与取舍说明，尚未接入默认代码实现）

只有在确实存在跨团队、跨服务和长生命周期异步任务边界时，才引入 Agent-to-Agent（A2A）远程协议。

- **核心问题**：眼前这个协作场景真的需要跨网络远程协议，还是其实就是一个进程内的普通函数调用？
- **前置实验**：[f07-mcp](../f07-mcp/README.md)
- **关键产物**：远程 Agent 协作设计（当前为设计草案）
- **覆盖能力**：`a2a`, `remote-task-lifecycle`

## 1. 为什么朴素做法会出问题

本来同一个代码库里的两个模块，强行拆成两个 HTTP Agent 服务通过 A2A 互相发自然语言消息，白白引入网络超时、分布式追踪断裂、重试幂等和鉴权同步等一整套分布式难题。

## 2. 输入 → 处理 / 状态 → 输出

输入：跨服务任务请求（带全局 `trace_id` 与幂等键）
处理：提交远程任务 → 监听状态流或回调 → 校验返回的 `Artifact` 签名与来源 → 汇总回本地 `RunResult`。
输出：可跨服务串联追踪的远程交付物。

预期可观察的关键步骤：

```text
submit → stream → artifact → complete
```

## 3. 代码入口与动手运行

相关源码与测试文件：

- [`docs/adrs/0001-framework-boundaries.md`](../../docs/adrs/0001-framework-boundaries.md)

运行命令：

```bash
uv run agent-lab verify
```

**预期现象**：当前为前沿设计实验；先确保单进程内的离线校验全通，只有在组织或部署边界真实存在时再评估 A2A。

## 4. 主动制造失败与检查点

不要只跑正常路径，重点核对以下失败场景：

- `lost-correlation`
- `duplicate-task`
- `trust-mismatch`

确定性校验断言：

- `remote-boundary-real`
- `trace-correlated`

关联评测集：`frontier-a2a-candidate`

## 5. 工程代价与取舍

A2A 适合跨团队异构 Agent 的松耦合协作；但在单团队单服务内部，直接用强类型函数或 LangGraph 子图更简单、更快、也更好排查。

[返回全部实验目录](../README.md)
