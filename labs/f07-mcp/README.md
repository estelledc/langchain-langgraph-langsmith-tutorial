# f07-mcp · MCP 外部工具边界适配

> 当前状态：`scaffold` — 设计草案（提供问题拆解、数据流与取舍说明，尚未接入默认代码实现）

把 Model Context Protocol（MCP）放在外围适配层，防止外部协议变更或不可信 MCP Server 污染内部领域模型。

- **核心问题**：怎么享受 MCP 工具生态的便利，同时守住内部类型校验、权限控制和安全隔离？
- **前置实验**：[f06-sandboxed-code](../f06-sandboxed-code/README.md)
- **关键产物**：MCP 适配层设计（当前为设计草案）
- **覆盖能力**：`mcp-adapter`, `external-tools`

## 1. 为什么朴素做法会出问题

把外部 MCP Server 暴露的所有工具不经筛选直接塞给模型，结果对方一改 Schema 导致本地崩溃，或者恶意 MCP 工具在描述里藏提示注入诱导越权。

## 2. 输入 → 处理 / 状态 → 输出

输入：MCP Server 工具清单与调用请求
处理：在适配层将 MCP 工具映射为本地 `ToolSpec`（显式标注权限、副作用和 `untrusted=True`）→ 经 `ToolPolicy` 鉴权 → 调用 MCP 并把返回值归一化为 `Evidence` 或结构化错误码。
输出：与本地工具格式完全一致的调用记录与结果。

预期可观察的关键步骤：

```text
discover → authorize → invoke → normalize
```

## 3. 代码入口与动手运行

相关源码与测试文件：

- [`docs/adrs/0001-framework-boundaries.md`](../../docs/adrs/0001-framework-boundaries.md)

运行命令：

```bash
uv run pytest tests/contracts/test_tool_contracts.py
```

**预期现象**：当前为前沿设计实验；运行工具接口测试可查看内部 `ToolSpec` 和错误码标准，所有外部 MCP 工具都应先适配到这套标准再进入运行时。

## 4. 主动制造失败与检查点

不要只跑正常路径，重点核对以下失败场景：

- `schema-drift`
- `untrusted-server`
- `permission-escalation`

确定性校验断言：

- `internal-contract-stable`
- `server-trust-explicit`

关联评测集：`frontier-mcp-candidate`

## 5. 工程代价与取舍

统一协议降低了接入第三方工具的重复开发量，但每个外部 Server 都是新的故障点和安全边界，不能省略鉴权与超时熔断。

[返回全部实验目录](../README.md)
