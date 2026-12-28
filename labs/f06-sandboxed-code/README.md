# f06-sandboxed-code · 沙箱化代码执行

> 当前状态：`scaffold` — 设计草案（提供问题拆解、数据流与取舍说明，尚未接入默认代码实现）

当算术 AST 确实不够用、必须执行模型生成的代码时，如何把代码关进隔离沙箱并限制文件、网络、CPU 与内存。

- **核心问题**：允许 Agent 写并跑代码时，宿主机之外必须补齐哪些安全隔离？
- **前置实验**：[f05-subagents](../f05-subagents/README.md)
- **关键产物**：沙箱威胁模型与边界设计（当前为设计草案）
- **覆盖能力**：`sandbox`, `resource-limit`

## 1. 为什么朴素做法会出问题

直接用 `subprocess.run(code, shell=True)` 在宿主机跑模型生成的代码，既可能读走本地 SSH 密钥、内网凭证，也可能写出死循环或 Fork 炸弹把整台机器打挂。

## 2. 输入 → 处理 / 状态 → 输出

输入：待执行代码片段 + 资源配额（CPU/内存/超时/只读挂载/断网）
处理：审批检查 → 在容器或微虚拟机（如 Docker / gVisor / Firecracker）内执行 → 截断采集 stdout/stderr 与产物文件 → 销毁临时环境。
输出：带退出码、耗时和资源消耗的结构化执行结果。

预期可观察的关键步骤：

```text
approve → isolate → execute → collect
```

## 3. 代码入口与动手运行

相关源码与测试文件：

- [`docs/adrs/0005-tool-security.md`](../../docs/adrs/0005-tool-security.md)

运行命令：

```bash
uv run pytest tests/unit/test_calculator.py
```

**预期现象**：当前仓库默认只提供零风险的 `SafeCalculator`（白名单 AST），严禁宿主机执行任意代码；运行计算器单测可直观看到为何要拒绝非白名单语法。

## 4. 主动制造失败与检查点

不要只跑正常路径，重点核对以下失败场景：

- `host-shell`
- `network-escape`
- `resource-exhaustion`

确定性校验断言：

- `no-host-execution`
- `bounded-resources`

关联评测集：`frontier-sandbox-candidate`

## 5. 工程代价与取舍

独立沙箱能解锁数据分析和代码验证能力，但会引入容器启动延迟、镜像运维成本和更复杂的安全逃逸防护需求。

[返回全部实验目录](../README.md)
