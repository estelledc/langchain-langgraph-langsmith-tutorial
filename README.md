# Agent Engineering Lab

> 从普通 Python 流水线出发，一步步做出可测试、可恢复、可回归验证的 Agent 系统。

很多 Agent 教程从“调通一个大模型 API”开始，结果一上线就踩三个坑：**查不到资料也硬编答案、工具报错混成自然语言、改一次 Prompt 就把旧场景改坏**。

这个仓库换了一种做法：先用一套**完全离线、无需 API Key** 的最小研究助手把输入输出结构、工具安全、状态流转、检索引用和自动化评测跑通，再把普通 Python Workflow、LangChain `create_agent`、自定义 LangGraph 和可选 Deep Agents 放到同一批测试用例上横向对比。

## 5 分钟跑起来

默认路径不读取 `.env`，不调外部模型，也不上传任何数据：

```bash
git clone https://github.com/estelledc/langchain-langgraph-langsmith-tutorial.git
cd langchain-langgraph-langsmith-tutorial
uv sync --frozen
uv run agent-lab run --goal "LangGraph 的 checkpointer 和 Store 有什么区别？"
uv run agent-lab eval --suite fast
```

你会看到一条带来源编号（如 `[fx-langgraph-memory-v1]`）的离线回答，以及一份 9 个用例 × 2 套运行时（`workflow` 与 `langgraph`）= 18 次运行的确定性评测报告。

## 先学哪块、后学哪块

不要一上来就堆多 Agent 框架。先用固定步骤的确定性代码跑通闭环，只有当明确遇到**动态选工具、条件分支、断点恢复、人工审批或长任务卸载**需求时，再往更重的运行时演进：

```mermaid
flowchart LR
    Req["统一输入 RunRequest"] --> A["1. 普通 Python Workflow"]
    Req --> B["2. LangChain create_agent"]
    Req --> C["3. 自定义 LangGraph"]
    Req --> D["4. Deep Agents（可选扩展）"]
    A --> Res["统一输出 RunResult + 同一套评测集"]
    B --> Res
    C --> Res
    D --> Res
```

全站共 **15 个代码支撑的实验（`00` – `14`）**，按工程依赖分成四个阶段（完整目录见 [labs/README.md](labs/README.md)）：

| 阶段 | 实验范围 | 解决什么实际问题 |
|---|---|---|
| **1. 数据结构与工具安全** | `00` – `02` | 什么时候根本不需要 Agent；用 Pydantic 固定输入输出与不变量；给工具加权限白名单、AST 安全计算和结构化错误码 |
| **2. 运行时与上下文隔离** | `03` – `07` | 接入标准工具循环、代码层预算限制、隔离密钥与对话状态、用 LangGraph 做条件分支与人工审批中断恢复 |
| **3. 检索引用与长期记忆** | `08` – `09` | 检索结果先转成带 SHA-256 哈希的 `Evidence` 再生成带引用结论；区分短期会话状态与需要审批的长期记忆 |
| **4. 观测、评测、部署与扩展** | `10` – `14` | 记录节点与工具轨迹；用确定性代码做四态评测（`PASS / FAIL / UNKNOWN / ERROR`）；固化回归集、导出 LangGraph Server 与按需接入 Deep Agents |

## 核心数据流：同一套结构跑所有运行时

领域层（`src/agent_lab/domain/`）只依赖标准库和 Pydantic，不依赖任何大模型框架或厂商 SDK：

```text
RunRequest（目标、约束、允许的能力白名单、Budget 预算）
  ↓
权限与预算检查（ToolPolicy，纯代码强制执行，不靠 Prompt 嘱咐）
  ↓
具体运行时（Workflow / LangChain / LangGraph / Deep Agents）
  ↓
RunResult
  ├── status / termination_reason（明确区分 completed / unknown / blocked / approval_required / failed）
  ├── evidence / citations / artifacts（每条结论必须绑定真实存在的 Evidence ID）
  ├── tool_calls / trajectory / metrics（工具调用、节点轨迹与耗时）
  └── errors（按 input / policy / tool / runtime / provider / evaluator 分层记录）
```

几条写死在代码里的工程底线：

- **离线语料不冒充联网**：离线检索结果明确标注 `source_type="fixture"`、`trust_level="synthetic"`。
- **算术计算不碰 `eval()`**：`SafeCalculator` 只解析白名单 AST 算术节点（节点数 ≤ 40、指数 ≤ 12、结果绝对值 ≤ `1e12`）。
- **密钥不进状态快照**：用户身份、权限、密钥放在不可序列化的 `RunContext` 中，只存活于单次调用。
- **错误不折算成中间分**：评测只输出 `PASS / FAIL / UNKNOWN / ERROR`，后两种状态不带分数，避免用 `0.5` 掩盖评测器崩溃。

## 离线校验能证明什么、不能证明什么

运行 `uv run agent-lab verify` 会自动执行格式检查、Ruff Lint、Mypy 严格类型检查、Pytest 单元测试（全包分支覆盖率 ≥ 85%）、课程与文档链接检查、以及 18 次离线回归评测。

- **能证明**：锁文件可复现安装；Workflow 和 LangGraph 对同一批离线用例产出一致且带引用的结果；无证据问题会老实返回 `unknown`；提示注入文本会被隔离；越权和零预算会在调工具前直接拦截。
- **不能证明**：某个云端大模型 API 今天服务稳定；LangSmith 线上评测已接真实流量；Agent Server 已部署到生产环境。外部模型和线上部署需要单独运行实测并保留记录。

## 常用命令与文档导航

```bash
make sync        # 按 uv.lock 安装依赖
make test        # 运行 pytest 与全包分支覆盖率检查
make eval        # 运行 18 次离线回归评测（fast suite）
make verify      # 运行全部本地离线校验
```

- [环境安装、依赖版本与可选扩展](SETUP.md)
- [15 个可执行实验完整目录](labs/README.md)
- [系统架构、模块边界与安全设计](docs/architecture.md)
- [测试、四态评测与回归数据集说明](docs/verification.md)
- [贡献与提交流程](CONTRIBUTING.md)
