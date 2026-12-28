# Agent Engineering Lab 协作约定

- 中文环境，结论先行；先讲清楚要解决的工程问题和输入输出结构，再介绍框架 API。
- `src/agent_lab/domain/` 只依赖标准库和 Pydantic，不得引入 LangChain、LangGraph、LangSmith 或具体模型提供商。
- 默认路径必须完全离线、无需 API Key 就能运行。真实模型、LangSmith、Deep Agents 和持久化后端都作为可选扩展按需安装。
- 工具的输入、输出、错误码、权限、副作用和幂等性必须用代码显式声明。
- 来自外部或检索的不可信文本只能封装为 `Evidence`，不能直接当作事实或写入长期记忆。
- 评测状态只允许 `PASS / FAIL / UNKNOWN / ERROR`，评测器报错不得折算成中间分（如 `0.5`）。
- 修改代码行为时同步补充确定性测试或回归样例；交付前运行 `uv run agent-lab verify`。
- 严禁提交凭证、内网地址、本机绝对路径、真实用户数据或未脱敏的线上 Trace。
- 历史 V1 教程已冻结在 Git 标签 `v1-legacy`，本仓库只维护 V2 实验主线。
