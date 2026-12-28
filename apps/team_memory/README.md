# Team Memory（规划中）

当前状态：`scaffold`（设计草案）。

这个综合项目计划验证团队决策的版本演进、覆盖关系（supersedes）、来源引用、代码与文档冲突检测以及写入长期记忆前的人工审批。目前尚未实现，仅提供底层通用的 `InMemoryStore`（见 `src/agent_lab/capabilities/memory/store.py`）。

进入实现前需要补齐：决策数据结构、脱敏测试 fixture、版本覆盖语义、审批人校验和专用回归数据集。
