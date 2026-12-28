# ADR 0004：上下文与长期记忆分层

状态：已采纳

## 决策

不要把“聊天记录”和“长期记忆”混为一谈。项目按数据的生命周期和可序列化属性，把状态明确拆成五层：

| 层级 | 存活范围 | 典型内容 |
|---|---|---|
| **Runtime Context** | 单次调用（不落盘、不序列化） | 用户身份、权限集合、租户 ID、API 客户端、密钥 |
| **Thread State** | 单次会话线程（随 Checkpointer 持久化） | 当前任务输入、候选证据、执行轨迹、人工审批中断点 |
| **Semantic Memory** | 跨会话持久化 | 经过确认的长期事实与用户偏好 |
| **Episodic Memory** | 跨会话持久化 | 经过筛选的历史执行摘要（成功经验或踩坑记录） |
| **Procedural Memory** | 随代码/配置版本化管理 | 系统 Prompt、权限策略、工作流定义、Skill 说明 |

在 LangGraph 里，**Checkpointer 只负责保存单个线程的 Thread State**，跨线程共享的长期数据必须放进独立的 **Store**。

## 长期记忆写入规则

- 每条长期记忆必须带 `namespace`、`key`、来源 `evidence_ids` 和自增 `version`（见 `src/agent_lab/capabilities/memory/store.py`）。
- 来自外部搜索或不可信工具的文本，默认禁止直接写入长期记忆，防止提示注入污染后续所有会话。
- 涉及用户偏好、权限或团队规则的写入，默认要求提供审批人（`approved_by`），未审批返回 `approval_required`。
- 传了相同的 `thread_id` 不代表一定能续接上下文——只有**复用同一个持久化 Checkpointer 实例**时，历史状态才能恢复。
