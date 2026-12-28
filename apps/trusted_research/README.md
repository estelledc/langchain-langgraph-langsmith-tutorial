# Trusted Research

这是仓库里第一个完整跑通的端到端示例。直接运行：

```bash
uv run agent-lab run --goal "LangGraph 的 checkpointer 和 Store 有什么区别？"
uv run agent-lab eval --suite fast
```

默认实现完全离线、不调外部模型，覆盖本地 fixture 检索、强类型 `Evidence` 封装、引用 ID 校验、无证据拒答、提示注入隔离、预算限制和结构化 Trace。
