# Prompts

模型运行时使用的 Prompt 必须带版本号并随包分发，当前文件位于：

- `src/agent_lab/data/prompts/trusted_research_system_v1.txt`

调整 Prompt 时请新建版本文件，在同一批数据集上对比通过率、回归用例、成本和 `UNKNOWN` 比例，不要直接覆盖旧文件内容却沿用旧版本号。
