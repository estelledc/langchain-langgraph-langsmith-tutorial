#!/usr/bin/env python3
"""Generate learner-facing lab pages from curriculum/labs.yaml."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import yaml

STATUS_LABELS = {
    "executable": "可执行（已完成离线实现与自动化测试）",
    "implemented": "已实现（代码已就位，真实模型路径需单独配置 API 验证）",
    "configured": "已配置（本地服务与 CI 配置已就位，线上部署需额外配置鉴权与持久化）",
    "scaffold": "设计草案（提供问题拆解、数据流与取舍说明，尚未接入默认代码实现）",
}


def load_curriculum(root: Path) -> dict[str, Any]:
    return yaml.safe_load((root / "curriculum/labs.yaml").read_text(encoding="utf-8"))


def render_index(curriculum: dict[str, Any]) -> str:
    labs = sorted(curriculum["labs"], key=lambda item: item["order"])
    lines = [
        "# Agent Engineering Labs（25 篇实验指南）",
        "",
        "这套实验不按框架 API 手册排顺序，而是按真实工程问题推进：先用最简单的离线 Python 流水线把数据结构、工具安全、状态流转、检索引用和自动化评测做扎实，再决定要不要引入更重的框架或前沿扩展。",
        "",
    ]
    for track_id in ("core", "frontier"):
        track = curriculum["tracks"][track_id]
        selected = [item for item in labs if item["track"] == track_id]
        lines.extend(
            [
                f"## {track['title']}",
                "",
                track["description"],
                "",
                "| 实验 | 当前状态 | 核心产物 | 解决什么问题 |",
                "|---|---|---|---|",
            ]
        )
        for lab in selected:
            lines.append(
                f"| [{lab['id']} · {lab['title']}]({lab['id']}/README.md) | "
                f"`{lab['status']}` | {lab['artifact']} | {lab['question']} |"
            )
        lines.append("")
    lines.extend(
        [
            "## 状态说明",
            "",
            "- `executable`：已完成离线代码实现与自动化测试，拉下来直接可跑。",
            "- `implemented`：核心代码已写好，但涉及外部模型或可选扩展，需要按需安装 extra 或配置 API Key 实测。",
            "- `configured`：本地服务入口与 CI 校验已配好，不等同于已上线生产环境。",
            "- `scaffold`：前沿或生产闭环专题，当前提供架构设计、失效模式与取舍分析，不虚标为已完成代码。",
            "",
            "> 历史版本说明：早期 4 周 16 篇的 LangChain Tutorial Zero 已归档在 Git 标签 [`v1-legacy`](https://github.com/estelledc/langchain-langgraph-langsmith-tutorial/tree/v1-legacy)。",
            "",
        ]
    )
    return "\n".join(lines)


def _indent_block(text: str) -> list[str]:
    return [line.rstrip() for line in text.strip().splitlines()]


def render_lab(lab: dict[str, Any]) -> str:
    prerequisite_text = (
        ", ".join(f"[{item}](../{item}/README.md)" for item in lab["prerequisites"]) or "无"
    )
    reference_lines = [f"- [`{path}`](../../{path})" for path in lab["references"]]
    io_lines = _indent_block(lab["io_flow"])
    cmd_lines = _indent_block(lab["run_command"])

    lines = [
        f"# {lab['id']} · {lab['title']}",
        "",
        f"> 当前状态：`{lab['status']}` — {STATUS_LABELS[lab['status']]}",
        "",
        lab["summary"],
        "",
        f"- **核心问题**：{lab['question']}",
        f"- **前置实验**：{prerequisite_text}",
        f"- **关键产物**：{lab['artifact']}",
        f"- **覆盖能力**：{', '.join(f'`{item}`' for item in lab['capabilities'])}",
        "",
        "## 1. 为什么朴素做法会出问题",
        "",
        lab["naive_failure"],
        "",
        "## 2. 输入 → 处理 / 状态 → 输出",
        "",
        *io_lines,
        "",
        "预期可观察的关键步骤：",
        "",
        "```text",
        " → ".join(lab["expected_trace"]),
        "```",
        "",
        "## 3. 代码入口与动手运行",
        "",
        "相关源码与测试文件：",
        "",
        *reference_lines,
        "",
        "运行命令：",
        "",
        "```bash",
        *cmd_lines,
        "```",
        "",
        f"**预期现象**：{lab['expected_behavior']}",
        "",
        "## 4. 主动制造失败与检查点",
        "",
        "不要只跑正常路径，重点核对以下失败场景：",
        "",
        *(f"- `{item}`" for item in lab["failure_cases"]),
        "",
        "确定性校验断言：",
        "",
        *(f"- `{item}`" for item in lab["acceptance"]),
        "",
        "关联评测集：" + ", ".join(f"`{item}`" for item in lab["eval_suites"]),
        "",
        "## 5. 工程代价与取舍",
        "",
        lab["tradeoffs"],
        "",
        "[返回全部实验目录](../README.md)",
        "",
    ]
    return "\n".join(lines)


def expected_outputs(root: Path) -> dict[Path, str]:
    curriculum = load_curriculum(root)
    outputs = {root / "labs/README.md": render_index(curriculum)}
    for lab in curriculum["labs"]:
        outputs[root / "labs" / lab["id"] / "README.md"] = render_lab(lab)
    return outputs


def generate(root: Path) -> None:
    for path, content in expected_outputs(root).items():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    args = parser.parse_args()
    generate(args.root.resolve())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
