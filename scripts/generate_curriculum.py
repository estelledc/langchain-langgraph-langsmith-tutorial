#!/usr/bin/env python3
"""Generate learner-facing lab pages from curriculum/labs.yaml."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import yaml

STAGE_ORDER = ("foundations", "runtimes", "knowledge", "delivery")

STATUS_LABELS = {
    "executable": "可执行（离线代码与自动化测试已就位）",
    "implemented": "已实现（离线单测已覆盖，真实模型或可选扩展按需配置验证）",
    "configured": "已配置（本地图导出与 CI 校验已就位，线上部署需额外配置鉴权与持久化）",
}


def load_curriculum(root: Path) -> dict[str, Any]:
    return yaml.safe_load((root / "curriculum/labs.yaml").read_text(encoding="utf-8"))


def render_index(curriculum: dict[str, Any]) -> str:
    labs = sorted(curriculum["labs"], key=lambda item: item["order"])
    lines = [
        f"# Agent Engineering Labs（{len(labs)} 篇可执行实验）",
        "",
        "这套实验不按框架 API 手册排顺序，而是按真实工程问题推进：先用最简单的离线 Python 流水线把数据结构、工具安全、状态流转、检索引用和自动化评测做扎实，再决定要不要引入更重的运行时或可选扩展。",
        "",
    ]
    for stage_id in STAGE_ORDER:
        stage = curriculum["stages"][stage_id]
        selected = [item for item in labs if item["stage"] == stage_id]
        lines.extend(
            [
                f"## {stage['title']}",
                "",
                stage["description"],
                "",
                "| 实验 | 状态 | 核心产物 | 解决什么问题 |",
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
            "- `executable`：离线代码与自动化测试已完整就位，拉下来无需 API Key 即可运行。",
            "- `implemented`：核心适配代码与离线 Mock 测试已就位；接入真实大模型或可选扩展时按需安装 extra 验证。",
            "- `configured`：本地服务入口（`langgraph.json`）与 CI 校验已配好，不等同于已上线生产环境。",
            "",
        ]
    )
    return "\n".join(lines)


def _strip_block(text: str) -> list[str]:
    return [line.rstrip() for line in text.strip().splitlines()]


def render_lab(lab: dict[str, Any]) -> str:
    prerequisite_text = (
        ", ".join(f"[{item}](../{item}/README.md)" for item in lab["prerequisites"]) or "无"
    )
    reference_lines = [f"- [`{path}`](../../{path})" for path in lab["references"]]
    eval_target_lines = [f"- [`{path}`](../../{path})" for path in lab["eval_targets"]]
    io_lines = _strip_block(lab["io_flow"])
    example_lines = _strip_block(lab["worked_example"])
    cmd_lines = _strip_block(lab["run_command"])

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
        lab["naive_failure"].strip(),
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
        "## 3. 最小可跟算例",
        "",
        *example_lines,
        "",
        "## 4. 代码入口与动手运行",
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
        f"**预期现象**：{lab['expected_behavior'].strip()}",
        "",
        "## 5. 主动制造失败与检查点",
        "",
        "不要只跑正常路径，重点核对以下失败场景：",
        "",
        *(f"- `{item}`" for item in lab["failure_cases"]),
        "",
        "确定性校验断言：",
        "",
        *(f"- `{item}`" for item in lab["acceptance"]),
        "",
        "对应的测试与评测文件：",
        "",
        *eval_target_lines,
        "",
        "## 6. 失效边界与工程代价",
        "",
        lab["tradeoffs"].strip(),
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
