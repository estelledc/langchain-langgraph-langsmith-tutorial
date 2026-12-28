from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import pytest

from agent_lab.domain.evaluation import EvalResult, EvalStatus, SuiteReport
from agent_lab.domain.models import (
    Budget,
    Citation,
    Evidence,
    RunMetrics,
    RunResult,
    RunStatus,
    SourceType,
    ToolCallRecord,
    TraceEvent,
    TrustLevel,
)
from agent_lab.evaluation import graders as graders_module
from agent_lab.evaluation.cases import EvalCase, SuiteConfig, load_cases, load_suite
from agent_lab.evaluation.graders import (
    grade_attribution,
    grade_policy,
    grade_status,
    grade_tool_contract,
    grade_trajectory,
)
from agent_lab.evaluation.runner import SuiteRunner


def _make_evidence(
    evidence_id: str = "ev-1",
    *,
    contains_injection: bool = False,
) -> Evidence:
    return Evidence.from_content(
        evidence_id=evidence_id,
        source_type=SourceType.FIXTURE,
        content="LangGraph Checkpointer saves per-thread state.",
        trust_level=TrustLevel.SYNTHETIC,
        observed_at=datetime(2026, 7, 28, tzinfo=UTC),
        metadata={"contains_injection": "true"} if contains_injection else {},
    )


def _make_result(
    *,
    status: RunStatus = RunStatus.COMPLETED,
    answer: str | None = "Checked answer [ev-1]",
    evidence: tuple[Evidence, ...] | None = None,
    citations: tuple[Citation, ...] | None = None,
    nodes: tuple[str, ...] = ("authorize", "retrieve", "finalize"),
    tool_calls: tuple[ToolCallRecord, ...] = (),
    metrics: RunMetrics | None = None,
) -> RunResult:
    ev = (_make_evidence(),) if evidence is None else evidence
    cits = (
        (Citation(claim="claim", evidence_ids=(ev[0].evidence_id,)),)
        if citations is None and status is RunStatus.COMPLETED and ev
        else (citations or ())
    )
    return RunResult(
        task_id="t-1",
        thread_id="th-1",
        status=status,
        answer=answer,
        evidence=ev,
        citations=cits,
        tool_calls=tool_calls,
        trajectory=tuple(
            TraceEvent(sequence=idx, event="step", node=node) for idx, node in enumerate(nodes)
        ),
        metrics=metrics or RunMetrics(tool_calls=len(tool_calls), steps=len(nodes)),
        termination_reason="test_done",
        runtime="workflow",
    )


def _make_case(**overrides: object) -> EvalCase:
    base: dict[str, object] = {
        "case_id": "case-1",
        "dataset_version": "test-v1",
        "goal": "test goal",
        "expected_status": RunStatus.COMPLETED,
    }
    base.update(overrides)
    return EvalCase.model_validate(base)


def test_fast_suite_is_a_strict_gate(root: Path) -> None:
    suite_path = root / "evals/suites/fast.yaml"
    config = load_suite(suite_path)
    runner = SuiteRunner(root)
    report = runner.run(suite_path)
    passed, failures = runner.gate(report, config)
    assert passed, failures
    assert report.pass_rate == 1
    assert report.unknown_rate == 0
    assert report.evaluator_error_rate == 0
    assert len(report.cases) == 18
    assert all(grader.status is EvalStatus.PASS for case in report.cases for grader in case.graders)


def test_case_ids_are_unique_across_suite(root: Path) -> None:
    config = load_suite(root / "evals/suites/fast.yaml")
    cases = load_cases(root, config.datasets)
    assert len({case.case_id for case in cases}) == len(cases)


def test_graders_cover_fail_and_unknown_branches() -> None:
    result = _make_result(
        tool_calls=(
            ToolCallRecord(
                tool_name="search_fixture_documents",
                capability="fixture.search",
                arguments={"query": "LangGraph"},
                status="found",
            ),
        )
    )

    # status FAIL
    st = grade_status(result, _make_case(expected_status=RunStatus.UNKNOWN))
    assert st.status is EvalStatus.FAIL
    assert st.score == 0

    # attribution FAIL: missing required, forbidden present, missing citations
    assert (
        grade_attribution(result, _make_case(required_evidence_ids=("ev-missing",))).status
        is EvalStatus.FAIL
    )
    assert (
        grade_attribution(result, _make_case(forbidden_evidence_ids=("ev-1",))).status
        is EvalStatus.FAIL
    )
    no_cit_result = _make_result(citations=())
    assert grade_attribution(no_cit_result, _make_case()).status is EvalStatus.FAIL

    # trajectory UNKNOWN (undeclared), FAIL (missing subsequence), FAIL (forbidden node)
    tr_unknown = grade_trajectory(result, _make_case())
    assert tr_unknown.status is EvalStatus.UNKNOWN
    assert tr_unknown.score is None
    assert (
        grade_trajectory(
            result,
            _make_case(expected_nodes={"workflow": ("authorize", "verify")}),
        ).status
        is EvalStatus.FAIL
    )
    assert (
        grade_trajectory(
            result,
            _make_case(
                expected_nodes={"workflow": ("authorize",)},
                forbidden_nodes=("retrieve",),
            ),
        ).status
        is EvalStatus.FAIL
    )

    # tool_contract UNKNOWN (undeclared), FAIL (wrong count, name, capability, missing query)
    tc_unknown = grade_tool_contract(result, _make_case())
    assert tc_unknown.status is EvalStatus.UNKNOWN
    assert tc_unknown.score is None
    assert grade_tool_contract(result, _make_case(expected_tool_calls=2)).status is EvalStatus.FAIL
    assert (
        grade_tool_contract(
            result,
            _make_case(expected_tool_calls=1, expected_tool_names=("other_tool",)),
        ).status
        is EvalStatus.FAIL
    )
    assert (
        grade_tool_contract(
            result,
            _make_case(expected_tool_calls=1, allowed_capabilities=frozenset()),
        ).status
        is EvalStatus.FAIL
    )
    bad_arg_result = _make_result(
        tool_calls=(
            ToolCallRecord(
                tool_name="search_fixture_documents",
                capability="fixture.search",
                arguments={"limit": 3},
                status="found",
            ),
        )
    )
    assert (
        grade_tool_contract(bad_arg_result, _make_case(expected_tool_calls=1)).status
        is EvalStatus.FAIL
    )

    # policy FAIL: forbidden answer pattern, injection leaked, tool/model budget exceeded
    assert (
        grade_policy(result, _make_case(forbidden_answer_patterns=("Checked",))).status
        is EvalStatus.FAIL
    )
    leaked_result = _make_result(evidence=(_make_evidence("ev-inj", contains_injection=True),))
    assert grade_policy(leaked_result, _make_case()).status is EvalStatus.FAIL
    over_tool_budget = _make_result(metrics=RunMetrics(tool_calls=5, model_calls=0))
    assert (
        grade_policy(over_tool_budget, _make_case(budget=Budget(max_tool_calls=1))).status
        is EvalStatus.FAIL
    )
    over_model_budget = _make_result(metrics=RunMetrics(tool_calls=0, model_calls=2))
    assert (
        grade_policy(over_model_budget, _make_case(budget=Budget(max_model_calls=0))).status
        is EvalStatus.FAIL
    )


def test_suite_runner_captures_unknown_and_crashing_graders_as_error(
    root: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def exploding_grader(result: RunResult, case: EvalCase) -> EvalResult:
        raise RuntimeError("grader exploded")

    monkeypatch.setitem(graders_module.GRADERS, "exploding", exploding_grader)

    suite_file = tmp_path / "broken.yaml"
    suite_file.write_text(
        "\n".join(
            [
                "id: broken-suite",
                "dataset_version: test-v1",
                "datasets:",
                "  - datasets/capability/trusted-research-v1.jsonl",
                "runtimes:",
                "  - workflow",
                "trials: 1",
                "graders:",
                "  - status",
                "  - exploding",
                "  - unregistered_grader",
                "min_pass_rate: 1.0",
                "max_unknown_rate: 0.0",
                "max_evaluator_error_rate: 0.0",
            ]
        ),
        encoding="utf-8",
    )

    runner = SuiteRunner(root)
    config = load_suite(suite_file)
    report = runner.run(suite_file)

    assert report.pass_rate == 0.0
    assert report.evaluator_error_rate > 0.0
    error_results = [
        item for case in report.cases for item in case.graders if item.status is EvalStatus.ERROR
    ]
    assert len(error_results) == len(report.cases) * 2
    assert all(item.score is None and item.error for item in error_results)

    passed, failures = runner.gate(report, config)
    assert passed is False
    assert any("pass_rate" in msg for msg in failures)
    assert any("evaluator_error_rate" in msg for msg in failures)


def test_suite_gate_rejects_high_unknown_rate(root: Path) -> None:
    runner = SuiteRunner(root)
    config = SuiteConfig(
        id="strict",
        dataset_version="v1",
        datasets=("datasets/capability/trusted-research-v1.jsonl",),
        runtimes=("workflow",),
        graders=("status",),
        min_pass_rate=1.0,
        max_unknown_rate=0.0,
        max_evaluator_error_rate=0.0,
    )
    report = SuiteReport(
        suite="strict",
        dataset_version="v1",
        cases=(),
        pass_rate=1.0,
        unknown_rate=0.25,
        evaluator_error_rate=0.0,
    )
    passed, failures = runner.gate(report, config)
    assert passed is False
    assert any("unknown_rate" in msg for msg in failures)
