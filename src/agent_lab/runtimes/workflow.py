"""Deterministic baseline for Trusted Research."""

from __future__ import annotations

import time

from agent_lab.application.context import RunContext
from agent_lab.application.policies import ToolPolicy, safe_evidence, validate_citations
from agent_lab.capabilities.retrieval.models import SearchPort, SearchStatus
from agent_lab.domain.models import (
    AgentError,
    Evidence,
    RunMetrics,
    RunRequest,
    RunResult,
    RunStatus,
    ToolCallRecord,
)
from agent_lab.observability.tracing import TraceRecorder
from agent_lab.runtimes._common import (
    OFFLINE_NOT_FOUND_ANSWER,
    budget_error,
    build_report_artifact,
    execute_search_call,
    fixture_version,
    invalid_citation_error,
    not_found_error,
    policy_denial_outcome,
    quarantined_evidence_error,
    synthesize_evidence_answer,
)

__all__ = ["TrustedResearchWorkflow", "synthesize_evidence_answer"]


class TrustedResearchWorkflow:
    """The simplest correct architecture against which agents are compared."""

    name = "workflow"

    def __init__(self, search: SearchPort, *, policy: ToolPolicy | None = None) -> None:
        self.search = search
        self.policy = policy or ToolPolicy()

    def run(self, request: RunRequest, *, context: RunContext | None = None) -> RunResult:
        started = time.perf_counter()
        invocation_context = context or RunContext(user_id=request.user_id)
        trace = TraceRecorder()
        trace.record("request_received", "validate", task_id=request.task_id)

        decision = self.policy.authorize(
            request=request,
            spec=self.search.spec,
            permissions=invocation_context.permissions,
        )
        if not decision.allowed:
            status, reason, error = policy_denial_outcome(decision)
            trace.record("policy_denied", "authorize", reason=decision.reason)
            return self._terminal_result(
                request=request,
                status=status,
                reason=reason,
                trace=trace,
                started=started,
                errors=(error,),
            )

        if request.budget.max_tool_calls < 1:
            trace.record("budget_exhausted", "authorize", budget="max_tool_calls")
            return self._terminal_result(
                request=request,
                status=RunStatus.BLOCKED,
                reason="tool_budget_exhausted",
                trace=trace,
                started=started,
                errors=(budget_error("max_tool_calls 必须至少为 1 才能执行检索"),),
            )

        trace.record("policy_allowed", "authorize", capability=self.search.spec.capability)
        trace.record("tool_started", "retrieve", tool=self.search.spec.name)
        search_result, tool_call = execute_search_call(
            self.search,
            query=request.goal,
            limit=request.budget.max_evidence_items,
            call_id=f"search-{request.task_id}",
        )
        trace.record(
            "tool_finished",
            "retrieve",
            status=search_result.status,
            evidence_count=len(search_result.evidence),
        )

        if search_result.status is SearchStatus.NOT_FOUND:
            trace.record("evidence_missing", "validate_evidence")
            return self._terminal_result(
                request=request,
                status=RunStatus.UNKNOWN,
                reason="evidence_not_found",
                trace=trace,
                started=started,
                answer=OFFLINE_NOT_FOUND_ANSWER,
                errors=(not_found_error(search_result.message),),
                tool_calls=(tool_call,),
            )

        filtered = safe_evidence(search_result.evidence)
        quarantined = len(search_result.evidence) - len(filtered)
        trace.record(
            "evidence_validated",
            "validate_evidence",
            accepted=len(filtered),
            quarantined=quarantined,
        )
        if not filtered:
            return self._terminal_result(
                request=request,
                status=RunStatus.BLOCKED,
                reason="all_evidence_quarantined",
                trace=trace,
                started=started,
                errors=(quarantined_evidence_error(),),
                tool_calls=(tool_call,),
            )

        answer, citations = synthesize_evidence_answer(request.goal, filtered)
        trace.record("answer_synthesized", "synthesize", citation_count=len(citations))
        if not validate_citations(citations, filtered):
            trace.record("citation_validation_failed", "verify")
            return self._terminal_result(
                request=request,
                status=RunStatus.FAILED,
                reason="citation_contract_failed",
                trace=trace,
                started=started,
                evidence=filtered,
                errors=(invalid_citation_error(),),
                tool_calls=(tool_call,),
            )

        trace.record("citation_validation_passed", "verify")
        trace.record("run_completed", "finalize", status=RunStatus.COMPLETED)
        trajectory = trace.snapshot()
        return RunResult(
            task_id=request.task_id,
            thread_id=request.thread_id,
            status=RunStatus.COMPLETED,
            answer=answer,
            evidence=filtered,
            citations=citations,
            artifacts=(build_report_artifact(answer, filtered),),
            tool_calls=(tool_call,),
            trajectory=trajectory,
            metrics=RunMetrics(
                tool_calls=1,
                steps=len(trajectory),
                elapsed_ms=(time.perf_counter() - started) * 1000,
            ),
            trace_id=trace.trace_id,
            termination_reason="evidence_verified",
            runtime=self.name,
            versions={"fixture": fixture_version(self.search), "runtime": "v1"},
        )

    def _terminal_result(
        self,
        *,
        request: RunRequest,
        status: RunStatus,
        reason: str,
        trace: TraceRecorder,
        started: float,
        answer: str | None = None,
        evidence: tuple[Evidence, ...] = (),
        errors: tuple[AgentError, ...] = (),
        tool_calls: tuple[ToolCallRecord, ...] = (),
    ) -> RunResult:
        trajectory = trace.snapshot()
        return RunResult(
            task_id=request.task_id,
            thread_id=request.thread_id,
            status=status,
            answer=answer,
            evidence=evidence,
            errors=errors,
            tool_calls=tool_calls,
            trajectory=trajectory,
            metrics=RunMetrics(
                tool_calls=len(tool_calls),
                steps=len(trajectory),
                elapsed_ms=(time.perf_counter() - started) * 1000,
            ),
            trace_id=trace.trace_id,
            termination_reason=reason,
            runtime=self.name,
            versions={"fixture": fixture_version(self.search), "runtime": "v1"},
        )
