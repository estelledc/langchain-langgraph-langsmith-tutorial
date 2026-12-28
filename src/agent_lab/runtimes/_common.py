"""Shared deterministic helpers reused across Workflow, LangGraph and LangChain runtimes."""

from __future__ import annotations

import hashlib

from agent_lab.application.policies import PolicyDecision
from agent_lab.capabilities.retrieval.models import SearchPort, SearchQuery, SearchResult
from agent_lab.capabilities.tools.contracts import ToolErrorCode
from agent_lab.domain.models import (
    AgentError,
    Artifact,
    Citation,
    ErrorLayer,
    Evidence,
    RunStatus,
    ToolCallRecord,
    utc_now,
)

OFFLINE_NOT_FOUND_ANSWER = "现有离线 fixture 没有支持这个问题的证据，因此不能给出事实性结论。"


def artifact_hash(content: str) -> str:
    return f"sha256:{hashlib.sha256(content.encode('utf-8')).hexdigest()}"


def build_report_artifact(answer: str, evidence: tuple[Evidence, ...]) -> Artifact:
    return Artifact(
        artifact_type="research_report",
        content=answer,
        content_hash=artifact_hash(answer),
        evidence_ids=tuple(item.evidence_id for item in evidence),
    )


def fixture_version(search: SearchPort) -> str:
    return str(getattr(search, "version", "unknown"))


def policy_denial_outcome(decision: PolicyDecision) -> tuple[RunStatus, str, AgentError]:
    if decision.approval_required:
        return (
            RunStatus.APPROVAL_REQUIRED,
            "approval_required",
            AgentError(
                code=ToolErrorCode.APPROVAL_REQUIRED,
                message=decision.reason,
                layer=ErrorLayer.POLICY,
            ),
        )
    return (
        RunStatus.BLOCKED,
        "policy_denied",
        AgentError(
            code=ToolErrorCode.UNAUTHORIZED,
            message=decision.reason,
            layer=ErrorLayer.POLICY,
        ),
    )


def budget_error(message: str) -> AgentError:
    return AgentError(
        code=ToolErrorCode.BUDGET_EXCEEDED,
        message=message,
        layer=ErrorLayer.POLICY,
    )


def not_found_error(message: str) -> AgentError:
    return AgentError(
        code=ToolErrorCode.NOT_FOUND,
        message=message,
        layer=ErrorLayer.TOOL,
    )


def quarantined_evidence_error(
    message: str = "候选证据包含明显的提示注入模式，已隔离",
) -> AgentError:
    return AgentError(
        code="UNTRUSTED_EVIDENCE",
        message=message,
        layer=ErrorLayer.POLICY,
    )


def invalid_citation_error(message: str = "答案引用了不存在的 Evidence ID") -> AgentError:
    return AgentError(
        code="INVALID_CITATION",
        message=message,
        layer=ErrorLayer.RUNTIME,
    )


def execute_search_call(
    search: SearchPort,
    *,
    query: str,
    limit: int,
    call_id: str,
) -> tuple[SearchResult, ToolCallRecord]:
    started_at = utc_now()
    result = search.search(
        SearchQuery(query=query, limit=min(limit, 20)),
        call_id=call_id,
    )
    finished_at = utc_now()
    record = ToolCallRecord(
        call_id=call_id,
        tool_name=search.spec.name,
        capability=search.spec.capability,
        arguments={"query": query, "limit": limit},
        status=result.status,
        error_code=result.error_code,
        started_at=started_at,
        finished_at=finished_at,
    )
    return result, record


def synthesize_evidence_answer(
    goal: str,
    evidence: tuple[Evidence, ...],
) -> tuple[str, tuple[Citation, ...]]:
    """Build a transparent offline answer without pretending to use a model."""

    lines = [f"# {goal}", "", "以下结论只来自版本化离线 fixture：", ""]
    citations: list[Citation] = []
    for item in evidence:
        claim = f"{item.title or item.evidence_id}：{item.content}"
        lines.append(f"- {claim} [{item.evidence_id}]")
        citations.append(Citation(claim=claim, evidence_ids=(item.evidence_id,)))
    lines.extend(
        [
            "",
            "> 证据类型为 fixture；它可用于离线教学和回归，不代表刚刚访问了互联网。",
        ]
    )
    return "\n".join(lines), tuple(citations)
