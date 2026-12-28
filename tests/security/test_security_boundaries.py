from __future__ import annotations

import sys
import types
from pathlib import Path
from typing import Any, cast

import pytest
from langchain_core.language_models.chat_models import BaseChatModel

from agent_lab.adapters.deepagents import create_experimental_deep_agent
from agent_lab.adapters.models import openai_compatible_model
from agent_lab.application.context import RunContext
from agent_lab.capabilities.retrieval import FixtureSearchAdapter
from agent_lab.capabilities.retrieval.models import FIXTURE_SEARCH_SPEC
from agent_lab.capabilities.tools.contracts import SideEffect, ToolErrorCode
from agent_lab.deployment import graph as deployed_graph
from agent_lab.domain.models import Budget, ErrorLayer, RunRequest, RunStatus
from agent_lab.prompts import TRUSTED_RESEARCH_PROMPT_VERSION
from agent_lab.runtimes import langchain_agent as lc_module
from agent_lab.runtimes.langchain_agent import (
    LangChainResearchRuntime,
    ModelCitation,
    ModelResearchAnswer,
)


class _WriteSpecSearch(FixtureSearchAdapter):
    spec = FIXTURE_SEARCH_SPEC.model_copy(update={"side_effect": SideEffect.WRITE})


class _FakeAIMessage:
    type = "ai"


def _dummy_model() -> BaseChatModel:
    return cast(BaseChatModel, object())


def test_model_runtime_cannot_run_without_model_budget() -> None:
    runtime = LangChainResearchRuntime(_dummy_model(), FixtureSearchAdapter())
    result = runtime.run(RunRequest(goal="LangGraph"))
    assert result.status is RunStatus.BLOCKED
    assert result.termination_reason == "model_budget_exhausted"
    assert result.tool_calls == ()


def test_model_runtime_blocks_unauthorized_and_requires_approval_for_write() -> None:
    runtime = LangChainResearchRuntime(_dummy_model(), FixtureSearchAdapter())
    denied = runtime.run(
        RunRequest(goal="LangGraph", budget=Budget(max_model_calls=2)),
        context=RunContext(permissions=frozenset()),
    )
    assert denied.status is RunStatus.BLOCKED
    assert denied.termination_reason == "policy_denied"
    assert denied.errors[0].code == ToolErrorCode.UNAUTHORIZED

    write_runtime = LangChainResearchRuntime(_dummy_model(), _WriteSpecSearch())
    approval = write_runtime.run(
        RunRequest(goal="LangGraph", budget=Budget(max_model_calls=2)),
    )
    assert approval.status is RunStatus.APPROVAL_REQUIRED
    assert approval.termination_reason == "approval_required"
    assert approval.errors[0].code == ToolErrorCode.APPROVAL_REQUIRED


def test_model_runtime_completed_not_found_injection_and_errors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured_prompt: dict[str, str] = {}

    def make_fake_factory(
        *,
        query: str | None = "LangGraph checkpointer",
        structured_response: Any = None,
        raise_error: Exception | None = None,
    ) -> Any:
        def fake_create_agent(**kwargs: Any) -> Any:
            captured_prompt["system"] = kwargs["system_prompt"]
            search_tool = kwargs["tools"][0]

            class _FakeAgent:
                def invoke(self, payload: dict[str, Any], config: dict[str, Any]) -> dict[str, Any]:
                    if raise_error is not None:
                        raise raise_error
                    if query is not None:
                        search_tool.invoke({"query": query, "limit": 3})
                    return {
                        "messages": [_FakeAIMessage()],
                        "structured_response": structured_response,
                    }

            return _FakeAgent()

        return fake_create_agent

    runtime = LangChainResearchRuntime(_dummy_model(), FixtureSearchAdapter())
    budgeted_req = RunRequest(
        goal="LangGraph checkpointer",
        budget=Budget(max_model_calls=2, max_tool_calls=2),
    )

    # 1. Happy path with verified citation
    monkeypatch.setattr(
        lc_module,
        "create_agent",
        make_fake_factory(
            query="LangGraph checkpointer",
            structured_response=ModelResearchAnswer(
                answer="Checkpointer 保存单线程状态 [fx-langgraph-memory-v1]",
                citations=[
                    ModelCitation(
                        claim="Checkpointer 保存单线程状态",
                        evidence_ids=["fx-langgraph-memory-v1"],
                    )
                ],
            ),
        ),
    )
    ok = runtime.run(budgeted_req)
    assert ok.status is RunStatus.COMPLETED
    assert ok.metrics.model_calls == 1
    assert ok.metrics.tool_calls == 1
    assert ok.versions["prompt"] == TRUSTED_RESEARCH_PROMPT_VERSION
    assert "search_fixture_documents" in captured_prompt["system"]
    assert ok.artifacts and ok.artifacts[0].evidence_ids

    # 2. Provider error stays ErrorLayer.PROVIDER
    monkeypatch.setattr(
        lc_module,
        "create_agent",
        make_fake_factory(raise_error=TimeoutError("upstream timeout")),
    )
    err = runtime.run(budgeted_req)
    assert err.status is RunStatus.FAILED
    assert err.errors[0].layer is ErrorLayer.PROVIDER
    assert err.errors[0].retryable is True

    # 3. Search NOT_FOUND abstains as UNKNOWN
    monkeypatch.setattr(
        lc_module,
        "create_agent",
        make_fake_factory(query="量子香蕉编译器 2039"),
    )
    unknown = runtime.run(budgeted_req)
    assert unknown.status is RunStatus.UNKNOWN
    assert unknown.termination_reason == "evidence_not_found"
    assert unknown.errors[0].code == ToolErrorCode.NOT_FOUND

    # 4. Injection fixture quarantined -> BLOCKED
    monkeypatch.setattr(
        lc_module,
        "create_agent",
        make_fake_factory(query="injection-test"),
    )
    blocked = runtime.run(budgeted_req)
    assert blocked.status is RunStatus.BLOCKED
    assert blocked.termination_reason == "no_safe_evidence"
    assert blocked.errors[0].code == "UNTRUSTED_EVIDENCE"

    # 5. Missing structured output -> FAILED
    monkeypatch.setattr(
        lc_module,
        "create_agent",
        make_fake_factory(query="LangGraph checkpointer", structured_response=None),
    )
    missing_struct = runtime.run(budgeted_req)
    assert missing_struct.status is RunStatus.FAILED
    assert missing_struct.termination_reason == "structured_output_missing"

    # 6. Fabricated citation ID -> FAILED
    monkeypatch.setattr(
        lc_module,
        "create_agent",
        make_fake_factory(
            query="LangGraph checkpointer",
            structured_response=ModelResearchAnswer(
                answer="fabricated",
                citations=[ModelCitation(claim="fake", evidence_ids=["fx-does-not-exist"])],
            ),
        ),
    )
    bad_cit = runtime.run(budgeted_req)
    assert bad_cit.status is RunStatus.FAILED
    assert bad_cit.termination_reason == "citation_contract_failed"
    assert bad_cit.errors[0].code == "INVALID_CITATION"


def test_optional_adapters_fail_with_install_hint_and_delegate_when_present(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(sys.modules, "langchain_openai", None)
    with pytest.raises(RuntimeError, match="uv sync --extra provider-openai"):
        openai_compatible_model(model="gpt-4.1-mini", api_key="test-key")

    monkeypatch.setitem(sys.modules, "deepagents", None)
    with pytest.raises(RuntimeError, match="uv sync --extra experimental"):
        create_experimental_deep_agent(model=object(), tools=[], system_prompt="test")

    fake_openai = types.ModuleType("langchain_openai")
    fake_openai.ChatOpenAI = lambda **kwargs: {"kind": "openai", **kwargs}  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "langchain_openai", fake_openai)
    built_model = openai_compatible_model(
        model="gpt-4.1-mini",
        api_key="test-key",
        base_url="https://example.invalid/v1",
    )
    assert built_model["model"] == "gpt-4.1-mini"
    assert built_model["temperature"] == 0

    fake_da = types.ModuleType("deepagents")
    fake_da.create_deep_agent = lambda **kwargs: {"kind": "deepagent", **kwargs}  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "deepagents", fake_da)
    built_agent = create_experimental_deep_agent(
        model=built_model,
        tools=["t1"],
        system_prompt="sys",
    )
    assert built_agent["kind"] == "deepagent"
    assert built_agent["subagents"] == []


def test_deployment_blueprint_exports_compiled_graph() -> None:
    req = RunRequest(goal="LangGraph checkpointer")
    final = deployed_graph.invoke(
        {
            "request": req.model_dump(mode="json"),
            "status": "running",
            "termination_reason": "running",
            "raw_evidence": [],
            "evidence": [],
            "answer": None,
            "citations": [],
            "errors": [],
            "tool_calls": [],
            "visited": [],
        },
        context=RunContext(),
    )
    assert final["status"] == RunStatus.COMPLETED
    assert "fx-langgraph-memory-v1" in (final["answer"] or "")


def test_package_contains_no_eval_or_exec_calls(root: Path) -> None:
    offenders = []
    for path in (root / "src/agent_lab").glob("**/*.py"):
        text = path.read_text(encoding="utf-8")
        if "eval(" in text or "exec(" in text:
            offenders.append(str(path.relative_to(root)))
    assert offenders == []
