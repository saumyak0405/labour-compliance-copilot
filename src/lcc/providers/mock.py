"""Deterministic offline `ChatCompletionClient` for AutoGen.

It is a real autogen-core model client: agents call it exactly like OpenAI/Anthropic,
including tool calling (it emits `FunctionCall`s and reads `FunctionExecutionResult`s).
Behind it are the deterministic heuristics in `lcc.agents.*`, selected by the
`[role:<name>]` marker in each agent's system prompt. This makes the full multi-agent
pipeline runnable and testable in CI with zero network access.
"""
from __future__ import annotations

import json
import re
from typing import Any, AsyncGenerator, Mapping, Optional, Sequence

from autogen_core import CancellationToken, FunctionCall
from autogen_core.models import (AssistantMessage, ChatCompletionClient, CreateResult,
                                 FunctionExecutionResultMessage, LLMMessage, ModelInfo, RequestUsage,
                                 SystemMessage, UserMessage)
from autogen_core.tools import Tool, ToolSchema
from pydantic import BaseModel

from lcc.agents.answering import draft_answer, inject_fault, revise
from lcc.agents.extraction import extract_obligations
from lcc.agents.planning import plan_query
from lcc.agents.verification import judge_heuristic
from lcc.schemas import CalcResult, Chunk, DraftAnswer, EvidencePack, QueryPlan

PAYLOAD_RE = re.compile(r"<payload>(.*?)</payload>", re.S)
ROLE_RE = re.compile(r"\[role:(\w+)\]")


class MockSettings(BaseModel):
    fault_rate: float = 0.6         # share of questions whose FIRST draft gets one injected fault
    stubborn: bool = False          # if True the answerer ignores fix instructions (tests budget exhaustion)


class DeterministicMockClient(ChatCompletionClient):
    def __init__(self, corpus: list[Chunk] | None = None, settings: MockSettings | None = None) -> None:
        self.corpus = corpus or []
        self.settings = settings or MockSettings()
        self._usage = RequestUsage(prompt_tokens=0, completion_tokens=0)
        self.calls: list[str] = []
        self.injected_faults: list[str] = []

    # ------------------------------------------------------------------ helpers
    @staticmethod
    def _role(messages: Sequence[LLMMessage]) -> str:
        for m in messages:
            if isinstance(m, SystemMessage) and (r := ROLE_RE.search(m.content)):
                return r.group(1)
        return "unknown"

    @staticmethod
    def _payload(messages: Sequence[LLMMessage]) -> dict:
        for m in reversed(messages):
            if isinstance(m, UserMessage) and isinstance(m.content, str) and (p := PAYLOAD_RE.search(m.content)):
                return json.loads(p.group(1))
        return {}

    def _text(self, s: str) -> CreateResult:
        return CreateResult(finish_reason="stop", content=s, usage=self._usage, cached=False)

    def _calls(self, calls: list[tuple[str, dict]]) -> CreateResult:
        fcs = [FunctionCall(id=f"call_{i}", name=n, arguments=json.dumps(a)) for i, (n, a) in enumerate(calls)]
        return CreateResult(finish_reason="function_calls", content=fcs, usage=self._usage, cached=False)

    # ------------------------------------------------------------------ main entry
    async def create(self, messages: Sequence[LLMMessage], *, tools: Sequence[Tool | ToolSchema] = [],
                     tool_choice: Any = "auto", json_output: Optional[bool | type[BaseModel]] = None,
                     extra_create_args: Mapping[str, Any] = {},
                     cancellation_token: Optional[CancellationToken] = None) -> CreateResult:
        role, payload = self._role(messages), self._payload(messages)
        self.calls.append(role)
        has_tool_results = isinstance(messages[-1], FunctionExecutionResultMessage)

        if role == "planner":
            return self._text(plan_query(payload["query"]).model_dump_json())

        if role == "retriever":
            if has_tool_results:
                return self._text("Evidence collected.")
            calls = [("hybrid_search", {"query": q["question"], "sub_query_id": q["id"], "act": q.get("target_act"),
                                        "state": q.get("state"), "include_superseded": q.get("include_superseded", False)})
                     for q in payload.get("sub_queries", [])]
            calls += [("hybrid_search", {"query": rq, "sub_query_id": f"repair{i}"})
                      for i, rq in enumerate(payload.get("repair_queries", []))]
            return self._calls(calls) if calls else self._text("No retrieval needed.")

        if role == "answerer":
            plan = QueryPlan.model_validate(payload["plan"])
            evidence = EvidencePack.model_validate(payload["evidence"])
            calcs = [CalcResult.model_validate(c) for c in payload.get("calculations", [])]
            if payload.get("mode") == "draft" and plan.calculations and tools and not has_tool_results:
                return self._calls([("statutory_calculator", {"kind": c.kind, **_tool_args(c.params)})
                                    for c in plan.calculations])
            if has_tool_results:
                for content in messages[-1].content:  # type: ignore[union-attr]
                    try:
                        calcs.append(CalcResult.model_validate_json(content.content))
                    except Exception:
                        pass
            clean = draft_answer(plan, evidence, calcs)
            if payload.get("mode") == "revise":
                if self.settings.stubborn:
                    return self._text(json.dumps(payload["previous_draft"]))
                prev = DraftAnswer.model_validate(payload["previous_draft"])
                fixes = {int(k): v for k, v in payload.get("fixes", {}).items()}
                return self._text(revise(prev, clean, fixes).model_dump_json())
            drafted, fault = inject_fault(clean, evidence, self.corpus, plan.original_query, self.settings.fault_rate)
            if fault:
                self.injected_faults.append(fault)
            return self._text(drafted.model_dump_json())

        if role == "verifier":
            evidence = EvidencePack.model_validate(payload["evidence"])
            return self._text(json.dumps({"verdicts": judge_heuristic(payload["claims"], evidence)}))

        if role == "extractor":
            hints = payload.get("heuristic_extraction")
            if hints:
                return self._text(json.dumps(hints))
            related = [Chunk.model_validate(c) for c in payload.get("related", [])]
            return self._text(extract_obligations(payload["text"], related).model_dump_json())

        return self._text("TERMINATE")

    async def create_stream(self, messages, **kwargs) -> AsyncGenerator[str | CreateResult, None]:  # type: ignore[override]
        yield await self.create(messages, **kwargs)

    async def close(self) -> None:
        return None

    def actual_usage(self) -> RequestUsage:
        return self._usage

    def total_usage(self) -> RequestUsage:
        return self._usage

    def count_tokens(self, messages: Sequence[LLMMessage], *, tools: Sequence[Tool | ToolSchema] = []) -> int:
        return sum(len(str(getattr(m, "content", ""))) // 4 for m in messages)

    def remaining_tokens(self, messages: Sequence[LLMMessage], *, tools: Sequence[Tool | ToolSchema] = []) -> int:
        return 1_000_000

    @property
    def capabilities(self):  # type: ignore[override]
        return self.model_info

    @property
    def model_info(self) -> ModelInfo:
        return ModelInfo(vision=False, function_calling=True, json_output=True, family="unknown",
                         structured_output=False, multiple_system_messages=True)


def _tool_args(params: dict) -> dict:
    p = dict(params)
    if "last_drawn_monthly_wage" in p and "monthly_wage" not in p:
        p["monthly_wage"] = p.pop("last_drawn_monthly_wage")
    allowed = {"monthly_wage", "headcount", "years_of_service", "overtime_hours", "quarterly_overtime_hours",
               "state", "fixed_term"}
    return {k: v for k, v in p.items() if k in allowed and v is not None}


__all__ = ["DeterministicMockClient", "MockSettings", "AssistantMessage"]
