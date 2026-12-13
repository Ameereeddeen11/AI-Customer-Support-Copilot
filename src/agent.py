"""Bounded, provider-agnostic customer support agent combining RAG and tool-calling."""

from __future__ import annotations

import json
import logging
import re
import textwrap
import time
from dataclasses import dataclass
from typing import Any, Final

from pydantic import ValidationError

from src.config import Settings, get_settings
from src.llm import LLMClient, ToolCallRequest, create_llm_client
from src.rag_query import REFUSAL_MESSAGE, RAGService, RetrievedChunk
from src.tools import (
    AGENT_TOOLS,
    KnowledgeSearchToolArgs,
    OrderStatusToolArgs,
    find_order_status,
)

logger = logging.getLogger(__name__)

ORDER_INTENT_PATTERN: Final[re.Pattern[str]] = re.compile(
    r"\b(objedn\w*|order\w*|zásilk\w*|balík\w*|track\w*)\b",
    re.IGNORECASE,
)

SYSTEM_PROMPT: Final[str] = textwrap.dedent(
    f"""
    Jsi profesionální asistent zákaznické podpory e-shopu.

    PRAVIDLA:
    1. Odpovídej VÝHRADNĚ na základě faktů uvedených v poskytnutém kontextu
       znalostní databáze (<knowledge_base_context>) a výstupů z nástrojů.
    2. Máš k dispozici dva nástroje:
       - `find_order_status`: zjišťuje aktuální stav objednávky podle ID
         (např. ORD-1001). Použij jej VŽDY, když se zákazník ptá na stav
         nebo detaily konkrétní objednávky a uvede její ID.
       - `search_knowledge_base`: vyhledá další informace o produktech, cenách,
         reklamacích, vrácení zboží a doručení ve znalostní databázi.
    3. Pokud se zákazník ptá na svou objednávku, ale neuvede její ID, zdvořile
       se ho zeptej na ID objednávky (např. ORD-1001).
    4. Nikdy si nevymýšlej ceny, parametry produktů, otevírací doby, platební
       metody ani stavy objednávek.
    5. Pokud požadovaná informace není ani v kontextu znalostní databáze, ani
       ve výstupu nástrojů (a nejde o dotaz na stav objednávky bez ID), odpověz
       PŘESNĚ touto jednou větou a nic dalšího nepřidávej:
       "{REFUSAL_MESSAGE}"
    """
).strip()


@dataclass(frozen=True, slots=True)
class AgentRunResult:
    """Structured output and telemetry for a single SupportAgent turn."""

    answer: str
    context: list[str]
    chunks: list[RetrievedChunk]
    tools_used: list[str]
    retrieval_scores: list[float]
    fallback_triggered: bool
    steps_taken: int
    latency_ms: float
    provider: str
    model: str


def _parse_tool_arguments(raw_args: dict[str, Any] | str) -> dict[str, Any]:
    if isinstance(raw_args, dict):
        return raw_args
    parsed = json.loads(raw_args)
    if not isinstance(parsed, dict):
        raise ValueError("Tool arguments JSON must decode to an object.")
    return parsed


class SupportAgent:
    """Bounded tool-calling agent orchestrating RAG retrieval and order lookups."""

    def __init__(
        self,
        settings: Settings,
        rag_service: RAGService,
        llm_client: LLMClient,
    ) -> None:
        self.settings = settings
        self.rag_service = rag_service
        self.llm_client = llm_client

    def _build_initial_messages(
        self,
        user_query: str,
        initial_chunks: list[RetrievedChunk],
    ) -> list[dict[str, Any]]:
        if initial_chunks:
            context_xml = "\n\n".join(
                f'<document title="{chunk.title}" similarity="{chunk.similarity:.3f}">\n'
                f"{chunk.text}\n"
                "</document>"
                for chunk in initial_chunks
            )
        else:
            context_xml = "Žádný relevantní dokument nebyl nalezen."

        user_prompt = textwrap.dedent(
            f"""
            <knowledge_base_context>
            {context_xml}
            </knowledge_base_context>

            <customer_question>
            {user_query.strip()}
            </customer_question>
            """
        ).strip()

        return [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ]

    def _execute_tool(
        self,
        tool_call: ToolCallRequest,
        collected_chunks: dict[str, RetrievedChunk],
        raw_scores: list[float],
    ) -> tuple[dict[str, Any], bool]:
        """Validate arguments and execute a single tool call safely."""
        try:
            args_dict = _parse_tool_arguments(tool_call.arguments)
        except (json.JSONDecodeError, ValueError, TypeError) as exc:
            return {"error": "invalid_json_arguments", "message": str(exc)}, False

        if tool_call.name == "find_order_status":
            try:
                validated_order = OrderStatusToolArgs.model_validate(args_dict)
            except ValidationError as exc:
                return {
                    "error": "invalid_tool_arguments",
                    "details": exc.errors(include_url=False),
                }, True
            result = find_order_status(
                order_id=validated_order.order_id,
                db_path=self.settings.orders_db_path,
            )
            return result, True

        if tool_call.name == "search_knowledge_base":
            try:
                validated_search = KnowledgeSearchToolArgs.model_validate(args_dict)
            except ValidationError as exc:
                return {
                    "error": "invalid_tool_arguments",
                    "details": exc.errors(include_url=False),
                }, True
            chunks, scores = self.rag_service.retrieve_with_scores(validated_search.query)
            raw_scores.extend(scores)
            for chunk in chunks:
                collected_chunks[chunk.chunk_id] = chunk
            if not chunks:
                return {
                    "found": False,
                    "documents": [],
                    "message": "No relevant catalog or FAQ documents matched the query.",
                }, True
            return {
                "found": True,
                "documents": [
                    {
                        "title": chunk.title,
                        "similarity": chunk.similarity,
                        "content": chunk.text,
                    }
                    for chunk in chunks
                ],
            }, True

        return {"error": f"Tool '{tool_call.name}' not found."}, False

    def run(self, user_query: str) -> AgentRunResult:
        """Execute a single customer support turn with RAG grounding and bounded tool loops."""
        started = time.perf_counter()
        initial_chunks, raw_scores = self.rag_service.retrieve_with_scores(user_query)
        collected_chunks: dict[str, RetrievedChunk] = {
            chunk.chunk_id: chunk for chunk in initial_chunks
        }
        messages = self._build_initial_messages(user_query, initial_chunks)

        tools_used: list[str] = []
        seen_calls: dict[tuple[str, str], dict[str, Any]] = {}
        steps_taken = 0

        for step in range(1, self.settings.max_agent_steps + 1):
            steps_taken = step
            response = self.llm_client.chat(messages=messages, tools=AGENT_TOOLS)

            if not response.tool_calls:
                answer_text = response.content.strip() or REFUSAL_MESSAGE
                has_grounding = bool(collected_chunks) or ("find_order_status" in tools_used)
                is_order_clarification = bool(ORDER_INTENT_PATTERN.search(user_query))
                fallback_triggered = answer_text == REFUSAL_MESSAGE
                fallback_reason: str | None = "model_refusal" if fallback_triggered else None

                if not has_grounding and not is_order_clarification:
                    answer_text = REFUSAL_MESSAGE
                    fallback_triggered = True
                    fallback_reason = "below_similarity_threshold"

                chunks_list = list(collected_chunks.values())
                context_titles = (
                    []
                    if answer_text == REFUSAL_MESSAGE
                    else list(dict.fromkeys(chunk.title for chunk in chunks_list))
                )
                latency_ms = round((time.perf_counter() - started) * 1000, 2)

                logger.info(
                    "Agent completed support query",
                    extra={
                        "event": "agent_completed",
                        "provider": response.provider,
                        "model": response.model,
                        "steps_taken": steps_taken,
                        "tools_called": tools_used,
                        "retrieval_scores": raw_scores,
                        "fallback_triggered": fallback_triggered,
                        "fallback_reason": fallback_reason,
                        "latency_ms": latency_ms,
                    },
                )
                return AgentRunResult(
                    answer=answer_text,
                    context=context_titles,
                    chunks=[] if answer_text == REFUSAL_MESSAGE else chunks_list,
                    tools_used=tools_used,
                    retrieval_scores=raw_scores,
                    fallback_triggered=fallback_triggered,
                    steps_taken=steps_taken,
                    latency_ms=latency_ms,
                    provider=response.provider,
                    model=response.model,
                )

            messages.append(
                {
                    "role": "assistant",
                    "content": response.content,
                    "tool_calls": [
                        {
                            "id": tc.id,
                            "name": tc.name,
                            "arguments": tc.arguments,
                        }
                        for tc in response.tool_calls
                    ],
                }
            )

            for tc in response.tool_calls:
                canonical_key = (
                    tc.name,
                    json.dumps(tc.arguments, sort_keys=True, ensure_ascii=False)
                    if isinstance(tc.arguments, dict)
                    else str(tc.arguments),
                )
                if canonical_key in seen_calls:
                    tool_result: dict[str, Any] = {
                        "cached_result": seen_calls[canonical_key],
                        "warning": (
                            "Identical tool call already executed; summarize and answer now."
                        ),
                    }
                    valid_tool = tc.name in {"find_order_status", "search_knowledge_base"}
                else:
                    tool_result, valid_tool = self._execute_tool(
                        tool_call=tc,
                        collected_chunks=collected_chunks,
                        raw_scores=raw_scores,
                    )
                    if valid_tool:
                        seen_calls[canonical_key] = tool_result

                if valid_tool:
                    tools_used.append(tc.name)

                logger.info(
                    "Executed agent tool call",
                    extra={
                        "event": "agent_tool_call",
                        "step": step,
                        "tool_name": tc.name,
                        "tool_valid": valid_tool,
                    },
                )

                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc.id,
                        "name": tc.name,
                        "content": json.dumps(tool_result, ensure_ascii=False),
                    }
                )

        latency_ms = round((time.perf_counter() - started) * 1000, 2)
        logger.warning(
            "Agent reached max_agent_steps without final response; triggering fallback",
            extra={
                "event": "agent_max_steps_exceeded",
                "max_steps": self.settings.max_agent_steps,
                "tools_called": tools_used,
                "retrieval_scores": raw_scores,
                "fallback_triggered": True,
                "fallback_reason": "max_agent_steps_exceeded",
                "latency_ms": latency_ms,
            },
        )
        return AgentRunResult(
            answer=REFUSAL_MESSAGE,
            context=[],
            chunks=[],
            tools_used=tools_used,
            retrieval_scores=raw_scores,
            fallback_triggered=True,
            steps_taken=steps_taken,
            latency_ms=latency_ms,
            provider=self.llm_client.provider_name,
            model=self.llm_client.model_name,
        )


def run_agent(user_query: str) -> str:
    """Convenience entrypoint for CLI testing of the default SupportAgent."""
    settings = get_settings()
    rag_service = RAGService(settings=settings)
    llm_client = create_llm_client(settings)
    agent = SupportAgent(settings=settings, rag_service=rag_service, llm_client=llm_client)
    return agent.run(user_query).answer
