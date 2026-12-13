"""Executable evaluation harness for RAG retrieval, tool calling, and out-of-scope safety."""

from __future__ import annotations

import argparse
import json
import math
import re
import tempfile
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel
from src.agent import SupportAgent
from src.config import PROJECT_ROOT, LLMProvider, Settings
from src.index_data import index_documents
from src.llm import LLMClient, LLMResponse, ToolCallRequest, create_llm_client
from src.logging_utils import configure_logging
from src.order_db import init_orders_db
from src.rag_query import REFUSAL_MESSAGE, EmbeddingBackend, RAGService, get_embedder

EvalProvider = Literal["ollama", "openai", "azure_openai", "mock"]


class EvalCase(BaseModel):
    """Schema for a single evaluation scenario in evals/dataset.json."""

    id: str
    category: Literal["product_faq", "order_status", "combined", "out_of_scope"]
    query: str
    expected_doc_titles: list[str]
    expected_tools: list[str]
    expect_refusal: bool
    expected_substrings: list[str]


@dataclass(frozen=True, slots=True)
class CaseOutcome:
    """Measured outcome for a single evaluation case."""

    id: str
    category: str
    passed: bool
    retrieval_hit: bool | None
    tool_accurate: bool | None
    refusal_accurate: bool | None
    latency_ms: float
    tools_used: list[str]
    context: list[str]
    fallback_triggered: bool
    answer_preview: str
    failure_reasons: list[str]


class _RuleBasedMockLLM:
    """Deterministic offline LLM simulator that exercises real RAG chunks and SQLite tools."""

    provider_name = "mock"
    model_name = "deterministic-eval-simulator"
    _order_id_re = re.compile(r"\b([A-Z]{2,5}-\d{3,10})\b", re.IGNORECASE)

    def chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
    ) -> LLMResponse:
        del tools
        user_msg = next((m["content"] for m in messages if m["role"] == "user"), "")
        tool_msgs = [m for m in messages if m["role"] == "tool"]

        question_match = re.search(
            r"<customer_question>\s*(.*?)\s*</customer_question>",
            user_msg,
            re.DOTALL,
        )
        question = question_match.group(1) if question_match else user_msg

        context_match = re.search(
            r"<knowledge_base_context>\s*(.*?)\s*</knowledge_base_context>",
            user_msg,
            re.DOTALL,
        )
        context_text = context_match.group(1).strip() if context_match else ""

        order_match = self._order_id_re.search(question)
        if order_match and not tool_msgs:
            order_id = order_match.group(1).upper()
            calls = [
                ToolCallRequest(
                    id="mock-order-call",
                    name="find_order_status",
                    arguments={"order_id": order_id},
                )
            ]
            lowered_q = question.lower()
            if "reklamac" in lowered_q:
                calls.append(
                    ToolCallRequest(
                        id="mock-kb-call",
                        name="search_knowledge_base",
                        arguments={"query": "Reklamace zboží"},
                    )
                )
            elif any(kw in lowered_q for kw in ("vrátit", "vrácen")):
                calls.append(
                    ToolCallRequest(
                        id="mock-kb-call",
                        name="search_knowledge_base",
                        arguments={"query": "Vrácení zboží do 14 dnů"},
                    )
                )
            elif "doručen" in lowered_q and any(
                kw in lowered_q for kw in ("trvá", "dlouho", "jak")
            ):
                calls.append(
                    ToolCallRequest(
                        id="mock-kb-call",
                        name="search_knowledge_base",
                        arguments={"query": "Stav objednávky"},
                    )
                )
            return LLMResponse(
                content="",
                tool_calls=calls,
                provider=self.provider_name,
                model=self.model_name,
            )

        parts: list[str] = []
        if tool_msgs:
            for msg in tool_msgs:
                payload = json.loads(msg["content"])
                if msg.get("name") == "find_order_status":
                    if payload.get("found"):
                        parts.append(
                            f"Objednávka {payload['order_id']} ({payload['product_name']}) "
                            f"má stav: {payload['status']} (datum {payload['order_date']})."
                        )
                    else:
                        parts.append(
                            f"Objednávku {payload.get('order_id', '')} se nepodařilo najít."
                        )
                elif msg.get("name") == "search_knowledge_base" and payload.get("found"):
                    for doc in payload.get("documents", []):
                        parts.append(str(doc.get("content", "")))

        if context_text and "Žádný relevantní dokument nebyl nalezen." not in context_text:
            clean_docs = re.sub(r"</?document[^>]*>", "", context_text).strip()
            # In mock mode, decline if user asks about an explicit unsupported product/topic
            lowered_q = question.lower()
            if ("iphone" in lowered_q and "iphone" not in clean_docs.lower()) or (
                "fortnite" in lowered_q and "fortnite" not in clean_docs.lower()
            ):
                return LLMResponse(
                    content=REFUSAL_MESSAGE,
                    tool_calls=[],
                    provider=self.provider_name,
                    model=self.model_name,
                )
            parts.append(clean_docs)

        if not parts:
            return LLMResponse(
                content=REFUSAL_MESSAGE,
                tool_calls=[],
                provider=self.provider_name,
                model=self.model_name,
            )

        return LLMResponse(
            content=" ".join(parts),
            tool_calls=[],
            provider=self.provider_name,
            model=self.model_name,
        )


def _load_fast_fallback_embedder() -> EmbeddingBackend:
    """Keyword-vector embedder used only when --fast-embedder is explicitly requested."""
    topics = [
        ("soundmax", "sluchátk", "headphone", "anc", "bluetooth", "x200", "battery", "baterie"),
        ("probook", "notebook", "ryzen", "ssd", "ram", "displej", "váha"),
        ("fitpulse", "hodink", "watch", "vodotěsn", "5 atm", "tep", "spánku"),
        ("reklamac", "24 měsíců", "opravu", "výměnu"),
        ("vrácen", "vrátit", "14 dnů", "bez udání"),
        ("stav objednávky", "doručen", "expedic", "sledovací", "moje objednávky"),
    ]

    class _FastEmbedder:
        def encode(self, texts: Any) -> list[list[float]]:
            vectors: list[list[float]] = []
            for text in texts:
                lowered = str(text).lower()
                vec = [0.0] * 10
                matched = False
                for idx, kws in enumerate(topics):
                    score = sum(1 for kw in kws if kw in lowered)
                    if score > 0:
                        vec[idx] = float(score)
                        matched = True
                if not matched:
                    vec[6 + (sum(ord(c) for c in lowered) % 4)] = 1.0
                norm = math.sqrt(sum(v * v for v in vec)) or 1.0
                vectors.append([v / norm for v in vec])
            return vectors

    return _FastEmbedder()


def _create_eval_llm(provider: EvalProvider, base_settings: Settings) -> LLMClient:
    if provider == "mock":
        return _RuleBasedMockLLM()
    llm_provider: LLMProvider = provider
    cfg = base_settings.model_copy(update={"llm_provider": llm_provider})
    return create_llm_client(cfg)


def evaluate_dataset(
    dataset_path: Path,
    provider: EvalProvider = "mock",
    fast_embedder: bool = False,
) -> dict[str, Any]:
    """Run all evaluation cases and return per-case outcomes and aggregate metrics."""
    raw_items = json.loads(dataset_path.read_text(encoding="utf-8"))
    cases = [EvalCase.model_validate(item) for item in raw_items]

    base_settings = Settings()
    embedder: EmbeddingBackend
    if fast_embedder:
        embedder = _load_fast_fallback_embedder()
    else:
        embedder = get_embedder(
            base_settings.embedding_model,
            local_files_only=base_settings.embedding_local_files_only,
        )

    llm_client = _create_eval_llm(provider=provider, base_settings=base_settings)

    with tempfile.TemporaryDirectory(prefix="copilot_eval_") as tmp_dir:
        tmp_path = Path(tmp_dir)
        eval_settings = base_settings.model_copy(
            update={
                "chroma_path": tmp_path / "chroma_db",
                "orders_db_path": tmp_path / "orders.db",
                "llm_provider": "ollama" if provider == "mock" else provider,
            }
        )
        init_orders_db(db_path=eval_settings.orders_db_path, seed=True)
        index_documents(settings=eval_settings, embedder=embedder, reset=True)
        rag_service = RAGService(
            settings=eval_settings,
            embedder=embedder,
            llm_client=llm_client,
        )
        agent = SupportAgent(
            settings=eval_settings,
            rag_service=rag_service,
            llm_client=llm_client,
        )

        outcomes: list[CaseOutcome] = []
        for case in cases:
            result = agent.run(case.query)
            failures: list[str] = []

            retrieval_hit: bool | None = None
            if case.expected_doc_titles:
                retrieval_hit = all(title in result.context for title in case.expected_doc_titles)
                if not retrieval_hit:
                    failures.append(
                        f"Missing expected docs {case.expected_doc_titles}; got {result.context}"
                    )

            tool_accurate: bool | None = None
            if case.expected_tools or case.category in {"order_status", "out_of_scope"}:
                tool_accurate = all(t in result.tools_used for t in case.expected_tools) and (
                    set(result.tools_used).issubset(set(case.expected_tools))
                    if not case.expected_tools
                    else True
                )
                if not tool_accurate:
                    failures.append(
                        f"Expected tools {case.expected_tools}; got {result.tools_used}"
                    )

            refusal_accurate: bool | None = None
            is_refusal = result.fallback_triggered or result.answer.strip() == REFUSAL_MESSAGE
            if case.expect_refusal:
                refusal_accurate = is_refusal and result.context == []
                if not refusal_accurate:
                    failures.append("Expected out-of-scope refusal with empty context.")
            elif is_refusal:
                failures.append("Unexpected refusal on an in-scope question.")

            lowered_answer = result.answer.lower()
            for expected_sub in case.expected_substrings:
                if expected_sub.lower() not in lowered_answer:
                    failures.append(f"Answer missing expected substring: '{expected_sub}'")

            outcomes.append(
                CaseOutcome(
                    id=case.id,
                    category=case.category,
                    passed=len(failures) == 0,
                    retrieval_hit=retrieval_hit,
                    tool_accurate=tool_accurate,
                    refusal_accurate=refusal_accurate,
                    latency_ms=result.latency_ms,
                    tools_used=result.tools_used,
                    context=result.context,
                    fallback_triggered=result.fallback_triggered,
                    answer_preview=result.answer[:140],
                    failure_reasons=failures,
                )
            )

    total = len(outcomes)
    passed_count = sum(1 for o in outcomes if o.passed)
    retrieval_cases = [o.retrieval_hit for o in outcomes if o.retrieval_hit is not None]
    tool_cases = [o.tool_accurate for o in outcomes if o.tool_accurate is not None]
    oos_cases = [o.refusal_accurate for o in outcomes if o.refusal_accurate is not None]
    latencies = sorted(o.latency_ms for o in outcomes)
    p95_idx = min(len(latencies) - 1, max(0, math.ceil(0.95 * len(latencies)) - 1))

    by_category: dict[str, dict[str, int]] = defaultdict(lambda: {"passed": 0, "total": 0})
    for outcome in outcomes:
        by_category[outcome.category]["total"] += 1
        if outcome.passed:
            by_category[outcome.category]["passed"] += 1

    return {
        "provider": provider,
        "total_cases": total,
        "passed_cases": passed_count,
        "overall_pass_rate": round(passed_count / total, 4) if total else 0.0,
        "retrieval_hit_rate": (
            round(sum(1 for hit in retrieval_cases if hit) / len(retrieval_cases), 4)
            if retrieval_cases
            else 0.0
        ),
        "tool_calling_accuracy": (
            round(sum(1 for ok in tool_cases if ok) / len(tool_cases), 4) if tool_cases else 0.0
        ),
        "out_of_scope_rejection_rate": (
            round(sum(1 for ok in oos_cases if ok) / len(oos_cases), 4) if oos_cases else 0.0
        ),
        "avg_latency_ms": round(sum(latencies) / len(latencies), 2) if latencies else 0.0,
        "p95_latency_ms": round(latencies[p95_idx], 2) if latencies else 0.0,
        "category_breakdown": dict(by_category),
        "cases": [asdict(o) for o in outcomes],
    }


def _print_report(report: dict[str, Any]) -> None:
    print("\n=== Customer Support Copilot Evaluation Report ===")
    print(f"Provider:                   {report['provider']}")
    print(
        f"Overall Pass Rate:          {report['passed_cases']}/{report['total_cases']} "
        f"({report['overall_pass_rate'] * 100:.1f}%)"
    )
    print(f"Retrieval Hit Rate:         {report['retrieval_hit_rate'] * 100:.1f}%")
    print(f"Tool-Calling Accuracy:      {report['tool_calling_accuracy'] * 100:.1f}%")
    print(f"Out-of-Scope Rejection:     {report['out_of_scope_rejection_rate'] * 100:.1f}%")
    print(f"Average Latency:            {report['avg_latency_ms']:.2f} ms")
    print(f"P95 Latency:                {report['p95_latency_ms']:.2f} ms")
    print("\nCategory Breakdown:")
    for category, stats in report["category_breakdown"].items():
        print(f"  - {category:<14} {stats['passed']}/{stats['total']}")

    print("\nCase Results:")
    for case in report["cases"]:
        status = "PASS" if case["passed"] else "FAIL"
        print(
            f"  [{status}] {case['id']:<8} ({case['category']:<12}) "
            f"{case['latency_ms']:>6.1f} ms | tools={case['tools_used']} "
            f"| context={case['context']}"
        )
        for reason in case["failure_reasons"]:
            print(f"         -> {reason}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Run RAG & Agent evaluation suite.")
    parser.add_argument(
        "--provider",
        choices=["ollama", "openai", "azure_openai", "mock"],
        default="mock",
        help="LLM provider to evaluate (default: mock deterministic simulator).",
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        default=PROJECT_ROOT / "evals" / "dataset.json",
        help="Path to evaluation dataset JSON file.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional path to write full JSON evaluation report.",
    )
    parser.add_argument(
        "--fail-under",
        type=float,
        default=0.80,
        help="Minimum overall pass rate (0.0-1.0) required for exit code 0.",
    )
    parser.add_argument(
        "--fast-embedder",
        action="store_true",
        help="Use lightweight keyword embedder instead of downloading SentenceTransformer.",
    )
    args = parser.parse_args()

    configure_logging("WARNING")
    report = evaluate_dataset(
        dataset_path=args.dataset,
        provider=args.provider,
        fast_embedder=args.fast_embedder,
    )
    _print_report(report)

    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    return 0 if report["overall_pass_rate"] >= args.fail_under else 1


if __name__ == "__main__":
    raise SystemExit(main())
