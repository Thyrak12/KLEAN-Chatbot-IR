"""Route dining chats and generate answers grounded in restaurant records."""

import time
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple

from src.rag.context_builder import ContextBuilder
from src.rag.conversation import ChatMessage, recent_history
from src.rag.intent_router import IntentRouter, SOURCE_REFERENCE
from src.rag.llm_client import BaseLLMClient, get_llm_client
from src.rag.prompt_templates import PromptManager


class RAGPipeline:
    """End-to-end RAG pipeline for Phnom Penh restaurant discovery."""

    def __init__(
        self,
        retriever: Any,
        context_builder: Optional[ContextBuilder] = None,
        llm_client: Optional[BaseLLMClient] = None,
        prompt_manager: Optional[PromptManager] = None,
        default_top_k: int = 3,
        retrieval_name: str = "Hybrid RRF",
    ):
        self.retriever = retriever
        self.context_builder = context_builder or ContextBuilder()
        self.llm_client = llm_client or get_llm_client()
        self.prompt_manager = prompt_manager or PromptManager()
        self.default_top_k = default_top_k
        self.retrieval_name = retrieval_name
        self.intent_router = IntentRouter(
            self.llm_client,
            [record.get("name", "") for record in self.context_builder.records_by_id.values()],
        )

    def _prepare(
        self,
        query: str,
        top_k: Optional[int],
        history: Sequence[ChatMessage],
    ) -> Tuple[List[Dict[str, Any]], Dict[str, Any], Optional[str]]:
        clean_query = query.strip()
        meta = {
            "query": clean_query if clean_query else query,
            "intent": None,
            "retrieval_method": "None",
            "llm_provider": "None",
            "retrieval_latency_ms": 0.0,
            "context": "",
            "prompt": "",
        }
        if not clean_query:
            return [], meta, "Please specify a restaurant, cuisine, or neighborhood to get started."

        history = recent_history(history)
        intent = self.intent_router.classify(clean_query, history)
        meta["intent"] = intent
        direct_reply = self.intent_router.direct_reply(intent, clean_query)
        if direct_reply is not None:
            return [], meta, direct_reply

        k = top_k or self.default_top_k
        records = self.context_builder.records_by_id
        raw_candidates = []
        search_query = clean_query
        if intent == "follow_up":
            previous_source_ids = next(
                (
                    ids
                    for turn in reversed(history)
                    if (ids := [source_id for source_id in turn.source_ids if source_id in records])
                ),
                [],
            )
            previous_request = next(
                (
                    turn.content for turn in reversed(history)
                    if turn.role == "user" and self.intent_router.is_dining_request(turn.content)
                ),
                "",
            )
            if previous_source_ids and not self.intent_router.is_refinement(clean_query):
                raw_candidates = [
                    {"doc_id": source_id} for source_id in dict.fromkeys(previous_source_ids)
                ][:k]
                meta["retrieval_method"] = "Previous sources"
            elif previous_request:
                search_query = previous_request
                if not SOURCE_REFERENCE.search(clean_query.casefold()):
                    search_query = f"{clean_query} {previous_request}"
            else:
                return [], meta, "Which restaurants or neighborhood would you like me to look at?"

        if not raw_candidates:
            start = time.perf_counter()
            raw_candidates = self.retriever.search(search_query, top_k=k)
            meta["retrieval_latency_ms"] = (time.perf_counter() - start) * 1000.0
            meta["retrieval_method"] = self.retrieval_name

        sources = []
        for item in raw_candidates:
            record = records.get(item["doc_id"], {})
            sources.append({
                **item,
                "name": record.get("name", "Unknown"),
                "category": record.get("category", ""),
                "sub_category": record.get("sub_category", []),
                "address": record.get("address", ""),
                "phone": record.get("phone", ""),
                "website": record.get("website", ""),
                "latitude": record.get("latitude"),
                "longitude": record.get("longitude"),
            })

        context = self.context_builder.build_context(raw_candidates, max_restaurants=k)
        meta["context"] = context
        meta["prompt"] = self.prompt_manager.build_prompt(clean_query, context, history=history)
        meta["llm_provider"] = self.llm_client.__class__.__name__
        return sources, meta, None

    def ask(
        self,
        query: str,
        top_k: Optional[int] = None,
        temperature: float = 0.3,
        max_tokens: int = 1000,
        history: Sequence[ChatMessage] = (),
    ) -> Dict[str, Any]:
        """Answer a user message with optional prior turns from the same conversation."""
        start = time.perf_counter()
        sources, meta, answer = self._prepare(query, top_k, history)
        llm_latency_ms = 0.0
        if answer is None:
            llm_start = time.perf_counter()
            answer = self.llm_client.generate(
                prompt=meta["prompt"],
                system_prompt=self.prompt_manager.system_prompt,
                temperature=temperature,
                max_tokens=max_tokens,
            )
            llm_latency_ms = (time.perf_counter() - llm_start) * 1000.0

        return {
            **meta,
            "answer": answer,
            "retrieved_restaurants": sources,
            "num_retrieved": len(sources),
            "llm_latency_ms": llm_latency_ms,
            "latency_ms": (time.perf_counter() - start) * 1000.0,
        }

    def stream_ask(
        self,
        query: str,
        top_k: Optional[int] = None,
        temperature: float = 0.3,
        max_tokens: int = 1000,
        history: Sequence[ChatMessage] = (),
    ) -> Tuple[List[Dict[str, Any]], Iterator[str], Dict[str, Any]]:
        """Return source cards, response chunks, and metadata for a chat turn."""
        sources, meta, answer = self._prepare(query, top_k, history)
        if answer is not None:
            return sources, iter((answer,)), meta

        stream = self.llm_client.stream_generate(
            prompt=meta["prompt"],
            system_prompt=self.prompt_manager.system_prompt,
            temperature=temperature,
            max_tokens=max_tokens,
        )
        return sources, stream, meta
