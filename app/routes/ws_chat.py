"""WebSocket streaming chat route for KLEAN Chatbot."""

import asyncio
import json
import logging
import time

from fastapi import APIRouter, WebSocket, WebSocketDisconnect
from pydantic import ValidationError

from app.routes.chat import ChatRequest
from app.services.search_service import get_search_engine
from src.rag.conversation import ChatMessage, recent_history

logger = logging.getLogger(__name__)
router = APIRouter(tags=["WebSocket Chat"])


@router.websocket("/ws/chat")
async def websocket_chat_endpoint(websocket: WebSocket):
    """Stream status, sources, chunks, and a done event for each message.

    Clients can send query, top_k, temperature, and history in a JSON object.
    Including history replaces connection history, even when the list is empty.
    """
    await websocket.accept()
    connection_history: list[ChatMessage] = []

    engine = get_search_engine()
    retrieval_system = "Hybrid RRF (BM25 + FAISS)" if engine.hybrid_retriever else "BM25"
    await websocket.send_json({
        "type": "connected",
        "message": f"Connected to KLEAN Chatbot ({retrieval_system})",
        "retrieval_system": retrieval_system,
        "active_llm": engine.llm_client.__class__.__name__,
    })

    try:
        while True:
            raw_data = await websocket.receive_text()
            if not raw_data.strip():
                continue

            try:
                payload = json.loads(raw_data)
            except json.JSONDecodeError:
                payload = {"query": raw_data}
            if isinstance(payload, str):
                payload = {"query": payload}
            if not isinstance(payload, dict):
                await websocket.send_json({"type": "error", "message": "Expected a chat message."})
                continue

            query = payload.get("query") or payload.get("message") or ""
            if isinstance(query, str) and not query.strip():
                await websocket.send_json({
                    "type": "error",
                    "message": "Query cannot be empty. Please specify a cuisine, dish, or neighborhood.",
                })
                continue

            try:
                request = ChatRequest.model_validate({**payload, "message": query})
            except ValidationError:
                await websocket.send_json({"type": "error", "message": "Invalid chat request."})
                continue

            query = request.message.strip()
            history = request.history if "history" in payload else connection_history
            start = time.perf_counter()
            await websocket.send_json({
                "type": "status",
                "stage": "routing",
                "message": "Preparing your reply…",
            })

            try:
                sources, stream, meta = await asyncio.to_thread(
                    get_search_engine().stream_chat,
                    query=query,
                    top_k=request.top_k,
                    temperature=request.temperature,
                    history=history,
                )

                source_cards = []
                for source in sources:
                    card = {
                        "id": source["doc_id"],
                        "name": source.get("name", "Unknown"),
                        "category": source.get("category", ""),
                        "sub_category": source.get("sub_category", []),
                        "address": source.get("address", ""),
                        "phone": source.get("phone", ""),
                        "website": source.get("website", ""),
                        "latitude": source.get("latitude"),
                        "longitude": source.get("longitude"),
                    }
                    if "score" in source:
                        card["score"] = round(float(source["score"]), 4)
                    source_cards.append(card)

                await websocket.send_json({
                    "type": "sources",
                    "data": source_cards,
                    "num_sources": len(source_cards),
                    "retrieval_method": meta["retrieval_method"],
                    "retrieval_latency_ms": round(meta["retrieval_latency_ms"], 2),
                })
                if meta["llm_provider"] != "None":
                    await websocket.send_json({
                        "type": "status",
                        "stage": "generating",
                        "message": "Writing your reply…",
                    })

                chunks = []
                while (chunk := await asyncio.to_thread(next, stream, None)) is not None:
                    await websocket.send_json({"type": "chunk", "content": chunk})
                    chunks.append(chunk)

                connection_history = recent_history([
                    *history,
                    ChatMessage(role="user", content=query),
                    ChatMessage(
                        role="assistant",
                        content="".join(chunks),
                        source_ids=[card["id"] for card in source_cards],
                    ),
                ])
                await websocket.send_json({
                    "type": "done",
                    "query": query,
                    "intent": meta["intent"],
                    "latency_ms": round((time.perf_counter() - start) * 1000.0, 2),
                    "retrieval_method": meta["retrieval_method"],
                    "llm_provider": meta["llm_provider"],
                })
            except WebSocketDisconnect:
                raise
            except Exception:
                logger.exception("Error during WebSocket streaming chat")
                await websocket.send_json({"type": "error", "message": "Unable to finish the reply. Please try again."})
    except WebSocketDisconnect:
        logger.info("WebSocket chat client disconnected.")
