"""Conversation messages shared by the chat entry points and RAG prompts."""

import json
from typing import Literal, Sequence

from pydantic import BaseModel, Field

HISTORY_LIMIT = 12
HISTORY_CONTENT_LIMIT = 2000
SOURCE_LIMIT = 10


class ChatMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str
    source_ids: list[int] = Field(default_factory=list, max_length=SOURCE_LIMIT)


def recent_history(history: Sequence[ChatMessage]) -> list[ChatMessage]:
    return [
        ChatMessage(
            role=message.role,
            content=message.content.strip()[:HISTORY_CONTENT_LIMIT],
            source_ids=message.source_ids if message.role == "assistant" else [],
        )
        for message in history[-HISTORY_LIMIT:]
        if message.content.strip()
    ]


def format_history(history: Sequence[ChatMessage]) -> str:
    return json.dumps([message.model_dump() for message in history], ensure_ascii=False)
