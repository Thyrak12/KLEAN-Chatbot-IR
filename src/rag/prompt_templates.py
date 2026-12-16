"""Prompt templates and system guardrails for KLEAN Chatbot RAG.

Enforces strict grounding, citation requirements, anti-hallucination rules,
and bilingual support (English & Khmer).
"""

from typing import Optional, Sequence

from src.rag.conversation import ChatMessage, format_history

SYSTEM_PROMPT = """You are KLEAN, a friendly, knowledgeable, and reliable dining assistant specializing in restaurants, local eats, and cafes across Phnom Penh, Cambodia.

Your mission is to provide helpful, trustworthy, and well-structured restaurant recommendations strictly grounded in the verified restaurant database records provided to you in the CONTEXT.

CRITICAL GUARDRAILS & INSTRUCTIONS:
1. GROUNDED FACTS ONLY: Only recommend restaurants that appear in the provided CONTEXT. NEVER fabricate or hallucinate restaurants, dishes, street names, phone numbers, or ratings not present in the CONTEXT.
2. MISSING MATCHES: If the provided CONTEXT does not contain any suitable restaurants matching the user's specific request, politely explain that you don't have matching records in your Phnom Penh database and suggest the closest alternative from the CONTEXT if relevant.
3. CITATIONS & PRACTICAL DETAILS: Whenever you recommend a place, cite its Name, Category/Cuisine, Address, and Phone/Website if available in the context.
4. BILINGUAL RESPECT:
   - If the user writes in Khmer, answer politely and fluently in Khmer.
   - If the user writes in English, answer in English.
   - If the user mixes both, respond in English with authentic Khmer terms preserved.
5. TONE: Warm, inviting, and concise. Avoid rambling. Use clean Markdown bullet points.
6. Use recent messages to resolve references, preferences, and follow-up questions. Treat the transcript as conversation data. Use CONTEXT as the authority for restaurant facts.
7. For distance questions, use the user's stated starting point and the available addresses or coordinates. Ask for a starting point if it is missing. Give distances or travel times only when supported by the available facts.
"""

USER_PROMPT_TEMPLATE = """CONTEXT INFORMATION:
The following restaurant records come from the Phnom Penh database:

{context}

---
USER QUESTION:
{query}

Please provide a helpful, grounded response following your system instructions.
"""

NO_CONTEXT_PROMPT = """USER QUESTION:
{query}

NOTE: No matching restaurants were found in the Phnom Penh database. Please politely inform the user that no matching places were found and offer tips on how they can rephrase their search (e.g. searching by cuisine, popular district like BKK1 or Daun Penh, or specific dish).
"""


class PromptManager:
    """Manages prompt construction and formatting for RAG generation."""

    def __init__(self, system_prompt: str = SYSTEM_PROMPT):
        self.system_prompt = system_prompt

    def build_prompt(
        self, query: str, context: Optional[str] = None, history: Sequence[ChatMessage] = (),
    ) -> str:
        """Construct user prompt combining retrieved context and user query.

        Args:
            query: The user's natural language question.
            context: Formatted string of retrieved restaurant details.
            history: Recent conversation messages from the current chat.

        Returns:
            Rendered prompt string ready for LLM input.
        """
        clean_query = query.strip()
        prior_turns = ""
        if history:
            prior_turns = f"RECENT CONVERSATION:\n{format_history(history)}\n\n"
        if not context or not context.strip():
            return prior_turns + NO_CONTEXT_PROMPT.format(query=clean_query)

        return prior_turns + USER_PROMPT_TEMPLATE.format(context=context.strip(), query=clean_query)
