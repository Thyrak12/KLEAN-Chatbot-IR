"""Unit tests for Phase 7: RAG Pipeline and LLM Integration."""

import unittest
from unittest.mock import MagicMock

from src.rag.context_builder import ContextBuilder
from src.rag.conversation import ChatMessage
from src.rag.llm_client import MockLLMClient, get_llm_client
from src.rag.prompt_templates import PromptManager
from src.rag.rag_pipeline import RAGPipeline


class TestPhase7RAGPipeline(unittest.TestCase):
    """Test suite for RAG Context Building, Prompting, and Pipeline."""

    def setUp(self):
        self.sample_records = {
            101: {
                "id": 101,
                "name": "Trattoria Roma",
                "category": "Restaurant",
                "sub_category": ["Italian", "Pizza", "Pasta"],
                "address": "Street 308, Tonle Bassac, Phnom Penh",
                "phone": "+855 23 123 456",
                "website": "https://roma.kh",
            },
            102: {
                "id": 102,
                "name": "Khmer Traditional Soup",
                "category": "Cambodian Restaurant",
                "sub_category": ["Khmer", "Soup"],
                "address": "Street 125, Daun Penh",
                "phone": None,
                "website": None,
            },
        }

    def test_context_builder_formatting(self):
        builder = ContextBuilder(records_by_id=self.sample_records)
        retrieval_results = [
            {"doc_id": 101, "score": 0.01639, "rank": 1, "bm25_rank": 1, "vector_rank": 2},
            {"doc_id": 102, "score": 0.01500, "rank": 2, "bm25_rank": 2, "vector_rank": 3},
        ]
        context = builder.build_context(retrieval_results, max_restaurants=2)

        self.assertIn("Trattoria Roma", context)
        self.assertIn("Street 308", context)
        self.assertIn("+855 23 123 456", context)
        self.assertIn("Khmer Traditional Soup", context)
        # Should exclude None fields gracefully
        self.assertNotIn("None", context)

    def test_context_builder_empty(self):
        builder = ContextBuilder(records_by_id=self.sample_records)
        context = builder.build_context([])
        self.assertEqual(context, "")

    def test_prompt_manager_with_context(self):
        pm = PromptManager()
        prompt = pm.build_prompt(
            query="romantic spot",
            context="[1] Trattoria Roma (ID: 101)",
        )
        self.assertIn("Trattoria Roma", prompt)
        self.assertIn("romantic spot", prompt)
        self.assertIn("CONTEXT INFORMATION:", prompt)

    def test_prompt_manager_no_context(self):
        pm = PromptManager()
        prompt = pm.build_prompt(query="alien cuisine", context="")
        self.assertIn("No matching restaurants were found", prompt)
        self.assertIn("alien cuisine", prompt)

    def test_mock_llm_client(self):
        client = MockLLMClient()
        prompt = "CONTEXT:\n[1] Trattoria Roma (ID: 101)\n\nUSER QUESTION: pizza?"
        answer = client.generate(prompt)
        self.assertIn("Trattoria Roma", answer)

        no_context_prompt = "No matching restaurants were found in the Phnom Penh database."
        empty_answer = client.generate(no_context_prompt)
        self.assertIn("couldn't find any restaurants", empty_answer.lower())

    def test_get_llm_client_factory(self):
        client = get_llm_client(provider="mock")
        self.assertIsInstance(client, MockLLMClient)

        # Fallback to mock when missing key
        fallback_client = get_llm_client(provider="openai", api_key="", fallback_to_mock=True)
        self.assertIsInstance(fallback_client, MockLLMClient)

    def test_rag_pipeline_end_to_end(self):
        mock_retriever = MagicMock()
        mock_retriever.search.return_value = [
            {"doc_id": 101, "score": 0.01639, "rank": 1, "bm25_rank": 1, "vector_rank": 2}
        ]

        context_builder = ContextBuilder(records_by_id=self.sample_records)
        mock_llm = MockLLMClient()

        pipeline = RAGPipeline(
            retriever=mock_retriever,
            context_builder=context_builder,
            llm_client=mock_llm,
            default_top_k=2,
            retrieval_name="TestHybrid",
        )

        res = pipeline.ask("Best italian food in town?")

        self.assertEqual(res["query"], "Best italian food in town?")
        self.assertIn("Trattoria Roma", res["answer"])
        self.assertEqual(res["num_retrieved"], 1)
        self.assertEqual(res["retrieved_restaurants"][0]["name"], "Trattoria Roma")
        self.assertEqual(res["retrieval_method"], "TestHybrid")
        self.assertGreater(res["latency_ms"], 0.0)

    def test_rag_pipeline_empty_query(self):
        mock_retriever = MagicMock()
        pipeline = RAGPipeline(retriever=mock_retriever)
        res = pipeline.ask("   ")
        self.assertEqual(res["num_retrieved"], 0)
        mock_retriever.search.assert_not_called()

    def test_direct_replies_bypass_retrieval_and_generation(self):
        retriever = MagicMock()
        llm = MagicMock(spec=MockLLMClient)
        pipeline = RAGPipeline(retriever=retriever, llm_client=llm)

        greeting = pipeline.ask("Hi bro")
        self.assertEqual(greeting["intent"], "greeting")
        self.assertEqual(greeting["answer"], "Hey bro! What would you like to eat today?")

        sources, chunks, meta = pipeline.stream_ask("Explain quantum physics")
        self.assertEqual(meta["intent"], "unrelated")
        self.assertIn("Phnom Penh", "".join(chunks))
        self.assertEqual(sources, [])
        retriever.search.assert_not_called()
        llm.generate.assert_not_called()
        llm.stream_generate.assert_not_called()

    def test_follow_up_grounds_prompt_in_prior_sources(self):
        retriever = MagicMock()
        llm = MagicMock(spec=MockLLMClient)
        llm.generate.return_value = "Where are you starting from?"
        pipeline = RAGPipeline(retriever, ContextBuilder(self.sample_records), llm)
        history = [
            ChatMessage(role="user", content="Find noodle soup in Daun Penh"),
            ChatMessage(role="assistant", content="Try Khmer Traditional Soup.", source_ids=[102, 999]),
        ]

        result = pipeline.ask("Which one is closer?", history=history)

        self.assertEqual(result["intent"], "follow_up")
        self.assertEqual(result["answer"], "Where are you starting from?")
        self.assertEqual([source["doc_id"] for source in result["retrieved_restaurants"]], [102])
        prompt = llm.generate.call_args.kwargs["prompt"]
        self.assertIn(history[0].content, prompt)
        self.assertIn(history[1].content, prompt)
        self.assertIn("Street 125, Daun Penh", result["context"])
        self.assertIn("Which one is closer?", prompt)
        retriever.search.assert_not_called()

    def test_follow_up_from_saved_history_without_source_ids(self):
        retriever = MagicMock()
        retriever.search.return_value = [{"doc_id": 102}]
        pipeline = RAGPipeline(retriever, ContextBuilder(self.sample_records), MockLLMClient())
        request = "Find noodle soup in Daun Penh"
        history = [
            ChatMessage(role="user", content=request),
            ChatMessage(role="assistant", content="Try Khmer Traditional Soup."),
        ]

        result = pipeline.ask("Which one is closer?", history=history)

        self.assertEqual(result["intent"], "follow_up")
        retriever.search.assert_called_once_with(request, top_k=3)
        self.assertIn(request, result["prompt"])


if __name__ == "__main__":
    unittest.main()
