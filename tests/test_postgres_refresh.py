"""Regression tests for publishing restaurant updates to search and active chats."""

from copy import deepcopy
import time

from fastapi.testclient import TestClient
import numpy as np
import pytest

from app.main import app
from app.services import search_service
from scripts import build_vector_db
from src.search_engine import SearchEngine
from src.utils.data_loader import DataLoader


class TestEmbeddingModel:
    __test__ = False
    model_name = "test-model"
    passage_prefix = "passage: "

    def get_dimension(self):
        return 2

    def encode_passages(self, texts, **kwargs):
        return np.tile(np.array([1.0, 0.0], dtype=np.float32), (len(texts), 1))

    def encode_query(self, text, **kwargs):
        return np.array([1.0, 0.0], dtype=np.float32)


def wait_for_results(client, path, predicate):
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        response = client.get(path)
        if predicate(response):
            return response
        time.sleep(0.01)
    pytest.fail(f"Timed out waiting for refreshed results at {path}")


def chat_turn(websocket, query):
    websocket.send_json({"query": query})
    sources = []
    while True:
        message = websocket.receive_json()
        assert message["type"] != "error", message
        if message["type"] == "sources":
            sources = message["data"]
        elif message["type"] == "done":
            return sources


def test_postgres_refresh_updates_search_and_open_chat(monkeypatch, tmp_path):
    monkeypatch.setenv("DATABASE_URL", "postgresql://dev/fixture")
    monkeypatch.setenv("RESTAURANT_REFRESH_SECONDS", "0.02")
    monkeypatch.setenv("POSTGRES_VECTOR_DIR", str(tmp_path))
    monkeypatch.setenv("LLM_PROVIDER", "mock")
    monkeypatch.setattr(search_service, "_search_engine_instance", None)
    monkeypatch.setattr("src.embeddings.embedding_model.EmbeddingModel", TestEmbeddingModel)
    monkeypatch.setattr(build_vector_db, "EmbeddingModel", TestEmbeddingModel)

    restaurant = {
        "id": 707, "name": "Amber Noodle House", "category": "Restaurant",
        "sub_category": ["Noodle Soup"], "address": "Street 240, Daun Penh",
    }
    rows = [restaurant]
    monkeypatch.setattr(DataLoader, "_load_postgres", lambda self: deepcopy(rows))
    build_vector_db.build_vector_database()
    assert len(list(tmp_path.glob("faiss-*.bin"))) == 1

    with TestClient(app) as client, client.websocket_connect("/ws/chat") as websocket:
        assert websocket.receive_json()["type"] == "connected"
        assert chat_turn(websocket, "Find noodle soup in Daun Penh")[0]["id"] == 707
        assert client.get("/api/v1/search?q=amber&algorithm=vector").json()["results"][0]["id"] == 707

        rows = [{**restaurant, "name": "Jade Noodle House", "address": "Street 178, Daun Penh"}]
        wait_for_results(client, "/api/v1/search?q=jade&algorithm=bm25", lambda res: res.json()["results"])
        updated = chat_turn(websocket, "What is its address?")[0]
        assert updated["name"] == "Jade Noodle House"
        assert updated["address"] == "Street 178, Daun Penh"
        assert client.get("/api/v1/search?q=amber&algorithm=bm25").json()["results"] == []

        rows = []
        wait_for_results(client, "/api/v1/restaurants/707", lambda res: res.status_code == 404)
        assert client.get("/api/v1/search?q=jade&algorithm=vector").json()["results"] == []
        assert chat_turn(websocket, "What is its address?") == []


def test_invalid_postgres_configuration_does_not_fall_back_to_a_file(monkeypatch):
    monkeypatch.setenv("DATABASE_URL", "")
    with pytest.raises(ValueError, match="DATABASE_URL is empty"):
        SearchEngine()
    with pytest.raises(ValueError, match="DATABASE_URL is empty"):
        build_vector_db.build_vector_database()
