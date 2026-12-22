"""Regression tests for publishing restaurant updates to search and active chats."""

from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import time
from uuid import uuid4

from fastapi.testclient import TestClient
import numpy as np
import psycopg
from psycopg import sql
import pytest

from app.main import app
from app.services import search_service
from scripts import build_vector_db
from src.embeddings.vector_store import POSTGRES_INDEX_FILENAME, VectorStore
from src.search_engine import SearchEngine
from src.utils.data_loader import DataLoader


class TestEmbeddingModel:
    __test__ = False
    model_name = "test-model"
    passage_prefix = "passage: "

    def __init__(self):
        self.encoded_batches = []

    def get_dimension(self):
        return 2

    def encode_passages(self, texts, **kwargs):
        self.encoded_batches.append(texts)
        return np.stack([self.encode_query(text) for text in texts])

    def encode_query(self, text, **kwargs):
        if "jade" in text.lower():
            return np.array([0.0, 1.0], dtype=np.float32)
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
    monkeypatch.setattr("src.search_engine.EmbeddingModel", TestEmbeddingModel)
    monkeypatch.setattr(build_vector_db, "EmbeddingModel", TestEmbeddingModel)

    restaurant = {
        "id": 707, "name": "Amber Noodle House", "category": "Restaurant",
        "sub_category": ["Noodle Soup"], "address": "Street 240, Daun Penh",
    }
    rows = [restaurant]
    monkeypatch.setattr(DataLoader, "_load_postgres", lambda self: deepcopy(rows))
    build_vector_db.build_vector_database()
    assert (tmp_path / POSTGRES_INDEX_FILENAME).is_file()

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


def test_faiss_updates_only_changed_passages_and_reuses_vectors_after_restart(tmp_path):
    model = TestEmbeddingModel()
    before = VectorStore.for_corpus({1: "Amber", 2: "Amber", 3: "Lotus"}, model, tmp_path, save=True)
    assert model.encoded_batches == [["Amber", "Amber", "Lotus"]]
    with pytest.raises(ValueError, match="unique"):
        before.add(np.array([[1.0, 0.0]], dtype=np.float32), [2])

    corpus = {2: "Jade", 3: "Lotus", 4: "New restaurant"}
    updated = VectorStore.for_corpus(corpus, model, tmp_path, previous=before, save=True)
    assert model.encoded_batches[-1] == ["Jade", "New restaurant"]
    assert before.total_vectors == 3
    assert before.idx_to_doc_id == [1, 2, 3]
    assert before.index.reconstruct(before.doc_id_to_idx[2]).tolist() == [1.0, 0.0]
    assert set(updated.doc_id_to_idx) == {2, 3, 4}
    assert updated.total_vectors == 3
    assert updated.search(model.encode_query("Jade"), top_k=1) == [(2, 1.0)]

    restarted_model = TestEmbeddingModel()
    restarted = VectorStore.for_corpus(corpus, restarted_model, tmp_path, save=True)
    assert restarted_model.encoded_batches == []
    assert restarted.search(model.encode_query("Jade"), top_k=1) == [(2, 1.0)]

    # Apply changes made while the process was offline, then delete all remaining rows.
    reconciled = VectorStore.for_corpus({2: "Jade Garden", 3: "Lotus"}, restarted_model, tmp_path, save=True)
    assert restarted_model.encoded_batches == [["Jade Garden"]]
    assert set(reconciled.doc_id_to_idx) == {2, 3}
    empty = VectorStore.for_corpus({}, restarted_model, tmp_path, previous=reconciled, save=True)
    assert empty.total_vectors == 0
    assert restarted_model.encoded_batches == [["Jade Garden"]]
    assert VectorStore.for_corpus({}, restarted_model, tmp_path, save=True).total_vectors == 0


def test_prebuilt_postgres_index_is_migrated_without_reembedding(tmp_path):
    model = TestEmbeddingModel()
    corpus = {17: "Jade Noodle House"}
    fingerprint = hashlib.sha256(json.dumps(
        [model.model_name, model.passage_prefix, list(corpus.items())], ensure_ascii=False,
    ).encode("utf-8")).hexdigest()
    legacy = VectorStore(dimension=model.get_dimension())
    legacy.add(np.array([[0.0, 1.0]], dtype=np.float32), [17])
    legacy.save(tmp_path / f"faiss-{fingerprint}.bin", tmp_path / "legacy_metadata.json")

    store = VectorStore.for_corpus(corpus, model, tmp_path, save=True)

    assert model.encoded_batches == []
    assert store.search(model.encode_query("Jade")) == [(17, 1.0)]
    assert (tmp_path / POSTGRES_INDEX_FILENAME).is_file()


def test_postgres_vector_sync_recovers_without_further_database_changes(monkeypatch, tmp_path):
    monkeypatch.setenv("DATABASE_URL", "postgresql://dev/fixture")
    monkeypatch.setenv("LLM_PROVIDER", "mock")
    monkeypatch.setattr("src.search_engine.EmbeddingModel", TestEmbeddingModel)
    rows = [{"id": 10, "name": "Amber", "category": "Restaurant"}]
    monkeypatch.setattr(DataLoader, "_load_postgres", lambda self: deepcopy(rows))
    before = SearchEngine(vector_dir=tmp_path)

    rows[0]["phone"] = "5550100"
    metadata_update = before.refreshed()
    assert metadata_update.get_restaurant(10)["phone"] == "5550100"
    assert metadata_update.vector_store is before.vector_store
    assert metadata_update.bm25_retriever is before.bm25_retriever

    rows[0]["name"] = "Jade"

    def fail_to_save(self, path):
        raise OSError("temporary disk failure")

    with monkeypatch.context() as failure:
        failure.setattr(VectorStore, "_write_corpus_index", fail_to_save)
        fallback = metadata_update.refreshed()
        assert fallback.vector_store is None
        assert fallback.rag_pipeline.retrieval_name == "BM25"
        assert fallback.search("jade")[0]["name"] == "Jade"
        assert fallback.search("amber") == []
        assert before.search("amber", algorithm="vector")[0]["name"] == "Amber"
        assert fallback.refreshed() is fallback

    recovered = fallback.refreshed()
    assert recovered.rag_pipeline.retrieval_name == "Hybrid RRF"
    assert recovered.search("jade", algorithm="vector")[0]["name"] == "Jade"
    assert recovered.vector_store.total_vectors == 1


@pytest.fixture
def sql_restaurants(monkeypatch, tmp_path):
    dsn = os.getenv("KLEAN_TEST_POSTGRES_DSN")
    if not dsn:
        pytest.skip("Set KLEAN_TEST_POSTGRES_DSN to a disposable PostgreSQL database")
    schema = f"klean_test_{uuid4().hex}"
    table = sql.Identifier(schema, "restaurants")
    migration = Path(__file__).resolve().parents[1] / "db/migrations/V1__create_restaurants.sql"
    monkeypatch.setenv("DATABASE_URL", dsn)
    monkeypatch.setenv("RESTAURANT_RELATION", f"{schema}.restaurants")
    monkeypatch.setenv("RESTAURANT_REFRESH_SECONDS", "0.05")
    monkeypatch.setenv("POSTGRES_VECTOR_DIR", str(tmp_path))
    monkeypatch.setenv("LLM_PROVIDER", "mock")
    monkeypatch.setattr(search_service, "_search_engine_instance", None)

    with psycopg.connect(dsn, autocommit=True) as connection:
        connection.execute(sql.SQL("CREATE SCHEMA {}").format(sql.Identifier(schema)))
        try:
            connection.execute(migration.read_text().replace("public.restaurants", table.as_string(connection)))
            yield connection, table
        finally:
            connection.execute(sql.SQL("DROP TABLE IF EXISTS {}").format(table))
            connection.execute(sql.SQL("DROP SCHEMA {}").format(sql.Identifier(schema)))


def test_live_sql_insert_update_and_delete_are_searchable(sql_restaurants):
    connection, table = sql_restaurants
    with TestClient(app) as client:
        restaurant_id, = connection.execute(sql.SQL(
            "INSERT INTO {} (name, category, address) VALUES (%s, %s, %s) RETURNING id"
        ).format(table), ("Amber Noodle House", "Restaurant", "Street 240")).fetchone()

        def search_results(client, query, algorithm="hybrid"):
            response = client.get(f"/api/v1/search?q={query}&algorithm={algorithm}")
            assert response.status_code == 200, response.text
            return response.json()["results"]

        def found(response):
            return response.status_code == 200 and any(row["id"] == restaurant_id for row in response.json()["results"])

        wait_for_results(client, "/api/v1/search?q=amber&algorithm=bm25", found)
        assert search_results(client, "amber", "vector")[0]["id"] == restaurant_id
        assert search_results(client, "amber")[0]["id"] == restaurant_id

        connection.execute(sql.SQL("UPDATE {} SET name = %s, address = %s WHERE id = %s").format(table),
                           ("Jade Noodle House", "Street 178", restaurant_id))
        wait_for_results(client, "/api/v1/search?q=jade&algorithm=bm25", found)
        assert search_results(client, "amber", "bm25") == []
        vectors = search_results(client, "jade", "vector")
        assert [(row["id"], row["name"], row["address"]) for row in vectors] == [
            (restaurant_id, "Jade Noodle House", "Street 178"),
        ]

        connection.execute(sql.SQL("DELETE FROM {} WHERE id = %s").format(table), (restaurant_id,))
        wait_for_results(client, f"/api/v1/restaurants/{restaurant_id}", lambda res: res.status_code == 404)
        assert search_results(client, "jade", "vector") == []
        assert search_results(client, "jade") == []


def test_restaurant_insert_ui_is_opt_in(monkeypatch):
    monkeypatch.delenv("RESTAURANT_TEST_WRITE_DATABASE_URL", raising=False)
    monkeypatch.delenv("RESTAURANT_TEST_TOKEN", raising=False)
    client = TestClient(app)
    assert 'href="/ui/restaurant-test"' in client.get("/ui").text
    assert 'id="restaurant-form"' in client.get("/ui/restaurant-test").text
    path = "/api/v1/test/restaurants"
    data = {"name": "Jade Noodle Test", "category": "Restaurant"}
    assert client.post(path, json=data).status_code == 404

    monkeypatch.setenv("RESTAURANT_TEST_WRITE_DATABASE_URL", "postgresql://dev/fixture")
    monkeypatch.setenv("RESTAURANT_TEST_TOKEN", "test-only-token")
    assert client.post(path, json=data).status_code == 401
    assert client.post(path, json=data, headers={"Authorization": "Bearer wrong-token"}).status_code == 401


def test_restaurant_insert_ui_api_commits_and_indexes_row(sql_restaurants, monkeypatch):
    connection, table = sql_restaurants
    monkeypatch.setenv("RESTAURANT_TEST_WRITE_DATABASE_URL", os.environ["KLEAN_TEST_POSTGRES_DSN"])
    monkeypatch.setenv("RESTAURANT_TEST_TOKEN", "test-only-token")
    monkeypatch.setattr("src.search_engine.EmbeddingModel", TestEmbeddingModel)
    with TestClient(app) as client:
        response = client.post(
            "/api/v1/test/restaurants",
            headers={"Authorization": "Bearer test-only-token"},
            json={"name": " Jade's Noodle Test ", "category": "Restaurant", "sub_category": ["Khmer"],
                  "address": "Street 240, Daun Penh"},
        )
        assert response.status_code == 201, response.text
        restaurant_id = response.json()["id"]
        row = connection.execute(sql.SQL(
            "SELECT name, category, sub_category, address FROM {} WHERE id = %s"
        ).format(table), (restaurant_id,)).fetchone()
        assert row == ("Jade's Noodle Test", "Restaurant", ["Khmer"], "Street 240, Daun Penh")
        wait_for_results(client, f"/api/v1/restaurants/{restaurant_id}", lambda result: result.status_code == 200)
        for algorithm in ("bm25", "hybrid", "vector"):
            search = client.get("/api/v1/search", params={"q": row[0], "algorithm": algorithm})
            assert search.status_code == 200, search.text
            assert [result["id"] for result in search.json()["results"]] == [restaurant_id]


def test_invalid_postgres_configuration_does_not_fall_back_to_a_file(monkeypatch):
    monkeypatch.setenv("DATABASE_URL", "")
    with pytest.raises(ValueError, match="DATABASE_URL is empty"):
        SearchEngine()
    with pytest.raises(ValueError, match="DATABASE_URL is empty"):
        build_vector_db.build_vector_database()
