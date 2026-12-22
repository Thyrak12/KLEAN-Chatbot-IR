"""FAISS Vector Store wrapper for KLEAN Chatbot.

Manages FAISS inner-product index for normalized cosine similarity search,
vector insertions, top-k retrievals, and ID mappings.
"""

import hashlib
import json
import logging
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import TYPE_CHECKING, Dict, List, Optional, Set, Tuple, Union
from zipfile import BadZipFile, ZipFile

import numpy as np

try:
    import faiss
except (ImportError, OSError):
    faiss = None

if TYPE_CHECKING:
    from src.embeddings.embedding_model import EmbeddingModel

logger = logging.getLogger(__name__)

DEFAULT_INDEX_PATH = Path(__file__).resolve().parent.parent.parent / "vector_db" / "faiss_index.bin"
DEFAULT_METADATA_PATH = Path(__file__).resolve().parent.parent.parent / "vector_db" / "index_metadata.json"
POSTGRES_INDEX_FILENAME = "faiss-corpus.zip"


def postgres_vector_dir() -> Path:
    return Path(os.getenv("POSTGRES_VECTOR_DIR") or DEFAULT_INDEX_PATH.parent / "postgres")


class VectorStore:
    """FAISS-based vector database supporting cosine similarity via inner-product."""

    def __init__(self, dimension: int = 384):
        """Initialize VectorStore.

        Args:
            dimension: Dimensionality of vectors (default 384 for multilingual-e5-small).
        """
        if faiss is None:
            raise RuntimeError("FAISS is unavailable")
        self.dimension = dimension
        # faiss.IndexFlatIP computes inner products. When vectors are L2-normalized,
        # inner product is mathematically identical to cosine similarity!
        self.index: faiss.IndexFlatIP = faiss.IndexFlatIP(self.dimension)
        # Position in FAISS (0..N-1) -> Restaurant doc_id
        self.idx_to_doc_id: List[int] = []
        # Restaurant doc_id -> Position in FAISS
        self.doc_id_to_idx: Dict[int, int] = {}
        self._model_key: Optional[Tuple[str, str, int]] = None
        self._passage_hashes: Dict[int, str] = {}

    def add(self, vectors: np.ndarray, doc_ids: List[int]) -> None:
        """Insert normalized vectors and their corresponding restaurant doc_ids into FAISS.

        Args:
            vectors: np.ndarray of shape (N, dimension) of float32.
            doc_ids: List of integer restaurant IDs of length N.
        """
        if len(vectors) != len(doc_ids):
            raise ValueError(
                f"Mismatch: got {len(vectors)} vectors but {len(doc_ids)} doc_ids."
            )
        unique_ids = set(doc_ids)
        if len(unique_ids) != len(doc_ids) or unique_ids.intersection(self.doc_id_to_idx):
            raise ValueError("FAISS restaurant IDs must be unique")

        if vectors.dtype != np.float32:
            vectors = vectors.astype(np.float32)

        start_idx = self.index.ntotal
        self.index.add(vectors)

        for offset, doc_id in enumerate(doc_ids):
            pos = start_idx + offset
            self.idx_to_doc_id.append(doc_id)
            self.doc_id_to_idx[doc_id] = pos

        logger.info(
            "Added %d vectors to FAISS index. Total indexed: %d",
            len(vectors),
            self.index.ntotal,
        )

    def search(
        self, query_vector: np.ndarray, top_k: int = 10
    ) -> List[Tuple[int, float]]:
        """Search FAISS index for most similar vectors to query.

        Args:
            query_vector: 1D (dimension,) or 2D (1, dimension) float32 query vector.
            top_k: Number of nearest neighbors to return.

        Returns:
            List of (doc_id, cosine_similarity_score) sorted descending by score.
        """
        if self.index.ntotal == 0:
            return []

        if query_vector.ndim == 1:
            query_vector = np.expand_dims(query_vector, axis=0)

        if query_vector.dtype != np.float32:
            query_vector = query_vector.astype(np.float32)

        k = min(top_k, self.index.ntotal)
        scores, indices = self.index.search(query_vector, k)

        results: List[Tuple[int, float]] = []
        for pos, score in zip(indices[0], scores[0]):
            if pos != -1 and pos < len(self.idx_to_doc_id):
                doc_id = self.idx_to_doc_id[pos]
                results.append((doc_id, float(score)))

        return results

    @property
    def total_vectors(self) -> int:
        """Total vectors stored in index."""
        return self.index.ntotal

    @classmethod
    def for_corpus(
        cls,
        corpus: Dict[int, str],
        model: "EmbeddingModel",
        directory: Path,
        *,
        previous: Optional["VectorStore"] = None,
        save: bool = False,
        force: bool = False,
    ) -> "VectorStore":
        """Synchronize a copy of the last indexed corpus with the current passages."""
        if faiss is None:
            raise RuntimeError("FAISS is unavailable")
        model_key = (model.model_name, model.passage_prefix, model.get_dimension())
        passage_hashes = {
            doc_id: hashlib.sha256(passage.encode("utf-8")).hexdigest()
            for doc_id, passage in corpus.items()
        }
        path = directory / POSTGRES_INDEX_FILENAME
        base = None
        if not force:
            if previous is not None and previous._model_key == model_key:
                base = previous
            else:
                base = cls._read_corpus_index(path, model_key)
        if base is not None and base._passage_hashes == passage_hashes:
            return base

        store = None
        if base is None and not force:
            store = cls._read_legacy_corpus_index(corpus, model_key, directory)
        if store is None:
            old_hashes = base._passage_hashes if base is not None else {}
            changed_ids = sorted(
                doc_id for doc_id, fingerprint in passage_hashes.items()
                if old_hashes.get(doc_id) != fingerprint
            )
            removed_ids = old_hashes.keys() - corpus.keys()
            if base is not None:
                store = base._clone_without(removed_ids.union(changed_ids))
            else:
                store = cls(dimension=model_key[2])
            if changed_ids:
                vectors = model.encode_passages([corpus[doc_id] for doc_id in changed_ids])
                store.add(vectors, changed_ids)
            logger.info(
                "Synchronized FAISS with %d new or changed passages and %d deletions.",
                len(changed_ids), len(removed_ids),
            )

        store._model_key = model_key
        store._passage_hashes = passage_hashes
        if save:
            store._write_corpus_index(path)
        return store

    def _clone_without(self, doc_ids: Set[int]) -> "VectorStore":
        """Remove obsolete positions on a private copy while requests use the original."""
        store = VectorStore(dimension=self.dimension)
        store.index = faiss.clone_index(self.index)
        positions = [self.doc_id_to_idx[doc_id] for doc_id in doc_ids if doc_id in self.doc_id_to_idx]
        if positions:
            removed = store.index.remove_ids(np.asarray(positions, dtype=np.int64))
            if removed != len(positions):
                raise RuntimeError("FAISS did not remove all superseded restaurant vectors")
        # IndexFlatIP compacts the remaining vectors in their original order.
        store._set_doc_ids([doc_id for doc_id in self.idx_to_doc_id if doc_id not in doc_ids])
        return store

    def _set_doc_ids(self, doc_ids: List[int]) -> None:
        self.idx_to_doc_id = doc_ids
        self.doc_id_to_idx = {doc_id: pos for pos, doc_id in enumerate(doc_ids)}

    @classmethod
    def _from_corpus_index(cls, index, ids: List[int], dimension: int) -> "VectorStore":
        if (
            not isinstance(index, faiss.IndexFlat)
            or index.d != dimension
            or index.ntotal != len(ids)
            or index.metric_type != faiss.METRIC_INNER_PRODUCT
            or len(set(ids)) != len(ids)
        ):
            raise ValueError("FAISS index does not match restaurant IDs, dimension, or metric")
        store = cls(dimension=dimension)
        store.index = index
        store._set_doc_ids(ids)
        return store

    @classmethod
    def _read_corpus_index(
        cls, path: Path, model_key: Tuple[str, str, int],
    ) -> Optional["VectorStore"]:
        try:
            with ZipFile(path) as archive:
                metadata = json.loads(archive.read("index_metadata.json"))
                if metadata["model"] != list(model_key):
                    return None
                documents = metadata["documents"]
                ids = [doc_id for doc_id, _ in documents]
                passage_hashes = dict(documents)
                if not all(type(doc_id) is int and isinstance(passage_hashes[doc_id], str) for doc_id in ids):
                    raise ValueError("Invalid FAISS passage metadata")
                data = np.frombuffer(archive.read("faiss_index.bin"), dtype=np.uint8)
                index = faiss.deserialize_index(data)
            store = cls._from_corpus_index(index, ids, model_key[2])
        except FileNotFoundError:
            return None
        except (BadZipFile, KeyError, OSError, RuntimeError, TypeError, ValueError) as exc:
            logger.warning("Rebuilding unreadable FAISS corpus index %s: %s", path, exc)
            return None
        store._model_key = model_key
        store._passage_hashes = passage_hashes
        logger.info("Loaded FAISS index for %d restaurant documents from %s", len(ids), path)
        return store

    @classmethod
    def _read_legacy_corpus_index(
        cls, corpus: Dict[int, str], model_key: Tuple[str, str, int], directory: Path,
    ) -> Optional["VectorStore"]:
        """Import a prebuilt PostgreSQL index whose filename identifies the full corpus."""
        documents = sorted(corpus.items())
        fingerprint = hashlib.sha256(json.dumps(
            [model_key[0], model_key[1], documents], ensure_ascii=False,
        ).encode("utf-8")).hexdigest()
        path = directory / f"faiss-{fingerprint}.bin"
        if not path.is_file():
            return None
        try:
            store = cls._from_corpus_index(
                faiss.read_index(str(path)), [doc_id for doc_id, _ in documents], model_key[2],
            )
        except (OSError, RuntimeError, ValueError) as exc:
            logger.warning("Rebuilding unreadable FAISS corpus index %s: %s", path, exc)
            return None
        logger.info("Loaded legacy FAISS corpus index from %s", path)
        return store

    def _write_corpus_index(self, path: Path) -> None:
        """Replace the vector data and its ID mapping together, including across workers."""
        metadata = {
            "model": self._model_key,
            "documents": [(doc_id, self._passage_hashes[doc_id]) for doc_id in self.idx_to_doc_id],
        }
        path.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=path.parent, suffix=".tmp", delete=False) as temp:
            staged = Path(temp.name)
        try:
            with staged.open("wb") as output:
                with ZipFile(output, "w") as archive:
                    archive.writestr("index_metadata.json", json.dumps(metadata))
                    archive.writestr("faiss_index.bin", faiss.serialize_index(self.index).tobytes())
                output.flush()
                os.fsync(output.fileno())
            staged.replace(path)
        finally:
            staged.unlink(missing_ok=True)
        logger.info("Saved FAISS corpus index to %s", path)

    def save(
        self,
        index_path: Optional[Union[str, Path]] = None,
        metadata_path: Optional[Union[str, Path]] = None,
    ) -> None:
        """Persist FAISS index binary and metadata mapping to disk."""
        idx_p = Path(index_path) if index_path else DEFAULT_INDEX_PATH
        meta_p = Path(metadata_path) if metadata_path else DEFAULT_METADATA_PATH

        idx_p.parent.mkdir(parents=True, exist_ok=True)
        meta_p.parent.mkdir(parents=True, exist_ok=True)

        faiss.write_index(self.index, str(idx_p))

        metadata = {
            "dimension": self.dimension,
            "total_vectors": self.index.ntotal,
            "idx_to_doc_id": self.idx_to_doc_id,
        }
        with open(meta_p, "w", encoding="utf-8") as f:
            json.dump(metadata, f, indent=2)

        logger.info("Saved FAISS index to %s and metadata to %s", idx_p, meta_p)

    @classmethod
    def load(
        cls,
        index_path: Optional[Union[str, Path]] = None,
        metadata_path: Optional[Union[str, Path]] = None,
    ) -> "VectorStore":
        """Load a VectorStore from saved FAISS index and metadata files."""
        idx_p = Path(index_path) if index_path else DEFAULT_INDEX_PATH
        meta_p = Path(metadata_path) if metadata_path else DEFAULT_METADATA_PATH

        if not idx_p.exists():
            raise FileNotFoundError(f"FAISS index file not found at: {idx_p}")
        if not meta_p.exists():
            raise FileNotFoundError(f"Index metadata file not found at: {meta_p}")

        with open(meta_p, "r", encoding="utf-8") as f:
            metadata = json.load(f)

        dimension = metadata.get("dimension", 384)
        store = cls(dimension=dimension)
        store.index = faiss.read_index(str(idx_p))
        store._set_doc_ids(metadata.get("idx_to_doc_id", []))

        logger.info("Loaded VectorStore from %s with %d vectors", idx_p, store.index.ntotal)
        return store
