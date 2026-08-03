from __future__ import annotations

from typing import Any, Callable

from .chunking import _dot
from .embeddings import _mock_embed
from .models import Document


class EmbeddingStore:
    """
    A vector store for text chunks.

    Tries to use ChromaDB if available; falls back to an in-memory store.
    The embedding_fn parameter allows injection of mock embeddings for tests.
    """

    def __init__(
        self,
        collection_name: str = "documents",
        embedding_fn: Callable[[str], list[float]] | None = None,
    ) -> None:
        self._embedding_fn = embedding_fn or _mock_embed
        self._collection_name = collection_name
        self._use_chroma = False
        self._store: list[dict[str, Any]] = []
        self._collection = None
        self._next_index = 0

    def _make_record(self, doc: Document) -> dict[str, Any]:
        metadata_copy = dict(doc.metadata) if doc.metadata else {}
        if "doc_id" not in metadata_copy:
            metadata_copy["doc_id"] = doc.metadata.get("doc_id", doc.id)

        embedding = self._embedding_fn(doc.content)
        chunk_id = f"{doc.id}_{self._next_index}"

        return {
            "id": chunk_id,
            "content": doc.content,
            "metadata": metadata_copy,
            "embedding": embedding,
        }

    def _search_records(self, query: str, records: list[dict[str, Any]], top_k: int) -> list[dict[str, Any]]:
        if not records:
            return []

        query_vector = self._embedding_fn(query)
        scored_results = []
        for rec in records:
            score = _dot(query_vector, rec["embedding"])
            scored_results.append({
                "id": rec["id"],
                "content": rec["content"],
                "metadata": rec["metadata"],
                "score": score,
            })

        scored_results.sort(key=lambda item: item["score"], reverse=True)
        return scored_results[:top_k]

    def add_documents(self, docs: list[Document]) -> None:
        if not docs:
            return

        for doc in docs:
            record = self._make_record(doc)
            self._next_index += 1
            self._store.append(record)

    def search(self, query: str, top_k: int = 5) -> list[dict[str, Any]]:
        return self._search_records(query, self._store, top_k)

    def get_collection_size(self) -> int:
        return len(self._store)

    def search_with_filter(self, query: str, top_k: int = 3, metadata_filter: dict = None) -> list[dict]:
        """
        Search with optional metadata pre-filtering.

        First filter stored chunks by metadata_filter, then run similarity search.
        """
        if not metadata_filter:
            return self.search(query, top_k=top_k)

        # Pre-filtering: chỉ giữ lại các record có metadata khớp với toàn bộ điều kiện lọc
        filtered_records = []
        for rec in self._store:
            rec_meta = rec.get("metadata", {})
            # Kiểm tra xem mọi (key, val) trong metadata_filter có khớp với rec_meta không
            match = all(rec_meta.get(k) == v for k, v in metadata_filter.items())
            if match:
                filtered_records.append(rec)

        # Chạy similarity search trên danh sách đã lọc
        return self._search_records(query, filtered_records, top_k)

    def delete_document(self, doc_id: str) -> bool:
        """
        Remove all chunks belonging to a document.

        Returns True if any chunks were removed, False otherwise.
        """
        initial_count = len(self._store)
        
        # Giữ lại các record không thuộc doc_id này
        self._store = [
            rec for rec in self._store 
            if rec.get("metadata", {}).get("doc_id") != doc_id
        ]
        
        # Nếu số lượng phần tử giảm đi -> đã xóa thành công ít nhất 1 chunk
        return len(self._store) < initial_count