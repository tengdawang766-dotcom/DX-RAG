from __future__ import annotations

from functools import lru_cache
from typing import Dict, List, Optional, Tuple

import chromadb
from chromadb.config import Settings as ChromaSettings

from app.core.config import get_settings


@lru_cache(maxsize=1)
def _get_chroma_client() -> chromadb.ClientAPI:
    """全局唯一的 ChromaDB 客户端，避免不同配置冲突。"""
    settings = get_settings()
    return chromadb.PersistentClient(
        path=str(settings.chroma_persist_dir),
        settings=ChromaSettings(anonymized_telemetry=False),
    )


class VectorStore:
    """封装 ChromaDB，统一处理知识库集合的增删改查。"""

    def __init__(self, collection_name: Optional[str] = None):
        settings = get_settings()
        self.collection_name = collection_name or settings.chroma_collection
        self.client = _get_chroma_client()
        self._collection = self.client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    def add_texts(
        self,
        texts: List[str],
        embeddings: List[List[float]],
        file_name: str,
    ) -> None:
        if not texts:
            return

        ids = [f"{file_name}-{idx}" for idx in range(len(texts))]
        metadatas = [
            {"file_name": file_name, "chunk_index": idx, "collection": self.collection_name}
            for idx in range(len(texts))
        ]
        self._collection.upsert(
            ids=ids,
            documents=texts,
            embeddings=embeddings,
            metadatas=metadatas,
        )

    def search(self, query_vector: List[float], top_k: int = 5) -> List[Tuple[str, str, float]]:
        results = self._collection.query(
            query_embeddings=[query_vector],
            n_results=top_k,
            include=["documents", "metadatas", "distances"],
        )
        documents = results.get("documents", [[]])[0]
        metadatas = results.get("metadatas", [[]])[0]
        distances = results.get("distances", [[]])[0]

        rows: List[Tuple[str, str, float]] = []
        for doc, metadata, distance in zip(documents, metadatas, distances):
            rows.append((metadata.get("file_name", ""), doc, float(distance)))
        return rows

    def delete_file(self, file_name: str) -> None:
        self._collection.delete(where={"file_name": file_name})

    def get_files(self) -> List[Dict[str, object]]:
        data = self._collection.get(include=["metadatas"])
        stats: Dict[str, int] = {}
        for metadata in data.get("metadatas", []):
            file_name = metadata.get("file_name", "")
            if file_name:
                stats[file_name] = stats.get(file_name, 0) + 1
        return [{"file_name": name, "chunks": count} for name, count in sorted(stats.items())]

    def preview_file(self, file_name: str, limit: int = 5) -> List[str]:
        data = self._collection.get(
            where={"file_name": file_name},
            include=["documents", "metadatas"],
        )
        pairs = zip(data.get("documents", []), data.get("metadatas", []))
        ordered = sorted(pairs, key=lambda item: item[1].get("chunk_index", 0))
        return [doc for doc, _ in ordered[:limit]]


@lru_cache(maxsize=32)
def get_vector_store(collection_name: Optional[str] = None) -> VectorStore:
    return VectorStore(collection_name)


def list_collections() -> List[str]:
    client = _get_chroma_client()
    return sorted(collection.name for collection in client.list_collections())


def create_collection(name: str) -> None:
    client = _get_chroma_client()
    client.get_or_create_collection(name=name, metadata={"hnsw:space": "cosine"})
    get_vector_store.cache_clear()


def delete_collection(name: str) -> None:
    client = _get_chroma_client()
    client.delete_collection(name)
    get_vector_store.cache_clear()


def rename_collection(old_name: str, new_name: str) -> None:
    client = _get_chroma_client()
    old = client.get_collection(old_name)
    data = old.get(include=["documents", "embeddings", "metadatas"])
    new = client.get_or_create_collection(new_name, metadata={"hnsw:space": "cosine"})
    if data.get("ids"):
        new.upsert(
            ids=data["ids"],
            documents=data.get("documents"),
            embeddings=data.get("embeddings"),
            metadatas=data.get("metadatas"),
        )
    client.delete_collection(old_name)
    get_vector_store.cache_clear()
