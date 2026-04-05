"""Vector store for clip embeddings using LanceDB."""

from __future__ import annotations

from pathlib import Path

import lancedb
import numpy as np
import pyarrow as pa


class VectorStore:
    """LanceDB-backed vector store for CLIP embeddings."""

    TABLE_NAME = "clip_embeddings"

    def __init__(self, db_dir: Path, embedding_dim: int = 512):
        self.db_dir = db_dir
        self.db_dir.mkdir(parents=True, exist_ok=True)
        self.db = lancedb.connect(str(db_dir))
        self.embedding_dim = embedding_dim

    def _get_or_create_table(self):
        if self.TABLE_NAME in self.db.table_names():
            return self.db.open_table(self.TABLE_NAME)

        schema = pa.schema([
            pa.field("clip_id", pa.int64()),
            pa.field("vector", pa.list_(pa.float32(), self.embedding_dim)),
        ])
        return self.db.create_table(self.TABLE_NAME, schema=schema)

    def add_embedding(self, clip_id: int, embedding: np.ndarray) -> None:
        table = self._get_or_create_table()
        table.add([{"clip_id": clip_id, "vector": embedding.tolist()}])

    def add_embeddings_batch(
        self, clip_ids: list[int], embeddings: np.ndarray
    ) -> None:
        table = self._get_or_create_table()
        data = [
            {"clip_id": cid, "vector": emb.tolist()}
            for cid, emb in zip(clip_ids, embeddings)
        ]
        table.add(data)

    def search(self, query_vector: np.ndarray, limit: int = 10) -> list[dict]:
        """Search for similar clips. Returns list of {clip_id, score}."""
        table = self._get_or_create_table()
        results = (
            table.search(query_vector.tolist())
            .limit(limit)
            .to_list()
        )
        return [
            {"clip_id": int(r["clip_id"]), "score": float(r.get("_distance", 0.0))}
            for r in results
        ]

    def has_embedding(self, clip_id: int) -> bool:
        table = self._get_or_create_table()
        results = table.search().where(f"clip_id = {clip_id}").limit(1).to_list()
        return len(results) > 0
