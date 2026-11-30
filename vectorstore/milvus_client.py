import os

from pymilvus import (Collection, CollectionSchema, DataType, FieldSchema,
                      connections, utility)

import config

MAX_CHUNK_CHARS = 32768


class MilvusClient:
    """Chunk store: dense vectors (HNSW, cosine) plus the analysed BM25 terms."""

    def __init__(self, collection_name: str = config.COLLECTION):
        self.collection_name = collection_name
        self.index_params = {
            "index_type": "HNSW",
            "metric_type": config.METRIC,
            "params": {"M": config.HNSW_M, "efConstruction": config.HNSW_EF_CONSTRUCTION},
        }
        connections.connect(
            alias="default",
            uri=os.getenv("MILVUS_URL"),
            user=os.getenv("MILVUS_USER"),
            password=os.getenv("MILVUS_PASSWORD"),
        )
        if not utility.has_collection(self.collection_name):
            self._create_schema()
        self.collection = Collection(self.collection_name)
        self.collection.load()

    def _create_schema(self):
        fields = [
            FieldSchema(name="chunk_id", dtype=DataType.VARCHAR, max_length=256, is_primary=True, auto_id=False),
            FieldSchema(name="file_id", dtype=DataType.VARCHAR, max_length=256),
            FieldSchema(name="file_name", dtype=DataType.VARCHAR, max_length=1024),
            FieldSchema(name="lang", dtype=DataType.VARCHAR, max_length=16),
            FieldSchema(name="chunk", dtype=DataType.VARCHAR, max_length=MAX_CHUNK_CHARS),
            FieldSchema(name="bm25_terms", dtype=DataType.VARCHAR, max_length=MAX_CHUNK_CHARS),
            FieldSchema(name="embedding", dtype=DataType.FLOAT_VECTOR, dim=config.EMBEDDING_DIM),
        ]
        schema = CollectionSchema(fields, description="Bilingual PDF chunks (v2)")
        collection = Collection(name=self.collection_name, schema=schema)
        collection.create_index(field_name="embedding", index_params=self.index_params)

    def insert(self, rows: list[dict]):
        if rows:
            self.collection.insert(rows)
            self.collection.flush()

    def has_file(self, file_id: str) -> bool:
        return bool(self.collection.query(expr=f'file_id == "{file_id}"',
                                          output_fields=["chunk_id"], limit=1))

    def dense_search(self, vector: list[float], top_k: int = config.DENSE_TOP_K) -> list[dict]:
        hits = self.collection.search(
            data=[vector],
            anns_field="embedding",
            param={"metric_type": config.METRIC, "params": {"ef": max(config.HNSW_EF_SEARCH, top_k)}},
            limit=top_k,
            output_fields=["chunk_id"],
        )[0]
        # COSINE: higher is more similar
        return [{"chunk_id": h.id, "score": float(h.distance)} for h in hits]

    def iter_all(self, fields=("chunk_id", "file_id", "file_name", "lang", "chunk", "bm25_terms")):
        it = self.collection.query_iterator(batch_size=1000, expr='chunk_id != ""',
                                            output_fields=list(fields))
        try:
            while True:
                batch = it.next()
                if not batch:
                    break
                yield from batch
        finally:
            it.close()
