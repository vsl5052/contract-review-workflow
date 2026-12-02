from __future__ import annotations

import hashlib
import math
import re
from collections.abc import Sequence
from typing import Any

import chromadb
from llama_index.core import StorageContext, VectorStoreIndex
from llama_index.core.base.embeddings.base import BaseEmbedding
from llama_index.core.retrievers import BaseRetriever
from llama_index.core.schema import NodeWithScore, QueryBundle, TextNode
from llama_index.vector_stores.chroma import ChromaVectorStore
from pydantic import Field
from rank_bm25 import BM25Okapi

from contract_review.schemas import PolicyCitation

_LEXICAL_TOKEN_RE = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*|[a-z0-9]+")


def _tokenize(text: str) -> list[str]:
    lowered = text.lower()
    raw = _LEXICAL_TOKEN_RE.findall(lowered)
    tokens: list[str] = []
    for tok in raw:
        tokens.append(tok)
        if "-" in tok:
            tokens.extend(part for part in tok.split("-") if part)
    return tokens


class LocalHashEmbedding(BaseEmbedding):
    """Deterministic feature-hashing embedding for offline indexing without API calls."""

    embed_dim: int = Field(default=256, ge=64)

    def _embed(self, text: str) -> list[float]:
        vec = [0.0] * self.embed_dim
        words = _tokenize(text)
        grams = list(words) + [f"{words[i]}_{words[i + 1]}" for i in range(len(words) - 1)]
        if not grams:
            return vec

        for gram in grams:
            digest = hashlib.sha256(gram.encode("utf-8")).digest()
            bucket = int.from_bytes(digest[:4], "big") % self.embed_dim
            sign = 1.0 if (digest[4] & 1) == 0 else -1.0
            vec[bucket] += sign

        norm = math.sqrt(sum(v * v for v in vec))
        if norm > 0.0:
            vec = [v / norm for v in vec]
        return vec

    def _get_query_embedding(self, query: str) -> list[float]:
        return self._embed(query)

    async def _aget_query_embedding(self, query: str) -> list[float]:
        return self._embed(query)

    def _get_text_embedding(self, text: str) -> list[float]:
        return self._embed(text)

    def _get_text_embeddings(self, texts: list[str]) -> list[list[float]]:
        return [self._embed(text) for text in texts]


class BM25NodeRetriever(BaseRetriever):
    """Lexical retriever over LlamaIndex TextNodes using BM25Okapi."""

    def __init__(self, nodes: Sequence[TextNode], similarity_top_k: int = 5) -> None:
        super().__init__()
        self._nodes = list(nodes)
        self._top_k = similarity_top_k
        corpus = [
            _tokenize(f"{node.metadata.get('policy_id', '')} {node.metadata.get('section', '')} {node.get_content()}")
            for node in self._nodes
        ]
        self._bm25 = BM25Okapi(corpus) if corpus else None

    def _retrieve(self, query_bundle: QueryBundle) -> list[NodeWithScore]:
        if not self._nodes or self._bm25 is None:
            return []
        query_tokens = _tokenize(query_bundle.query_str)
        if not query_tokens:
            return []

        scores = self._bm25.get_scores(query_tokens)
        ranked = sorted(
            zip(self._nodes, scores, strict=True),
            key=lambda pair: float(pair[1]),
            reverse=True,
        )
        return [
            NodeWithScore(node=node, score=float(score))
            for node, score in ranked[: self._top_k]
            if float(score) > 0.0
        ]


class HybridPolicyRetriever:
    """Combines BM25 lexical matching with ChromaDB dense vector retrieval via RRF."""

    def __init__(
        self,
        collection_name: str = "policy_playbook",
        persist_dir: str | None = None,
        in_memory: bool = False,
        embed_model: BaseEmbedding | None = None,
    ) -> None:
        self.collection_name = collection_name
        self.persist_dir = persist_dir
        self.in_memory = in_memory
        self.embed_model = embed_model or LocalHashEmbedding()

        if in_memory:
            self._client: Any = chromadb.EphemeralClient()
        else:
            target = persist_dir or "./data/chroma"
            self._client = chromadb.PersistentClient(path=target)

        self._collection = self._client.get_or_create_collection(name=self.collection_name)
        self._vector_store = ChromaVectorStore(chroma_collection=self._collection)
        self._nodes: list[TextNode] = []
        self._bm25_retriever: BM25NodeRetriever | None = None
        self._vector_index: VectorStoreIndex | None = None
        self._hydrate_from_collection()

    def _hydrate_from_collection(self) -> None:
        existing_count = self._collection.count()
        if existing_count <= 0:
            return
        snapshot = self._collection.get(include=["documents", "metadatas"])
        docs = snapshot.get("documents") or []
        metas = snapshot.get("metadatas") or []
        ids = snapshot.get("ids") or []
        hydrated: list[TextNode] = []
        for idx, text in enumerate(docs):
            if not text:
                continue
            meta = dict(metas[idx]) if idx < len(metas) and metas[idx] else {}
            node_id = str(ids[idx]) if idx < len(ids) else f"node-{idx}"
            hydrated.append(TextNode(id_=node_id, text=text, metadata=meta))
        self._nodes = hydrated
        self._bm25_retriever = BM25NodeRetriever(self._nodes)
        self._vector_index = VectorStoreIndex.from_vector_store(
            self._vector_store,
            embed_model=self.embed_model,
        )

    def index_nodes(self, nodes: Sequence[TextNode]) -> int:
        node_list = list(nodes)
        # Replace collection contents atomically so re-ingestion stays idempotent.
        try:
            self._client.delete_collection(name=self.collection_name)
        except Exception:
            pass
        self._collection = self._client.get_or_create_collection(name=self.collection_name)
        self._vector_store = ChromaVectorStore(chroma_collection=self._collection)
        storage_ctx = StorageContext.from_defaults(vector_store=self._vector_store)
        self._vector_index = VectorStoreIndex(
            nodes=node_list,
            storage_context=storage_ctx,
            embed_model=self.embed_model,
        )
        self._nodes = node_list
        self._bm25_retriever = BM25NodeRetriever(self._nodes)
        return len(node_list)

    @property
    def indexed_count(self) -> int:
        return len(self._nodes)

    def retrieve(self, query: str, top_k: int = 3) -> list[PolicyCitation]:
        if not self._nodes or self._bm25_retriever is None or self._vector_index is None:
            return []

        candidate_k = max(top_k * 3, 6)
        bundle = QueryBundle(query_str=query)
        bm25_hits = BM25NodeRetriever(self._nodes, similarity_top_k=candidate_k)._retrieve(bundle)
        vector_retriever = self._vector_index.as_retriever(similarity_top_k=min(candidate_k, len(self._nodes)))
        vector_hits = vector_retriever.retrieve(bundle)

        # Combine lexical BM25 (0.45) and dense vector (0.55) via Reciprocal Rank Fusion so exact
        # policy IDs (e.g. POL-LIAB-02) and numeric day/year caps still rank accurately.
        rrf_k = 60.0
        bm25_weight = 0.45
        vec_weight = 0.55
        fused_scores: dict[str, float] = {}
        nodes_by_key: dict[str, TextNode] = {}

        for rank, hit in enumerate(bm25_hits, start=1):
            key = _node_key(hit.node)
            nodes_by_key[key] = hit.node  # type: ignore[assignment]
            fused_scores[key] = fused_scores.get(key, 0.0) + bm25_weight / (rrf_k + rank)

        for rank, hit in enumerate(vector_hits, start=1):
            key = _node_key(hit.node)
            nodes_by_key[key] = hit.node  # type: ignore[assignment]
            fused_scores[key] = fused_scores.get(key, 0.0) + vec_weight / (rrf_k + rank)

        max_possible = (bm25_weight + vec_weight) / (rrf_k + 1.0)
        ordered = sorted(fused_scores.items(), key=lambda kv: kv[1], reverse=True)[:top_k]

        citations: list[PolicyCitation] = []
        for key, raw_score in ordered:
            node = nodes_by_key[key]
            text = node.get_content().strip()
            excerpt = text[:280] + ("..." if len(text) > 280 else "")
            normalized = min(1.0, round(raw_score / max_possible, 4))
            citations.append(
                PolicyCitation(
                    policy_id=str(node.metadata.get("policy_id", "GENERAL")),
                    section=str(node.metadata.get("section", "Playbook")),
                    excerpt=excerpt,
                    relevance_score=normalized,
                )
            )
        return citations


def _node_key(node: Any) -> str:
    section = str(node.metadata.get("section", ""))
    chunk_idx = str(node.metadata.get("chunk_index", ""))
    content = node.get_content() if hasattr(node, "get_content") else str(getattr(node, "text", ""))
    return hashlib.sha1(f"{section}:{chunk_idx}:{content}".encode()).hexdigest()[:16]
