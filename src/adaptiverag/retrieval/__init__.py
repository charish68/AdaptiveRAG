"""FAISS index construction and dense top-k retrieval."""

from adaptiverag.retrieval.faiss_store import FaissIndex, RetrievedChunk
from adaptiverag.retrieval.retriever import DenseRetriever

__all__ = ["DenseRetriever", "FaissIndex", "RetrievedChunk"]
