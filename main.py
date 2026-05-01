from __future__ import annotations

import hashlib
import json
import logging
import os
import re
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from threading import Lock
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from langchain_core.documents import Document
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import FAISS
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pydantic import BaseModel, Field
from rank_bm25 import BM25Okapi

try:
    from langchain_huggingface import HuggingFaceEmbeddings
except ImportError:  # pragma: no cover - compatibility for environments pending reinstall
    from langchain_community.embeddings import HuggingFaceEmbeddings

logger = logging.getLogger("legal_intelligence")
logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO"))

ROOT_DIR = Path(__file__).resolve().parent
CACHE_DIR = ROOT_DIR / ".cache"
EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
GENERATION_MODEL_NAME = os.getenv(
    "MISTRAL_MODEL_NAME",
    "mistralai/Mistral-7B-Instruct-v0.1",
)
CLASSIFIER_RULESET_VERSION = "2026-04-21-a"
ENABLE_LOCAL_MISTRAL = os.getenv("ENABLE_LOCAL_MISTRAL", "0").lower() in {
    "1",
    "true",
    "yes",
}
DEFAULT_TOP_K = 5
RRF_K = 60
TOKEN_PATTERN = re.compile(r"[A-Za-z0-9]+(?:[-'][A-Za-z0-9]+)*")
SENTENCE_SPLIT_PATTERN = re.compile(r"(?<=[.!?])\s+|\n+")
STOPWORDS = {
    "a",
    "an",
    "and",
    "are",
    "as",
    "at",
    "be",
    "by",
    "for",
    "from",
    "in",
    "is",
    "it",
    "of",
    "on",
    "or",
    "that",
    "the",
    "this",
    "to",
    "what",
    "when",
    "where",
    "which",
    "who",
    "why",
    "with",
}

PDF_PATHS = [
    Path(
        os.getenv(
            "LEGAL_PDF_CONSTITUTION",
            r"C:\Users\admin\Downloads\constitution_of_india.pdf",
        )
    ),
    Path(
        os.getenv(
            "LEGAL_PDF_DATASET",
            r"C:\Users\admin\Downloads\Indian_Legal_Documentation_Dataset.pdf",
        )
    ),
    Path(
        os.getenv(
            "LEGAL_PDF_SECTIONS",
            r"C:\Users\admin\Downloads\legal_sections.pdf",
        )
    ),
]

SOURCE_CATEGORY_PRIORS = {
    "constitution_of_india.pdf": ("Constitutional Law", 1.75),
    "indian_legal_documentation_dataset.pdf": ("Civil Law", 0.85),
}

CATEGORY_KEYWORDS = {
    "Constitutional Law": (
        "constitutional law",
        "constitutional",
        "constitution",
        "article",
        "fundamental rights",
        "directive principles",
        "writ",
        "amendment",
        "parliament",
        "supreme court",
    ),
    "Civil Law": (
        "civil",
        "plaintiff",
        "defendant",
        "injunction",
        "damages",
        "suit",
        "jurisdiction",
        "relief",
        "procedure",
    ),
    "Criminal Law": (
        "criminal",
        "offence",
        "offense",
        "bail",
        "accused",
        "conviction",
        "punishment",
        "imprisonment",
        "police",
    ),
    "Contract Law": (
        "contract",
        "agreement",
        "consideration",
        "leave and license",
        "licence",
        "license",
        "stamp duty",
        "non-disclosure",
        "employment agreement",
    ),
    "Statutory Penalties": (
        "statutory penalty",
        "statutory penalties",
        "penalty",
        "penalties",
        "fine",
        "liable",
        "punishable",
        "statute",
        "compliance",
        "offence under",
    ),
}

CANONICAL_CATEGORIES = tuple(CATEGORY_KEYWORDS.keys())


class AskRequest(BaseModel):
    query: str = Field(..., min_length=3, max_length=4000)
    top_k: int = Field(DEFAULT_TOP_K, ge=1, le=10)


class Citation(BaseModel):
    chunk_id: str
    source_name: str
    source_path: str
    page_number: int
    case_category: str
    excerpt: str
    full_text: str
    fusion_score: float
    dense_rank: int | None
    sparse_rank: int | None
    dense_score: float | None
    sparse_score: float | None


class PredictionBar(BaseModel):
    name: str
    confidence: float
    highlight: bool = False


class AskResponse(BaseModel):
    query: str
    answer: str
    predicted_case_type: str
    predicted_confidence: float
    chart_data: list[PredictionBar]
    citations: list[Citation]
    generated_with: str


class HealthResponse(BaseModel):
    status: str
    chunks_indexed: int
    generation_mode: str
    sources_loaded: int
    startup_error: str | None = None


@dataclass
class RetrievedChunk:
    document: Document
    fusion_score: float
    query_alignment_score: float = 0.0
    dense_rank: int | None = None
    sparse_rank: int | None = None
    dense_score: float | None = None
    sparse_score: float | None = None


def tokenize(text: str) -> list[str]:
    tokens = TOKEN_PATTERN.findall(text.lower())
    return tokens if tokens else text.lower().split()


def infer_case_category(source_name: str, text: str) -> str:
    scores = {category: 0.0 for category in CANONICAL_CATEGORIES}
    normalized_source = source_name.lower()
    source_prior = SOURCE_CATEGORY_PRIORS.get(normalized_source)
    source_category = source_prior[0] if source_prior else None
    if source_prior:
        scores[source_prior[0]] += source_prior[1]

    lowered = text.lower()
    for category, keywords in CATEGORY_KEYWORDS.items():
        for keyword in keywords:
            if keyword in lowered:
                scores[category] += 1.0 if " " in keyword else 0.6

    best_category = max(scores, key=scores.get)
    if scores[best_category] > 0:
        return best_category
    return source_category or "Civil Law"


def compact_excerpt(text: str, limit: int = 360) -> str:
    normalized = " ".join(text.split())
    if len(normalized) <= limit:
        return normalized
    trimmed = normalized[:limit].rsplit(" ", 1)[0].strip()
    return f"{trimmed}..."


def extract_candidate_sentences(text: str) -> list[str]:
    normalized = " ".join(text.split())
    candidates = []
    for raw in SENTENCE_SPLIT_PATTERN.split(normalized):
        sentence = raw.strip(" -•")
        sentence = re.sub(r"^(?:\d+(?:\.\d+)*\s*)+", "", sentence).strip()
        sentence = re.sub(r"\s+\d+$", "", sentence).strip()
        if 45 <= len(sentence) <= 280:
            candidates.append(sentence)
    return candidates


def filter_query_terms(query: str) -> list[str]:
    return [token for token in tokenize(query) if len(token) > 2 and token not in STOPWORDS]


def normalized_sentence_signature(text: str) -> set[str]:
    return set(filter_query_terms(text))


def sentences_are_similar(first: str, second: str) -> bool:
    first_tokens = normalized_sentence_signature(first)
    second_tokens = normalized_sentence_signature(second)
    if not first_tokens or not second_tokens:
        return False

    intersection = len(first_tokens & second_tokens)
    overlap = intersection / min(len(first_tokens), len(second_tokens))
    jaccard = intersection / len(first_tokens | second_tokens)
    return overlap >= 0.72 or jaccard >= 0.58


def query_alignment_score(query: str, text: str) -> float:
    query_terms = filter_query_terms(query)
    if not query_terms:
        return 0.0

    lowered = text.lower()
    term_hits = sum(1 for term in query_terms if term in lowered)
    unigram_score = term_hits / len(query_terms)

    phrase_candidates = []
    if len(query_terms) >= 2:
        phrase_candidates.extend(
            " ".join(query_terms[index : index + 2])
            for index in range(len(query_terms) - 1)
        )
    if len(query_terms) >= 3:
        phrase_candidates.extend(
            " ".join(query_terms[index : index + 3])
            for index in range(len(query_terms) - 2)
        )

    phrase_hits = sum(1 for phrase in phrase_candidates if phrase in lowered)
    phrase_score = (
        phrase_hits / len(phrase_candidates) if phrase_candidates else 0.0
    )
    return round((unigram_score * 0.7) + (phrase_score * 0.3), 6)


class HybridLegalRetriever:
    def __init__(self, pdf_paths: list[Path]) -> None:
        self.pdf_paths = pdf_paths
        self.embeddings: HuggingFaceEmbeddings | None = None
        self.vector_db: FAISS | None = None
        self.chunks: list[Document] = []
        self.bm25: BM25Okapi | None = None
        self._lock = Lock()

    def build(self) -> None:
        with self._lock:
            if self.vector_db is not None and self.bm25 is not None and self.chunks:
                return

            CACHE_DIR.mkdir(exist_ok=True)
            self.embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL_NAME)

            missing_files = [str(path) for path in self.pdf_paths if not path.exists()]
            if missing_files:
                if self._cache_files_exist():
                    self._load_cache()
                    logger.warning(
                        "Source PDFs were not found; loaded FAISS and BM25 corpus from cache."
                    )
                    return
                raise FileNotFoundError(
                    "The following source PDFs were not found: "
                    + ", ".join(missing_files)
                )

            fingerprint = self._build_fingerprint()

            if self._can_load_cache(fingerprint):
                self._load_cache()
                logger.info("Loaded FAISS and BM25 corpus from cache.")
                return

            logger.info("Building retrieval index from source PDFs.")
            self._build_from_source()
            self._save_cache(fingerprint)
            logger.info("Saved FAISS and BM25 corpus to cache.")

    def _build_fingerprint(self) -> str:
        payload = {
            "embedding_model": EMBEDDING_MODEL_NAME,
            "chunk_size": 500,
            "chunk_overlap": 200,
            "classifier_ruleset_version": CLASSIFIER_RULESET_VERSION,
            "pdfs": [
                {
                    "path": str(path.resolve()),
                    "size": path.stat().st_size,
                    "mtime_ns": path.stat().st_mtime_ns,
                }
                for path in self.pdf_paths
            ],
        }
        raw = json.dumps(payload, sort_keys=True).encode("utf-8")
        return hashlib.sha256(raw).hexdigest()

    def _manifest_path(self) -> Path:
        return CACHE_DIR / "manifest.json"

    def _chunks_path(self) -> Path:
        return CACHE_DIR / "chunks.json"

    def _index_path(self) -> Path:
        return CACHE_DIR / "faiss_index"

    def _cache_files_exist(self) -> bool:
        return (
            self._manifest_path().exists()
            and self._chunks_path().exists()
            and self._index_path().exists()
        )

    def _can_load_cache(self, fingerprint: str) -> bool:
        if not self._cache_files_exist():
            return False

        manifest = json.loads(self._manifest_path().read_text(encoding="utf-8"))
        return manifest.get("fingerprint") == fingerprint

    def _build_from_source(self) -> None:
        docs: list[Document] = []
        for pdf_path in self.pdf_paths:
            loader = PyPDFLoader(str(pdf_path))
            for page_doc in loader.load():
                page_number = int(page_doc.metadata.get("page", 0)) + 1
                page_doc.metadata.update(
                    {
                        "source_path": str(pdf_path),
                        "source_name": pdf_path.name,
                        "page_number": page_number,
                    }
                )
                docs.append(page_doc)

        splitter = RecursiveCharacterTextSplitter(
            chunk_size=500,
            chunk_overlap=200,
        )
        split_chunks = splitter.split_documents(docs)

        for index, chunk in enumerate(split_chunks):
            self._refresh_chunk_metadata(chunk, index)

        self.chunks = split_chunks
        self.vector_db = FAISS.from_documents(self.chunks, self.embeddings)

        tokenized_corpus = [tokenize(chunk.page_content) or ["legal"] for chunk in self.chunks]
        self.bm25 = BM25Okapi(tokenized_corpus)

    def _save_cache(self, fingerprint: str) -> None:
        if self.vector_db is None:
            return

        self.vector_db.save_local(str(self._index_path()))

        chunk_payload = [
            {"page_content": chunk.page_content, "metadata": chunk.metadata}
            for chunk in self.chunks
        ]
        self._chunks_path().write_text(
            json.dumps(chunk_payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        self._manifest_path().write_text(
            json.dumps({"fingerprint": fingerprint}, indent=2),
            encoding="utf-8",
        )

    def _load_cache(self) -> None:
        self.vector_db = FAISS.load_local(
            str(self._index_path()),
            self.embeddings,
            allow_dangerous_deserialization=True,
        )
        chunk_payload = json.loads(self._chunks_path().read_text(encoding="utf-8"))
        self.chunks = [
            Document(page_content=item["page_content"], metadata=item["metadata"])
            for item in chunk_payload
        ]
        for index, chunk in enumerate(self.chunks):
            self._refresh_chunk_metadata(chunk, index)
        tokenized_corpus = [tokenize(chunk.page_content) or ["legal"] for chunk in self.chunks]
        self.bm25 = BM25Okapi(tokenized_corpus)

    def _refresh_chunk_metadata(self, chunk: Document, index: int) -> None:
        source_name = chunk.metadata.get("source_name", "Unknown")
        source_path = chunk.metadata.get("source_path", chunk.metadata.get("source", ""))
        page_number = int(
            chunk.metadata.get("page_number", int(chunk.metadata.get("page", 0)) + 1)
        )
        category = infer_case_category(source_name, chunk.page_content)
        chunk.metadata.update(
            {
                "chunk_id": f"{source_name}:{page_number}:{index}",
                "source_name": source_name,
                "source_path": source_path,
                "page_number": page_number,
                "case_category": category,
            }
        )

    def dense_search(self, query: str, k: int) -> list[RetrievedChunk]:
        if self.vector_db is None:
            raise RuntimeError("Vector database is not initialized.")

        results = self.vector_db.similarity_search_with_score(query, k=k)
        dense_hits: list[RetrievedChunk] = []
        for rank, (doc, distance) in enumerate(results, start=1):
            dense_hits.append(
                RetrievedChunk(
                    document=doc,
                    dense_rank=rank,
                    dense_score=round(1 / (1 + float(distance)), 6),
                    fusion_score=0.0,
                )
            )
        return dense_hits

    def sparse_search(self, query: str, k: int) -> list[RetrievedChunk]:
        if self.bm25 is None:
            raise RuntimeError("BM25 index is not initialized.")

        query_tokens = tokenize(query) or [query.lower()]
        bm25_scores = self.bm25.get_scores(query_tokens)
        ranked_indices = sorted(
            range(len(bm25_scores)),
            key=lambda index: bm25_scores[index],
            reverse=True,
        )[:k]

        sparse_hits: list[RetrievedChunk] = []
        for rank, index in enumerate(ranked_indices, start=1):
            sparse_hits.append(
                RetrievedChunk(
                    document=self.chunks[index],
                    sparse_rank=rank,
                    sparse_score=round(float(bm25_scores[index]), 6),
                    fusion_score=0.0,
                )
            )
        return sparse_hits

    def hybrid_search(self, query: str, top_k: int = DEFAULT_TOP_K) -> list[RetrievedChunk]:
        fetch_k = max(top_k, DEFAULT_TOP_K)
        dense_hits = self.dense_search(query, fetch_k)
        sparse_hits = self.sparse_search(query, fetch_k)

        fused: dict[str, RetrievedChunk] = {}

        for hit in dense_hits:
            chunk_id = hit.document.metadata["chunk_id"]
            existing = fused.setdefault(
                chunk_id,
                RetrievedChunk(document=hit.document, fusion_score=0.0),
            )
            existing.dense_rank = hit.dense_rank
            existing.dense_score = hit.dense_score
            existing.fusion_score += 1 / (RRF_K + hit.dense_rank)

        for hit in sparse_hits:
            chunk_id = hit.document.metadata["chunk_id"]
            existing = fused.setdefault(
                chunk_id,
                RetrievedChunk(document=hit.document, fusion_score=0.0),
            )
            existing.sparse_rank = hit.sparse_rank
            existing.sparse_score = hit.sparse_score
            existing.fusion_score += 1 / (RRF_K + hit.sparse_rank)

        for item in fused.values():
            item.query_alignment_score = query_alignment_score(
                query,
                item.document.page_content,
            )

        ranked = sorted(
            fused.values(),
            key=lambda item: (
                item.fusion_score + (item.query_alignment_score * 0.05),
                item.query_alignment_score,
                item.dense_score or 0.0,
                item.sparse_score or 0.0,
            ),
            reverse=True,
        )
        return ranked[:top_k]

    def predict_case_type(
        self, retrieved_chunks: list[RetrievedChunk]
    ) -> tuple[str, float, list[PredictionBar]]:
        category_scores = defaultdict(float)
        for chunk in retrieved_chunks:
            category = chunk.document.metadata.get("case_category", "Civil Law")
            category_scores[category] += chunk.fusion_score

        for category in CANONICAL_CATEGORIES:
            category_scores.setdefault(category, 0.0)

        total = sum(category_scores.values()) or 1.0
        ranked = sorted(category_scores.items(), key=lambda item: item[1], reverse=True)
        best_category, best_score = ranked[0]

        chart_data = [
            PredictionBar(
                name=category,
                confidence=round((score / total) * 100, 2),
                highlight=category == best_category,
            )
            for category, score in ranked
        ]
        return best_category, round((best_score / total) * 100, 2), chart_data


class MistralGenerator:
    def __init__(self, model_name: str) -> None:
        self.model_name = model_name
        self._pipeline: Any | None = None
        self._lock = Lock()
        self._disabled_reason: str | None = None

    def current_mode(self) -> str:
        if ENABLE_LOCAL_MISTRAL:
            return self.model_name if self._pipeline is not None else "local-mistral-pending"
        return "extractive-fallback"

    def _build_fallback(self, query: str, retrieved_chunks: list[RetrievedChunk]) -> str:
        query_terms = filter_query_terms(query)
        scored_sentences: list[tuple[float, str, str, Any]] = []

        for chunk in retrieved_chunks:
            source_name = chunk.document.metadata.get("source_name", "Unknown")
            page_number = chunk.document.metadata.get("page_number", "?")
            for position, sentence in enumerate(extract_candidate_sentences(chunk.document.page_content)):
                lowered = sentence.lower()
                overlap = sum(1 for token in query_terms if token in lowered)
                phrase_bonus = 1.2 if overlap and any(term in lowered for term in query_terms[:2]) else 0.0
                position_bonus = max(0.0, 1.0 - (position * 0.08))
                score = (chunk.fusion_score * 100) + (overlap * 2.5) + phrase_bonus + position_bonus
                scored_sentences.append((score, sentence, source_name, page_number))

        scored_sentences.sort(key=lambda item: item[0], reverse=True)

        selected: list[tuple[str, str, Any]] = []
        seen = set()
        seen_sources: set[str] = set()
        for _, sentence, source_name, page_number in scored_sentences:
            normalized = re.sub(r"[^a-z0-9]+", " ", sentence.lower()).strip()
            if normalized in seen:
                continue
            if any(sentences_are_similar(sentence, chosen_sentence) for chosen_sentence, _, _ in selected):
                continue
            seen.add(normalized)
            selected.append((sentence, source_name, page_number))
            seen_sources.add(f"{source_name}:{page_number}")
            if len(selected) == 3:
                break

        if not selected:
            for chunk in retrieved_chunks[:3]:
                selected.append(
                    (
                        compact_excerpt(chunk.document.page_content, 220),
                        chunk.document.metadata.get("source_name", "Unknown"),
                        chunk.document.metadata.get("page_number", "?"),
                    )
                )

        if len(selected) < 3:
            for chunk in retrieved_chunks:
                source_name = chunk.document.metadata.get("source_name", "Unknown")
                page_number = chunk.document.metadata.get("page_number", "?")
                source_key = f"{source_name}:{page_number}"
                if source_key in seen_sources:
                    continue
                sentence = compact_excerpt(chunk.document.page_content, 220)
                if any(sentences_are_similar(sentence, chosen_sentence) for chosen_sentence, _, _ in selected):
                    continue
                selected.append((sentence, source_name, page_number))
                seen_sources.add(source_key)
                if len(selected) == 3:
                    break

        bullet_points = "\n".join(
            [
                f"- {sentence} ({source_name}, page {page_number})"
                for sentence, source_name, page_number in selected
            ]
        )
        return (
            f'Based on the retrieved legal context for "{query}", the highest-ranked sources indicate:\n\n'
            f"{bullet_points}\n\n"
            "This answer is grounded only in the indexed legal materials currently loaded into the system."
        )

    def _load_pipeline(self) -> Any:
        with self._lock:
            if self._pipeline is not None:
                return self._pipeline

            if not ENABLE_LOCAL_MISTRAL:
                self._disabled_reason = (
                    "Local Mistral generation is disabled for this environment."
                )
                raise RuntimeError(self._disabled_reason)

            from transformers import pipeline

            generation_kwargs: dict[str, Any] = {
                "task": "text-generation",
                "model": self.model_name,
                "device_map": "auto",
            }

            try:
                import torch

                generation_kwargs["torch_dtype"] = (
                    torch.float16 if torch.cuda.is_available() else torch.float32
                )
            except Exception:
                generation_kwargs["torch_dtype"] = "auto"

            self._pipeline = pipeline(**generation_kwargs)
            return self._pipeline

    def generate(
        self, query: str, retrieved_chunks: list[RetrievedChunk]
    ) -> tuple[str, str]:
        docs = [chunk.document for chunk in retrieved_chunks]
        context = "\n\n".join(
            [
                (
                    f"[Source: {doc.metadata.get('source_name', 'Unknown')} | "
                    f"Page: {doc.metadata.get('page_number', '?')}]\n"
                    f"{doc.page_content}"
                )
                for doc in docs
            ]
        )

        prompt = f"""
You are a legal assistant. Answer ONLY using the given context.
If the context does not fully answer the query, say so clearly.

Context:
{context}

Question: {query}

Answer:
"""

        try:
            generator = self._load_pipeline()
            output = generator(prompt, max_new_tokens=300, do_sample=False)
            full_text = output[0]["generated_text"]
            answer = full_text.split("Answer:")[-1].strip()
            return answer, self.model_name
        except Exception as exc:
            logger.warning("Falling back to extractive synthesis: %s", exc)
            if self._disabled_reason is None:
                self._disabled_reason = (
                    "Local Mistral generation failed and fallback mode has been enabled."
                )
            fallback_answer = self._build_fallback(query, retrieved_chunks)
            return fallback_answer, "extractive-fallback"


retriever = HybridLegalRetriever(PDF_PATHS)
generator = MistralGenerator(GENERATION_MODEL_NAME)

app = FastAPI(
    title="Legal Intelligence API",
    version="1.0.0",
    description="Hybrid Legal RAG API powered by FAISS, BM25, RRF, and Mistral.",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=os.getenv(
        "CORS_ORIGINS",
        "http://localhost:3000,http://127.0.0.1:3000",
    ).split(","),
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.on_event("startup")
def startup_event() -> None:
    try:
        retriever.build()
        app.state.startup_error = None
    except Exception as exc:
        logger.exception("Unable to build legal retrieval engine")
        app.state.startup_error = str(exc)


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    startup_error = getattr(app.state, "startup_error", None)
    status = "ok" if startup_error is None else "degraded"
    return HealthResponse(
        status=status,
        chunks_indexed=len(retriever.chunks),
        generation_mode=generator.current_mode(),
        sources_loaded=len({chunk.metadata.get("source_name") for chunk in retriever.chunks}),
        startup_error=startup_error,
    )


@app.post("/ask", response_model=AskResponse)
def ask(request: AskRequest) -> AskResponse:
    startup_error = getattr(app.state, "startup_error", None)
    if startup_error:
        raise HTTPException(status_code=500, detail=startup_error)

    retrieved_chunks = retriever.hybrid_search(request.query, top_k=request.top_k)
    if not retrieved_chunks:
        raise HTTPException(
            status_code=404,
            detail="No legal context could be retrieved for the given query.",
        )

    answer, generated_with = generator.generate(request.query, retrieved_chunks)
    predicted_case_type, predicted_confidence, chart_data = retriever.predict_case_type(
        retrieved_chunks
    )

    citations = [
        Citation(
            chunk_id=chunk.document.metadata["chunk_id"],
            source_name=chunk.document.metadata["source_name"],
            source_path=chunk.document.metadata["source_path"],
            page_number=int(chunk.document.metadata["page_number"]),
            case_category=chunk.document.metadata["case_category"],
            excerpt=compact_excerpt(chunk.document.page_content),
            full_text=" ".join(chunk.document.page_content.split()),
            fusion_score=round(chunk.fusion_score, 6),
            dense_rank=chunk.dense_rank,
            sparse_rank=chunk.sparse_rank,
            dense_score=chunk.dense_score,
            sparse_score=chunk.sparse_score,
        )
        for chunk in retrieved_chunks
    ]

    return AskResponse(
        query=request.query,
        answer=answer,
        predicted_case_type=predicted_case_type,
        predicted_confidence=predicted_confidence,
        chart_data=chart_data,
        citations=citations,
        generated_with=generated_with,
    )


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=False)
