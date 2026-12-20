import asyncio
import logging
import os
from contextlib import asynccontextmanager
from dataclasses import dataclass, replace
from pathlib import Path
from time import perf_counter
from typing import Annotated, Literal
from urllib.parse import urlsplit

import httpx
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, Field, StringConstraints

from documents import Chunk
from answer_view import present
from answer_quality import procedural_candidate, grounding_rejection
from urllib.parse import quote
from fastapi import Response
from corpus_integrity import sha256
from embeddings import BGE, MODEL, REVISION
from hybrid import MIN_TFIDF, propose
from external import WIKIPEDIA_URL, public_query, search_external
from generation import NO_EVIDENCE, extract_answer, generate
from retrieval import Match, SearchIndex, Strategy


load_dotenv(Path(__file__).with_name(".env"))
log = logging.getLogger(__name__)


@dataclass(frozen=True)
class Settings:
    data_dir: Path = Path("./Dataset_A/documents")
    index_dir: Path = Path("./index")
    external_enabled: bool = False
    external_base_url: str = WIKIPEDIA_URL
    external_timeout: float = 4
    llm_base_url: str = ""
    llm_model: str = ""
    llm_api_key: str = ""
    llm_backend: str = "openai"
    embeddings_enabled: bool = False
    models_dir: Path | None = None

    @classmethod
    def from_env(cls) -> "Settings":
        return cls(
            data_dir=Path(os.getenv("DATA_DIR", "./Dataset_A/documents")),
            index_dir=Path(os.getenv("INDEX_DIR", "./index")),
            external_enabled=os.getenv("EXTERNAL_ENABLED", "false").lower() in {"true", "1"},
            external_base_url=os.getenv("EXTERNAL_BASE_URL", WIKIPEDIA_URL),
            external_timeout=max(0.1, min(5.0, float(os.getenv("EXTERNAL_TIMEOUT_SEC", "4")))),
            llm_base_url=os.getenv("LLM_BASE_URL", ""),
            llm_model=os.getenv("LLM_MODEL", ""),
            llm_api_key=os.getenv("LLM_API_KEY", ""),
            llm_backend=os.getenv("LLM_BACKEND", "openai"),
            embeddings_enabled=os.getenv("EMBEDDINGS_ENABLED", "true").lower() in {"true", "1"},
            models_dir=Path(os.environ["MODELS_DIR"]).expanduser() if os.getenv("MODELS_DIR") else None,
        )


class AskRequest(BaseModel):
    question: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=4000)]
    mode: Literal["local_only", "local_plus_external"] = "local_only"
    top_k: int = Field(default=5, ge=1)
    strategy: Strategy = "final"


class IndexRequest(BaseModel):
    data_dir: str | None = None


def source(chunk: Chunk) -> dict:
    return {
        "doc_id": chunk.doc_id, "source_type": chunk.source_type, "excerpt": chunk.text,
        "url": chunk.url, "location": chunk.location, "title": chunk.title, "chunk_id": chunk.chunk_id,
    }


def shorten(chunk: Chunk, limit: int) -> Chunk:
    if len(chunk.text) <= limit:
        return chunk
    stop = chunk.text.rfind(" ", 0, limit)
    return replace(chunk, text=chunk.text[:stop if stop > 0 else limit])


def model_context(local: list[Match], external: list[Chunk], budget: int = 3700) -> list[Chunk]:
    limit = budget - sum(len(chunk.text) + len(chunk.title) + 50 for chunk in external)
    chosen = []
    for match in local:
        chunk = match.chunk
        length = len(chunk.text) + len(chunk.title) + 50
        if length <= limit:
            limit -= length
            chosen.append(chunk)
    return chosen + external


def ranked_sources(matches):
    return [{**source(m.chunk), "rank": rank, "score": round(m.score, 6)}
            for rank, m in enumerate(matches, 1)]


def create_app(
    settings: Settings | None = None,
    *,
    llm_transport: httpx.AsyncBaseTransport | None = None,
    external_transport: httpx.AsyncBaseTransport | None = None,
    embedding_transport: httpx.AsyncBaseTransport | None = None,
) -> FastAPI:
    settings = settings or Settings.from_env()
    if settings.llm_backend not in {"openai", "cpu_selector"}:
        raise ValueError("Unknown LLM_BACKEND")
    use_cpu = settings.llm_backend == "cpu_selector"
    use_model = not use_cpu and bool(settings.llm_base_url and settings.llm_model)
    if use_cpu:
        from cpu_selector import CPUSelector, MODEL_ID, REVISION as CPU_REVISION
    local_model = urlsplit(settings.llm_base_url).hostname in {"127.0.0.1", "localhost", "::1"}
    generator_name = "cpu_selector" if use_cpu else "llm" if use_model else "extractive"

    embedder = BGE(settings.models_dir, embedding_transport) if settings.embeddings_enabled and use_model else None

    async def prepare(snapshot, *, rebuild, budget):
        if snapshot is not None and embedder:
            snapshot.vectors, snapshot.embedding_status = await embedder.prepare(
                snapshot, settings.index_dir, rebuild=rebuild, budget=budget
            )
        return snapshot

    async def complete(question, context):
        if use_cpu:
            if app.state.cpu_selector is None:
                raise ValueError("CPU model unavailable")
            return await asyncio.wait_for(asyncio.to_thread(app.state.cpu_selector.answer, question, context), 49)
        return await generate(question, context, settings.llm_base_url, settings.llm_model,
                              settings.llm_api_key, llm_transport)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        try:
            snapshot = await asyncio.to_thread(SearchIndex.load, settings.data_dir, settings.index_dir)
            app.state.index = await prepare(snapshot, rebuild=False, budget=6)
        except (ValueError, OSError, KeyError, TypeError) as exc:
            log.warning("Индекс не загружен. Выполните POST /index: %s", type(exc).__name__)
        if use_cpu:
            app.state.cpu_selector = await asyncio.to_thread(CPUSelector, settings.models_dir)
        yield

    app = FastAPI(title="RAG · кейс 4", lifespan=lifespan)
    app.mount("/web", StaticFiles(directory=Path(__file__).with_name("web")), name="web")
    app.state.index = None
    app.state.cpu_selector = None
    index_lock = asyncio.Lock()

    @app.get("/", include_in_schema=False)
    async def demo():
        return FileResponse(Path(__file__).with_name("demo.html"))

    @app.get("/health")
    async def health():
        snapshot = app.state.index
        return {
            "status": "ok",
            "index_ready": snapshot is not None,
            "documents_indexed": snapshot.document_count if snapshot else 0,
            "chunks_indexed": len(snapshot.chunks) if snapshot else 0,
            "corpus": snapshot.directory.parent.name if snapshot and snapshot.directory.name == "documents" else "",
            "model": MODEL_ID if use_cpu else settings.llm_model if use_model else "",
            "model_revision": CPU_REVISION if use_cpu else None,
            "model_ready": app.state.cpu_selector is not None if use_cpu else None,
            "embedding_model": MODEL if embedder else "",
            "embedding_revision": REVISION if embedder else "",
            "embedding_status": snapshot.embedding_status if snapshot else "not_indexed",
            "tfidf_threshold": MIN_TFIDF,
            "external_enabled": settings.external_enabled,
            "answer_engine": generator_name,
        }

    @app.post("/index")
    async def index(request: IndexRequest | None = None):
        start = perf_counter()
        directory = Path(request.data_dir) if request and request.data_dir else settings.data_dir
        async with index_lock:
            try:
                snapshot = await asyncio.to_thread(SearchIndex.build, directory)
                await asyncio.to_thread(snapshot.save, settings.index_dir)
            except ValueError as exc:
                raise HTTPException(422, str(exc)) from exc
            except OSError as exc:
                log.warning("Индекс не сохранён: %s", type(exc).__name__)
                raise HTTPException(503, "Не удалось сохранить индекс.") from exc
            remaining = max(0, 275 - (perf_counter() - start))
            app.state.index = await prepare(snapshot, rebuild=True, budget=min(230, remaining))
        return {
            "status": "ok",
            "documents_indexed": snapshot.document_count,
            "chunks_indexed": len(snapshot.chunks),
            "elapsed_sec": round(perf_counter() - start, 3),
            "errors": snapshot.errors,
            "embedding_status": snapshot.embedding_status,
        }

    @app.get("/documents/{digest}")
    async def download(digest: str):
        snapshot = app.state.index
        if snapshot is not None and snapshot.fingerprint:
            for name, checksum in snapshot.fingerprint["documents"].items():
                if checksum != digest or Path(name).stem not in snapshot.by_doc:
                    continue
                path = snapshot.directory / name
                if path.is_symlink() or path.resolve().parent != snapshot.directory:
                    break
                try:
                    raw = await asyncio.to_thread(path.read_bytes)
                except OSError:
                    break
                if sha256(raw) != digest:
                    break
                return Response(raw, media_type="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                    headers={"Content-Disposition": "attachment; filename*=UTF-8''" + quote(name, safe=""),
                    "Cache-Control": "private, no-store", "X-Content-Type-Options": "nosniff"})
        raise HTTPException(404, "Документ изменён или отсутствует")

    @app.post("/ask")
    async def ask(request: AskRequest):
        started = perf_counter()
        result = {
            "search_path": "tfidf",
            "answer": "", "short_answer": "", "detailed_answer": "",
            "sources": [],
            "retrieved": [],
            "external_source": {"used": False, "status": "disabled"},
            "answer_engine": generator_name,
        }
        snapshot = app.state.index
        if snapshot is None:
            return JSONResponse(
                status_code=503,
                content={"status": "error", **result, "error_message": "Сначала выполните POST /index."},
            )
        try:
            retrieved, matches = await asyncio.to_thread(snapshot.search, request.question, request.top_k, request.strategy)
            result["retrieved"] = ranked_sources(retrieved)
            eligible = embedder and request.strategy == "final" and request.mode == "local_only"
            if eligible and snapshot.vectors is None:
                result["search_path"] = "tfidf_fallback"
            external = []
            query = public_query(request.question) if settings.external_enabled and request.mode == "local_plus_external" else None
            if query and any(procedural_candidate(request.question, {"source_type": m.chunk.source_type,
                    "document_id":m.chunk.doc_id, "chunk_id":m.chunk.chunk_id,
                    "document_title":m.chunk.title, "text":m.chunk.text}) for m in matches):
                query = None
            if settings.external_enabled and request.mode == "local_plus_external" and not query:
                result["external_note"] = "Не удалось выделить безопасную тему. Задайте короткий вопрос без личных или внутренних данных."
            if query:
                external_status, external_chunks = await search_external(
                    query, settings.external_base_url, settings.external_timeout, external_transport
                )
                result["external_source"]["status"] = external_status
                external = list(external_chunks)
            if (local_model and use_model) or use_cpu:
                external = [shorten(chunk, 1300) for chunk in external]
            # Do not dilute public facts with unrelated local matches.
            # Keep the complete ranking for inspection and evaluation.
            weak = max((m.score for m in retrieved), default=0) < MIN_TFIDF
            if external and weak:
                matches = []
            context = model_context(matches, external, 7600)
            by_id = {chunk.chunk_id: chunk for chunk in context}
            if not context or ((use_model or use_cpu) and not external and (not matches or weak)):
                return {**result, "status": "insufficient_evidence", "answer": NO_EVIDENCE}
            if use_model or use_cpu:
                answer = await complete(request.question, context)
                if eligible and snapshot.vectors is not None:
                    # Keep first-pass evidence intact until a complete, validated replacement exists.
                    cited_docs = {by_id[key].doc_id for key in answer.chunk_ids}
                    remaining = 55 - (perf_counter() - started)
                    try:
                        async with asyncio.timeout(min(remaining, 15)):
                            candidate = await propose(embedder, snapshot, snapshot.vectors, request.question,
                                                      request.top_k, retrieved, answer, cited_docs)
                            if candidate:
                                extra = model_context(candidate.context, [], 7600)
                                extra_ids = {c.chunk_id: c for c in extra}
                                if candidate.required <= {c.doc_id for c in extra}:
                                    retry = await complete(request.question, extra)
                                    docs = {extra_ids[key].doc_id for key in retry.chunk_ids}
                                    if retry.status == "answered" and docs == candidate.required:
                                        result["retrieved"] = ranked_sources(candidate.hits)
                                        result["search_path"] = "bge_" + candidate.mode
                                        answer, by_id = retry, extra_ids
                                    else:
                                        result["search_path"] = "tfidf_retained"
                    except Exception as exc:
                        log.warning("Optional retrieval failed (%s), keeping TF-IDF", type(exc).__name__)
                        result["search_path"] = "tfidf_fallback"
                result["grounding_status"] = answer.grounding_status
            else:
                answer = extract_answer(
                    sorted((Match(by_id[m.chunk.chunk_id], m.score) for m in matches if m.chunk.chunk_id in by_id),
                           key=lambda m: m.score, reverse=True),
                    external,
                )
            if answer.status == "insufficient_evidence":
                return {**result, "status": answer.status, "answer": NO_EVIDENCE}
            cited = [by_id[chunk_id] for chunk_id in answer.chunk_ids]
        except (httpx.HTTPError, TimeoutError, ValueError, KeyError, TypeError, IndexError, AttributeError, RuntimeError, OSError, ImportError) as exc:
            log.warning("Ошибка /ask: %s", type(exc).__name__)
            return JSONResponse(
                status_code=503,
                content={"status": "error", **result, "error_message": "Ошибка поиска или ответа генератора."},
            )

        result["external_source"]["used"] = any(chunk.source_type == "external" for chunk in cited)
        citations = [
            {**source(chunk), "reference": answer.references.get(chunk.chunk_id)}
            for chunk in cited
        ]
        for item in citations:
            if item["source_type"] == "local" and snapshot.fingerprint:
                checksum = snapshot.fingerprint["documents"].get(item["doc_id"] + ".docx")
                if checksum:
                    item["download_url"] = "/documents/" + checksum
            exact = answer.evidence_quotes.get(item["chunk_id"])
            if exact and exact in item["excerpt"]:
                item["quote"] = exact
        # Lexical overlap is diagnostic for Qwen3. Numbers/dates already have a hard gate.
        diagnostic = grounding_rejection(request.question, answer.answer, [
            {"quote": s["excerpt"] + " " + s["title"] + " " + s["doc_id"] + " " + s["location"]}
            for s in citations])
        result["evidence_diagnostic"] = diagnostic
        engine = ("cpu_procedure" if answer.grounding_status == "ordered_procedure_from_source"
                  else "llm" if answer.structured else generator_name)
        view = present(request.question, answer.answer, citations, engine)
        return {**result, **view, "status": "answered", "answer": answer.answer, "sources": citations}

    return app


app = create_app()


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host=os.getenv("HOST", "127.0.0.1"), port=int(os.getenv("PORT", "8000")))
