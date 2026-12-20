import json
import tempfile
import unittest
from pathlib import Path

import httpx
import numpy as np
from docx import Document

from app import Settings, create_app
from documents import Chunk
from embeddings import BGE, DIM, MODEL, REVISION
from generation import ModelAnswer
from hybrid import MIN_TFIDF, propose
from retrieval import Match, SearchIndex


QUESTION = "Куда подают заявку на зал? Куда подают заявку на микрофоны?"


def example():
    return SearchIndex(Path("."), [
        Chunk("H-1", "H", "1", "Куда подают заявку на зал? Ответ — в бюро."),
        Chunk("M-1", "M", "1", "Куда подают заявку на микрофоны? Ответ — в студию."),
    ], [])


def vectors():
    return np.eye(2, DIM, dtype=np.float32)


def tags(digest=REVISION):
    return httpx.Response(200, json={"models": [{"name": MODEL, "digest": digest}]})


class HybridTests(unittest.IsolatedAsyncioTestCase):
    async def compare(self, fault=None, *, strategy="final", enabled=True, mode="local_only"):
        calls = []
        def embed(request):
            self.assertEqual(request.url.host, "127.0.0.1")
            if request.url.path == "/api/tags":
                return tags("other" if fault == "digest" else REVISION)
            if fault == "offline":
                raise httpx.ConnectError("offline")
            if fault == "timeout":
                raise httpx.ReadTimeout("slow")
            if fault == "http":
                return httpx.Response(503)
            if fault == "malformed":
                return httpx.Response(200, json={"embeddings": [[0]]})
            calls.append("bge")
            return httpx.Response(200, json={"embeddings": vectors().tolist()})

        def llm(request):
            parts = json.loads(json.loads(request.content)["messages"][1]["content"])["fragments"]
            ids = {p["document"]: p["id"] for p in parts}
            again = "llm" in calls
            calls.append("llm")
            if again and fault == "second_llm":
                return httpx.Response(500)
            if fault == "first_llm":
                return httpx.Response(500)
            response = {"status": "answered", "answer": "По заявке.", "chunk_ids": [parts[0]["id"]]}
            if again and fault != "incomplete":
                response.update(answer="В бюро и в студию.", chunk_ids=[ids["H"], ids["M"]])
            return httpx.Response(200, json={"choices": [{"message": {"content": json.dumps(response)}}]})

        app = create_app(Settings(embeddings_enabled=enabled, llm_base_url="http://localhost/v1", llm_model="test"),
                         embedding_transport=httpx.MockTransport(embed), llm_transport=httpx.MockTransport(llm))
        app.state.index = example()
        app.state.index.vectors = vectors()
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
            r = await client.post("/ask", json={"question": QUESTION, "strategy": strategy, "mode": mode})
        return r.status_code, r.json(), calls

    async def test_two_documents(self):
        status, result, calls = await self.compare()
        self.assertEqual((status, calls), (200, ["llm", "bge", "llm"]))
        self.assertEqual(result["search_path"], "bge_split")
        self.assertEqual({s["doc_id"] for s in result["sources"]}, {"M", "H"})

    async def test_fallback_preserves_first_answer(self):
        _, reference, _ = await self.compare(enabled=False)
        for fault in ("digest", "offline", "timeout", "http", "malformed", "second_llm", "incomplete"):
            with self.subTest(fault=fault):
                status, row, _ = await self.compare(fault)
                self.assertEqual(status, 200)
                self.assertEqual(row["search_path"], "tfidf_retained" if fault == "incomplete" else "tfidf_fallback")
                for k in ("status", "sources", "answer", "retrieved"):
                    self.assertEqual(row[k], reference[k])

    async def test_technical_failure_is_not_refusal(self):
        http, row, _ = await self.compare("first_llm")
        self.assertEqual((http, row["status"]), (503, "error"))

    async def test_lexical_modes(self):
        for kwargs in ({"strategy": "baseline"}, {"enabled": False}, {"mode": "local_plus_external"}):
            _, r, calls = await self.compare(**kwargs)
            self.assertEqual(calls, ["llm"])
            self.assertEqual(r["search_path"], "tfidf")

    async def test_gate_and_fact_rejections(self):
        self.assertEqual(MIN_TFIDF, .13)
        idx = example()
        for score, why in [(.12999, "not_checked"), (.34, "not_checked"),
                           (.19, "unsupported_literal"), (.19, "unsupported_date")]:
            ans = ModelAnswer(status="insufficient_evidence", grounding_status=why)
            result = await propose(None, idx, vectors(), "Вопрос", 5, [Match(idx.chunks[0], score)], ans, set())
            self.assertIsNone(result)

    async def test_index_survives_missing_model_and_offline_restart(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            d = Document()
            d.add_paragraph("Куда подают заявку на зал?")
            d.save(root / "ROOM.docx")
            settings = Settings(root, root/"index", llm_model="test", llm_base_url="http://localhost",
                                embeddings_enabled=True)
            app = create_app(settings, embedding_transport=httpx.MockTransport(lambda req: tags("wrong")))
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
                r = await client.post("/index")
                self.assertEqual(r.json()["embedding_status"], "unavailable")
                self.assertEqual(r.json()["documents_indexed"], 1)
                self.assertTrue((await client.get("/health")).json()["index_ready"])
            async with app.router.lifespan_context(app):
                self.assertEqual(app.state.index.document_count, 1)
                self.assertIsNone(app.state.index.vectors)

    async def test_vectors_bound_to_content_and_order(self):
        batches = []
        def transport(req):
            if req.url.path == "/api/tags":
                return tags()
            batches.append(json.loads(req.content)["input"])
            return httpx.Response(200, json={"embeddings": vectors().tolist()})
        model = BGE(transport=httpx.MockTransport(transport))
        idx = example()
        other = SearchIndex(Path("."), idx.chunks[::-1], [])
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            self.assertEqual((await model.prepare(idx, directory))[1], "ready")
            self.assertEqual((await model.prepare(idx, directory, rebuild=False))[1], "ready")
            self.assertEqual((await model.prepare(other, directory, rebuild=False))[1], "reindex_required")
            self.assertEqual((await model.prepare(other, directory))[1], "ready")
            self.assertEqual(len(batches), 2)
            self.assertEqual(batches[0], batches[1][::-1])
