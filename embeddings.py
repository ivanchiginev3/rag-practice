"""Local-only Ollama BGE-M3 adapter and content-addressed vector cache."""
import asyncio
import hashlib
import json
import logging
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import BadZipFile

import httpx
import numpy as np

from retrieval import SearchIndex

MODEL = "bge-m3:latest"
REVISION = "7907646426070047a77226ac3e684fbbe8410524f7b4a74d02837e43f2146bab"
DIM = 1024
OLLAMA = "http://127.0.0.1:11434"
log = logging.getLogger(__name__)


def validate(vectors, count):
    if vectors.shape != (count, DIM) or vectors.dtype != np.float32 or not np.isfinite(vectors).all():
        raise ValueError("Invalid BGE-M3 output")
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    if not np.isfinite(norms).all() or np.any(norms < 1e-8):
        raise ValueError("Invalid BGE-M3 norm")
    return vectors / norms


class BGE:
    def __init__(self, models_dir: Path | None = None, transport=None):
        self.models_dir = models_dir
        self.transport = transport

    def client(self, timeout=4):
        # Never route local documents to a gateway, system proxy or redirected URL.
        return httpx.AsyncClient(base_url=OLLAMA, transport=self.transport, trust_env=False,
                                 follow_redirects=False, timeout=timeout)

    async def verify(self, client):
        if self.models_dir:
            manifest = self.models_dir / "manifests/registry.ollama.ai/library/bge-m3/latest"
            if not manifest.is_file():
                raise ValueError("BGE-M3 missing from MODELS_DIR")
        tags = (await client.get("/api/tags", timeout=2)).raise_for_status().json()["models"]
        if not any(m.get("name") == MODEL and m.get("digest") == REVISION for m in tags):
            raise ValueError("BGE-M3 absent or digest mismatch")

    async def encode(self, client, texts):
        payload = {"model": MODEL, "input": texts, "truncate": False, "keep_alive": "15m"}
        body = (await client.post("/api/embed", json=payload)).raise_for_status().json()
        return validate(np.asarray(body["embeddings"], dtype=np.float32), len(texts))

    async def query(self, texts):
        async with self.client() as client:
            await self.verify(client)
            return await self.encode(client, texts)

    async def prepare(self, index: SearchIndex, directory: Path, *, rebuild=True, budget=220):
        """Return vectors only for this ordered chunk sequence, or allow lexical search."""
        try:
            async with asyncio.timeout(budget):
                texts = [f"{c.title}\n{c.text}" for c in index.chunks]
                key = hashlib.sha256(json.dumps([REVISION, texts], ensure_ascii=False).encode()).hexdigest()
                path = directory / f"bge-{key}.npy"
                async with self.client(timeout=45) as client:
                    await self.verify(client)
                    if path.is_file():
                        try:
                            vectors = await asyncio.to_thread(np.load, path, allow_pickle=False)
                            return validate(vectors, len(texts)), "ready"
                        except (EOFError, OSError, TypeError, ValueError, BadZipFile):
                            log.warning("Invalid embedding cache, ignoring it")
                    if not rebuild:
                        return None, "reindex_required"
                    batches = []
                    for i in range(0, len(texts), 32):
                        batches.append(await self.encode(client, texts[i:i+32]))
                    await self.verify(client)
                    vectors = np.concatenate(batches)
                    await asyncio.to_thread(save_vectors, path, vectors)
                    return vectors, "ready"
        except Exception as exc:
            # The optional adapter cannot invalidate an otherwise healthy lexical index.
            log.warning("BGE-M3 unavailable during indexing (%s), using TF-IDF", type(exc).__name__)
            return None, "unavailable"


def save_vectors(path, vectors):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        name = Path(tmp.name)
    try:
        with name.open("wb") as stream:
            np.save(stream, vectors, allow_pickle=False)
        os.replace(name, path)
    finally:
        name.unlink(missing_ok=True)
