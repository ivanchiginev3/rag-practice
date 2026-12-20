"""Install the public encoder into a local, running Ollama before indexing."""
import asyncio
import os
from pathlib import Path

from dotenv import load_dotenv

from embeddings import BGE, MODEL, REVISION


async def install():
    load_dotenv(Path(__file__).with_name(".env"))
    directory = os.getenv("MODELS_DIR")
    encoder = BGE(Path(directory).expanduser() if directory else None)
    async with encoder.client(timeout=1800) as client:
        tags = (await client.get("/api/tags")).raise_for_status().json()["models"]
        if not any(item["name"] == MODEL for item in tags):
            result = await client.post("/api/pull", json={"model": MODEL, "stream": False})
            result.raise_for_status()
        # Never overwrite a different revision or silently accept it.
        await encoder.verify(client)
        print(MODEL, REVISION)


if __name__ == "__main__":
    asyncio.run(install())
