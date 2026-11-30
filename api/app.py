from contextlib import asynccontextmanager
from typing import AsyncGenerator

from fastapi import FastAPI

from load_model import load_all_models
from router import router


@asynccontextmanager
async def lifespan(_: FastAPI) -> AsyncGenerator[None, None]:
    """Load inference models before accepting API requests."""
    load_all_models()
    yield


def main() -> FastAPI:
    """Create the FastAPI application."""
    app = FastAPI(
        title="Text Summarization API",
        description="Summarize text with fine-tuned T5 and Qwen models.",
        version="1.0.0",
        lifespan=lifespan,
    )
    app.include_router(router)
    return app


app = main()


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=8000)
