from contextlib import asynccontextmanager
import os
from typing import AsyncGenerator

from fastapi import FastAPI
from fastapi.responses import RedirectResponse

from api.load_model import load_all_models
from api.router import router
from api.instrument import instrumentator, MODEL_REQUESTS, MODEL_LATENCY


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
        contact={
            "name": "Adeola Aderibigbe",
            "email": "adeolaaderibigbe09@gmail.com",
            "url": "https://github.com/Adexandria",
        },

    )
    app.include_router(router)
    instrumentator.instrument(app).expose(app,include_in_schema=False, should_gzip=True)
    return app


app = main()

@app.get("/", include_in_schema=False)
async def root():
    return RedirectResponse(url="/docs")


if __name__ == "__main__":
    import uvicorn
    from dotenv import load_dotenv
    load_dotenv()
   
    PORT = os.getenv("PORT", 8000)
    uvicorn.run(app, host="127.0.0.1", port=PORT)
