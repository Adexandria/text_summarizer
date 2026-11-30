import hmac
import os
from pathlib import Path
from typing import Annotated

from dotenv import load_dotenv
from fastapi import Header, HTTPException

load_dotenv(Path(__file__).resolve().parents[2] / ".env")

API_KEY = os.getenv("API_KEY")


def verify_api_key(
    api_key: Annotated[str | None, Header(alias="X-API-Key")] = None,
) -> None:
    """Reject requests without the configured API key in the X-API-Key header."""
    if not API_KEY:
        raise HTTPException(
            status_code=500,
            detail="API key is not configured.",
        )
    if api_key is None or not hmac.compare_digest(api_key, API_KEY):
        raise HTTPException(status_code=401, detail="Invalid API key.")
