"""
Email Deadline Agent - Local FastAPI Backend
100% local, zero data leaves your machine.
"""

import os
import json
import asyncio
import logging
from datetime import datetime, timedelta
from typing import Optional
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel

from auth import router as auth_router
from email_fetcher import fetch_emails_gmail, fetch_emails_outlook
from llm_processor import analyze_emails_with_ollama
from token_store import load_tokens, is_token_valid, get_connected_providers
from token_refresh import ensure_fresh_token

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

app = FastAPI(
    title="Email Deadline Agent",
    description="Local AI email agent for deadline tracking",
    version="1.0.0"
)

# ─── SECURITY: Only allow localhost ───────────────────────────────────────────
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://localhost:8000", "http://127.0.0.1:8000"],
    allow_credentials=True,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)

# ─── Routes ───────────────────────────────────────────────────────────────────
app.include_router(auth_router, prefix="/auth")

FRONTEND_DIR = Path(__file__).parent.parent / "frontend"


@app.get("/")
async def serve_frontend():
    return FileResponse(str(FRONTEND_DIR / "index.html"))


@app.get("/api/status")
async def status():
    """Check which providers are connected and if Ollama is running."""
    providers = get_connected_providers()
    ollama_ok = await check_ollama()
    return {
        "connected_providers": providers,
        "ollama_running": ollama_ok,
        "timestamp": datetime.now().isoformat()
    }


@app.get("/api/emails/analyze")
async def analyze_emails(provider: str = "gmail", days: int = 14):
    """
    Fetch emails from the given provider and extract deadlines + summaries.
    All processing is done locally via Ollama.
    """
    if provider not in ["gmail", "outlook"]:
        raise HTTPException(400, "provider must be 'gmail' or 'outlook'")

    try:
        tokens = await ensure_fresh_token(provider)
    except RuntimeError as e:
        raise HTTPException(401, str(e))

    try:
        logger.info(f"Fetching emails from {provider} (last {days} days)")
        if provider == "gmail":
            emails = await fetch_emails_gmail(tokens, days=days)
        else:
            emails = await fetch_emails_outlook(tokens, days=days)

        if not emails:
            return {"emails": [], "message": "No emails found in the specified range."}

        logger.info(f"Analyzing {len(emails)} emails with Ollama...")
        results = await analyze_emails_with_ollama(emails)

        return {
            "provider": provider,
            "total_fetched": len(emails),
            "analyzed": len(results),
            "results": results,
            "analyzed_at": datetime.now().isoformat()
        }

    except Exception as e:
        logger.error(f"Analysis failed: {e}", exc_info=True)
        raise HTTPException(500, f"Analysis failed: {str(e)}")


async def check_ollama() -> bool:
    """Check if Ollama is running locally."""
    import httpx
    try:
        async with httpx.AsyncClient(timeout=3) as client:
            r = await client.get("http://localhost:11434/api/tags")
            return r.status_code == 200
    except Exception:
        return False


# ─── Serve frontend static files ──────────────────────────────────────────────
if FRONTEND_DIR.exists():
    app.mount("/", StaticFiles(directory=str(FRONTEND_DIR), html=True), name="static")
