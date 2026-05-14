"""
OAuth2 Authentication - Gmail (Google) + Outlook (Microsoft)
Tokens are stored encrypted locally. Nothing goes to a remote server.
"""

import os
import json
import secrets
import logging
from datetime import datetime, timedelta
from urllib.parse import urlencode
from pathlib import Path

import httpx
from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import RedirectResponse, JSONResponse

from token_store import save_tokens, delete_tokens, load_tokens

logger = logging.getLogger(__name__)
router = APIRouter()

# ─── Load .env config ─────────────────────────────────────────────────────────
from dotenv import load_dotenv
load_dotenv(Path(__file__).parent.parent / ".env")

GMAIL_CLIENT_ID     = os.getenv("GMAIL_CLIENT_ID", "")
GMAIL_CLIENT_SECRET = os.getenv("GMAIL_CLIENT_SECRET", "")
OUTLOOK_CLIENT_ID     = os.getenv("OUTLOOK_CLIENT_ID", "")
OUTLOOK_CLIENT_SECRET = os.getenv("OUTLOOK_CLIENT_SECRET", "")
BASE_URL = os.getenv("BASE_URL", "http://localhost:8000")

# ─── Gmail OAuth2 ─────────────────────────────────────────────────────────────
GMAIL_AUTH_URL  = "https://accounts.google.com/o/oauth2/v2/auth"
GMAIL_TOKEN_URL = "https://oauth2.googleapis.com/token"
GMAIL_SCOPES    = "https://www.googleapis.com/auth/gmail.readonly"

# ─── Outlook OAuth2 ───────────────────────────────────────────────────────────
OUTLOOK_AUTH_URL  = "https://login.microsoftonline.com/common/oauth2/v2.0/authorize"
OUTLOOK_TOKEN_URL = "https://login.microsoftonline.com/common/oauth2/v2.0/token"
OUTLOOK_SCOPES    = "Mail.Read offline_access"

# ─── CSRF state store (in-memory, short-lived) ────────────────────────────────
_pending_states: dict[str, str] = {}


@router.get("/gmail/connect")
async def gmail_connect():
    """Initiate Gmail OAuth2 flow."""
    if not GMAIL_CLIENT_ID:
        raise HTTPException(400, "GMAIL_CLIENT_ID not configured in .env")
    state = secrets.token_urlsafe(32)
    _pending_states[state] = "gmail"
    params = {
        "client_id": GMAIL_CLIENT_ID,
        "redirect_uri": f"{BASE_URL}/auth/gmail/callback",
        "response_type": "code",
        "scope": GMAIL_SCOPES,
        "access_type": "offline",
        "prompt": "consent",
        "state": state,
    }
    url = GMAIL_AUTH_URL + "?" + urlencode(params)
    return RedirectResponse(url)


@router.get("/gmail/callback")
async def gmail_callback(code: str, state: str, error: str = None):
    """Handle Gmail OAuth2 callback."""
    if error:
        return RedirectResponse(f"/?error={error}")
    if state not in _pending_states:
        raise HTTPException(400, "Invalid or expired state token (CSRF protection)")
    del _pending_states[state]

    async with httpx.AsyncClient() as client:
        resp = await client.post(GMAIL_TOKEN_URL, data={
            "code": code,
            "client_id": GMAIL_CLIENT_ID,
            "client_secret": GMAIL_CLIENT_SECRET,
            "redirect_uri": f"{BASE_URL}/auth/gmail/callback",
            "grant_type": "authorization_code",
        })
    if resp.status_code != 200:
        logger.error(f"Gmail token exchange failed: {resp.text}")
        return RedirectResponse("/?error=token_exchange_failed")

    tokens = resp.json()
    tokens["provider"] = "gmail"
    tokens["obtained_at"] = datetime.now().isoformat()
    save_tokens("gmail", tokens)
    logger.info("Gmail tokens saved successfully.")
    return RedirectResponse("/?connected=gmail")


@router.get("/outlook/connect")
async def outlook_connect():
    """Initiate Outlook OAuth2 flow."""
    if not OUTLOOK_CLIENT_ID:
        raise HTTPException(400, "OUTLOOK_CLIENT_ID not configured in .env")
    state = secrets.token_urlsafe(32)
    _pending_states[state] = "outlook"
    params = {
        "client_id": OUTLOOK_CLIENT_ID,
        "redirect_uri": f"{BASE_URL}/auth/outlook/callback",
        "response_type": "code",
        "scope": OUTLOOK_SCOPES,
        "state": state,
    }
    url = OUTLOOK_AUTH_URL + "?" + urlencode(params)
    return RedirectResponse(url)


@router.get("/outlook/callback")
async def outlook_callback(code: str, state: str, error: str = None):
    """Handle Outlook OAuth2 callback."""
    if error:
        return RedirectResponse(f"/?error={error}")
    if state not in _pending_states:
        raise HTTPException(400, "Invalid or expired state token (CSRF protection)")
    del _pending_states[state]

    async with httpx.AsyncClient() as client:
        resp = await client.post(OUTLOOK_TOKEN_URL, data={
            "code": code,
            "client_id": OUTLOOK_CLIENT_ID,
            "client_secret": OUTLOOK_CLIENT_SECRET,
            "redirect_uri": f"{BASE_URL}/auth/outlook/callback",
            "grant_type": "authorization_code",
            "scope": OUTLOOK_SCOPES,
        })
    if resp.status_code != 200:
        logger.error(f"Outlook token exchange failed: {resp.text}")
        return RedirectResponse("/?error=token_exchange_failed")

    tokens = resp.json()
    tokens["provider"] = "outlook"
    tokens["obtained_at"] = datetime.now().isoformat()
    save_tokens("outlook", tokens)
    logger.info("Outlook tokens saved successfully.")
    return RedirectResponse("/?connected=outlook")


@router.post("/disconnect/{provider}")
async def disconnect(provider: str):
    """Revoke and delete local tokens for a provider."""
    if provider not in ["gmail", "outlook"]:
        raise HTTPException(400, "Unknown provider")
    delete_tokens(provider)
    return {"message": f"Disconnected from {provider}"}


@router.post("/gmail/refresh")
async def refresh_gmail():
    """Refresh expired Gmail access token using refresh_token."""
    tokens = load_tokens("gmail")
    if not tokens or "refresh_token" not in tokens:
        raise HTTPException(401, "No refresh token available")
    async with httpx.AsyncClient() as client:
        resp = await client.post(GMAIL_TOKEN_URL, data={
            "refresh_token": tokens["refresh_token"],
            "client_id": GMAIL_CLIENT_ID,
            "client_secret": GMAIL_CLIENT_SECRET,
            "grant_type": "refresh_token",
        })
    if resp.status_code != 200:
        raise HTTPException(401, "Token refresh failed")
    new_tokens = {**tokens, **resp.json(), "obtained_at": datetime.now().isoformat()}
    save_tokens("gmail", new_tokens)
    return {"message": "Gmail token refreshed"}
