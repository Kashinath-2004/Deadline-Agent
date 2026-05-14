"""
Token refresh utility.
Call ensure_fresh_token(provider) before any API request to auto-refresh
expired access tokens using the stored refresh_token.
"""

import logging
from datetime import datetime

import httpx

from token_store import load_tokens, save_tokens, is_token_valid

logger = logging.getLogger(__name__)

GMAIL_TOKEN_URL   = "https://oauth2.googleapis.com/token"
OUTLOOK_TOKEN_URL = "https://login.microsoftonline.com/common/oauth2/v2.0/token"


async def ensure_fresh_token(provider: str) -> dict:
    """
    Load tokens for provider and refresh if expired.
    Returns valid tokens dict, raises RuntimeError if refresh fails.
    """
    import os
    from dotenv import load_dotenv
    from pathlib import Path
    load_dotenv(Path(__file__).parent.parent / ".env")

    tokens = load_tokens(provider)
    if not tokens:
        raise RuntimeError(f"No tokens stored for {provider}. Please connect first.")

    if is_token_valid(tokens):
        return tokens

    logger.info(f"Access token for {provider} expired — refreshing...")
    refresh_token = tokens.get("refresh_token")
    if not refresh_token:
        raise RuntimeError(f"No refresh token for {provider}. Please reconnect.")

    if provider == "gmail":
        new_tokens = await _refresh_gmail(refresh_token, tokens, os)
    elif provider == "outlook":
        new_tokens = await _refresh_outlook(refresh_token, tokens, os)
    else:
        raise RuntimeError(f"Unknown provider: {provider}")

    merged = {**tokens, **new_tokens, "obtained_at": datetime.now().isoformat()}
    save_tokens(provider, merged)
    logger.info(f"Token refreshed for {provider}")
    return merged


async def _refresh_gmail(refresh_token: str, tokens: dict, os) -> dict:
    async with httpx.AsyncClient(timeout=15) as client:
        r = await client.post(GMAIL_TOKEN_URL, data={
            "grant_type": "refresh_token",
            "refresh_token": refresh_token,
            "client_id": os.getenv("GMAIL_CLIENT_ID", ""),
            "client_secret": os.getenv("GMAIL_CLIENT_SECRET", ""),
        })
    if r.status_code != 200:
        raise RuntimeError(f"Gmail refresh failed: {r.text}")
    return r.json()


async def _refresh_outlook(refresh_token: str, tokens: dict, os) -> dict:
    async with httpx.AsyncClient(timeout=15) as client:
        r = await client.post(OUTLOOK_TOKEN_URL, data={
            "grant_type": "refresh_token",
            "refresh_token": refresh_token,
            "client_id": os.getenv("OUTLOOK_CLIENT_ID", ""),
            "client_secret": os.getenv("OUTLOOK_CLIENT_SECRET", ""),
            "scope": "Mail.Read offline_access",
        })
    if r.status_code != 200:
        raise RuntimeError(f"Outlook refresh failed: {r.text}")
    return r.json()
