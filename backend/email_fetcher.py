"""
Email fetching via Gmail API and Microsoft Graph API.
Fetches only necessary fields (subject, sender, date, snippet, body).
"""

import base64
import logging
import re
from datetime import datetime, timedelta
from typing import Any

import httpx

logger = logging.getLogger(__name__)

GMAIL_API = "https://gmail.googleapis.com/gmail/v1"
GRAPH_API = "https://graph.microsoft.com/v1.0"


def _auth_header(tokens: dict) -> dict:
    return {"Authorization": f"Bearer {tokens['access_token']}"}


async def fetch_emails_gmail(tokens: dict, days: int = 14) -> list[dict]:
    """Fetch recent emails from Gmail using the Gmail REST API."""
    since = (datetime.now() - timedelta(days=days)).strftime("%Y/%m/%d")
    query = f"after:{since} -category:promotions -category:social"

    async with httpx.AsyncClient(timeout=30) as client:
        # Step 1: list message IDs
        resp = await client.get(
            f"{GMAIL_API}/users/me/messages",
            headers=_auth_header(tokens),
            params={"q": query, "maxResults": 50}
        )
        resp.raise_for_status()
        message_ids = [m["id"] for m in resp.json().get("messages", [])]

        if not message_ids:
            return []

        # Step 2: batch fetch message details
        emails = []
        for msg_id in message_ids[:30]:  # limit for performance
            r = await client.get(
                f"{GMAIL_API}/users/me/messages/{msg_id}",
                headers=_auth_header(tokens),
                params={"format": "full", "fields": "id,snippet,payload,internalDate"}
            )
            if r.status_code != 200:
                continue
            data = r.json()
            emails.append(_parse_gmail_message(data))

    logger.info(f"Fetched {len(emails)} emails from Gmail")
    return emails


def _parse_gmail_message(data: dict) -> dict:
    """Extract structured fields from a Gmail API message object."""
    headers = {h["name"].lower(): h["value"] for h in data.get("payload", {}).get("headers", [])}
    body = _extract_gmail_body(data.get("payload", {}))
    return {
        "id": data.get("id"),
        "subject": headers.get("subject", "(no subject)"),
        "from": headers.get("from", ""),
        "date": headers.get("date", ""),
        "snippet": data.get("snippet", ""),
        "body": body[:3000],  # limit body size sent to LLM
    }


def _extract_gmail_body(payload: dict) -> str:
    """Recursively extract plain text body from Gmail payload."""
    mime = payload.get("mimeType", "")
    if mime == "text/plain":
        data = payload.get("body", {}).get("data", "")
        if data:
            return base64.urlsafe_b64decode(data + "==").decode("utf-8", errors="ignore")
    for part in payload.get("parts", []):
        text = _extract_gmail_body(part)
        if text:
            return text
    return payload.get("snippet", "")


async def fetch_emails_outlook(tokens: dict, days: int = 14) -> list[dict]:
    """Fetch recent emails from Outlook using Microsoft Graph API."""
    since = (datetime.now() - timedelta(days=days)).strftime("%Y-%m-%dT%H:%M:%SZ")
    filter_q = f"receivedDateTime ge {since}"

    async with httpx.AsyncClient(timeout=30) as client:
        resp = await client.get(
            f"{GRAPH_API}/me/messages",
            headers=_auth_header(tokens),
            params={
                "$filter": filter_q,
                "$top": 30,
                "$select": "id,subject,from,receivedDateTime,bodyPreview,body",
                "$orderby": "receivedDateTime desc",
            }
        )
        resp.raise_for_status()
        messages = resp.json().get("value", [])

    emails = [_parse_outlook_message(m) for m in messages]
    logger.info(f"Fetched {len(emails)} emails from Outlook")
    return emails


def _parse_outlook_message(msg: dict) -> dict:
    """Extract structured fields from a Graph API message object."""
    body_content = msg.get("body", {}).get("content", "")
    # Strip HTML tags
    body_text = re.sub(r"<[^>]+>", " ", body_content)
    body_text = re.sub(r"\s+", " ", body_text).strip()
    return {
        "id": msg.get("id"),
        "subject": msg.get("subject", "(no subject)"),
        "from": msg.get("from", {}).get("emailAddress", {}).get("address", ""),
        "date": msg.get("receivedDateTime", ""),
        "snippet": msg.get("bodyPreview", ""),
        "body": body_text[:3000],
    }
