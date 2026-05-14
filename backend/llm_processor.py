"""
Local LLM processing via Ollama (100% offline).
Extracts deadlines, priorities, and summaries from email content.
"""

import json
import logging
import re
from datetime import datetime
from typing import Any

import httpx

logger = logging.getLogger(__name__)

OLLAMA_URL = "http://localhost:11434/api/generate"
MODEL = "llama3"  # Change to "mistral" or "phi3" etc. as available


SYSTEM_PROMPT = """You are an intelligent email assistant. Your task is to analyze email content and extract:
1. Deadlines or due dates (assignments, submissions, meetings, events, payments, etc.)
2. A concise 1-2 sentence summary of the email
3. Priority level: HIGH, MEDIUM, or LOW
4. Category: DEADLINE, REMINDER, MEETING, TASK, INFO, or OTHER

Respond ONLY with valid JSON. No extra text. Format:
{
  "summary": "...",
  "priority": "HIGH|MEDIUM|LOW",
  "category": "DEADLINE|REMINDER|MEETING|TASK|INFO|OTHER",
  "deadline": {
    "found": true|false,
    "date_text": "exact date/time string from email or null",
    "date_iso": "ISO 8601 date if parseable, else null",
    "description": "what the deadline is for"
  },
  "action_required": true|false,
  "key_info": ["bullet point 1", "bullet point 2"]
}"""


async def analyze_emails_with_ollama(emails: list[dict]) -> list[dict]:
    """
    Process each email through local Ollama LLM.
    Returns enriched email objects with deadlines and summaries.
    """
    results = []
    for email in emails:
        try:
            analysis = await analyze_single_email(email)
            results.append({**email, "analysis": analysis})
        except Exception as e:
            logger.warning(f"Failed to analyze email '{email.get('subject')}': {e}")
            results.append({**email, "analysis": _fallback_analysis(email)})
    return results


async def analyze_single_email(email: dict) -> dict:
    """Send one email to Ollama for analysis."""
    content = f"""Subject: {email['subject']}
From: {email['from']}
Date: {email['date']}

{email.get('body') or email.get('snippet', '')}"""

    payload = {
        "model": MODEL,
        "prompt": content,
        "system": SYSTEM_PROMPT,
        "stream": False,
        "options": {
            "temperature": 0.1,  # Low temp for consistent structured output
            "num_predict": 512,
        }
    }

    async with httpx.AsyncClient(timeout=60) as client:
        resp = await client.post(OLLAMA_URL, json=payload)
        resp.raise_for_status()
        response_text = resp.json().get("response", "")

    return _parse_llm_response(response_text)


def _parse_llm_response(text: str) -> dict:
    """Parse JSON from LLM response, with fallback for malformed output."""
    # Try to extract JSON block if surrounded by markdown fences
    match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL)
    if match:
        text = match.group(1)

    # Find first { ... } block
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if match:
        try:
            return json.loads(match.group())
        except json.JSONDecodeError:
            pass

    logger.warning("Could not parse LLM JSON response, using fallback")
    return _default_analysis_result()


def _fallback_analysis(email: dict) -> dict:
    """Simple keyword-based fallback when LLM is unavailable."""
    subject = email.get("subject", "").lower()
    body = (email.get("body") or email.get("snippet", "")).lower()
    combined = subject + " " + body

    deadline_keywords = ["deadline", "due", "submit", "by", "before", "last date", "expires", "overdue"]
    meeting_keywords = ["meeting", "call", "zoom", "teams", "schedule", "invite", "rsvp"]
    urgent_keywords = ["urgent", "asap", "immediately", "critical", "important", "action required"]

    found_deadline = any(k in combined for k in deadline_keywords)
    is_meeting = any(k in combined for k in meeting_keywords)
    is_urgent = any(k in combined for k in urgent_keywords)

    category = "MEETING" if is_meeting else ("DEADLINE" if found_deadline else "INFO")
    priority = "HIGH" if is_urgent else ("MEDIUM" if found_deadline else "LOW")

    return {
        "summary": email.get("snippet", "No summary available")[:200],
        "priority": priority,
        "category": category,
        "deadline": {
            "found": found_deadline,
            "date_text": None,
            "date_iso": None,
            "description": "Possible deadline detected" if found_deadline else None
        },
        "action_required": is_urgent or found_deadline,
        "key_info": [],
        "_fallback": True
    }


def _default_analysis_result() -> dict:
    return {
        "summary": "Could not analyze this email.",
        "priority": "LOW",
        "category": "INFO",
        "deadline": {"found": False, "date_text": None, "date_iso": None, "description": None},
        "action_required": False,
        "key_info": [],
        "_error": True
    }
