"""
Secure local token storage using Fernet symmetric encryption.
Tokens are AES-128-CBC encrypted at rest on your disk.
Key is derived from a machine-local secret stored in ~/.email_agent_key
"""

import os
import json
import base64
import logging
from datetime import datetime, timedelta
from pathlib import Path

logger = logging.getLogger(__name__)

DATA_DIR = Path(__file__).parent.parent / "data"
DATA_DIR.mkdir(exist_ok=True)

KEY_FILE = Path.home() / ".email_agent_key"


def _get_or_create_key() -> bytes:
    """Load or generate the encryption key (stored in home dir, not in project)."""
    if KEY_FILE.exists():
        key_b64 = KEY_FILE.read_text().strip()
        return base64.urlsafe_b64decode(key_b64)
    else:
        from cryptography.fernet import Fernet
        key = Fernet.generate_key()
        KEY_FILE.write_text(base64.urlsafe_b64encode(key).decode())
        KEY_FILE.chmod(0o600)  # Owner read/write only
        logger.info(f"Generated new encryption key at {KEY_FILE}")
        return key


def _get_fernet():
    from cryptography.fernet import Fernet
    key = _get_or_create_key()
    return Fernet(key)


def save_tokens(provider: str, tokens: dict):
    """Encrypt and save tokens to disk."""
    fernet = _get_fernet()
    plaintext = json.dumps(tokens).encode()
    ciphertext = fernet.encrypt(plaintext)
    token_file = DATA_DIR / f"{provider}_tokens.enc"
    token_file.write_bytes(ciphertext)
    token_file.chmod(0o600)
    logger.info(f"Tokens for {provider} saved (encrypted).")


def load_tokens(provider: str) -> dict | None:
    """Decrypt and load tokens from disk."""
    token_file = DATA_DIR / f"{provider}_tokens.enc"
    if not token_file.exists():
        return None
    try:
        fernet = _get_fernet()
        ciphertext = token_file.read_bytes()
        plaintext = fernet.decrypt(ciphertext)
        return json.loads(plaintext.decode())
    except Exception as e:
        logger.error(f"Failed to decrypt tokens for {provider}: {e}")
        return None


def delete_tokens(provider: str):
    """Securely delete tokens file."""
    token_file = DATA_DIR / f"{provider}_tokens.enc"
    if token_file.exists():
        # Overwrite with zeros before deleting
        size = token_file.stat().st_size
        token_file.write_bytes(b"\x00" * size)
        token_file.unlink()
        logger.info(f"Tokens for {provider} deleted.")


def is_token_valid(tokens: dict) -> bool:
    """Check if access token is still valid (not expired)."""
    obtained_at_str = tokens.get("obtained_at")
    expires_in = tokens.get("expires_in", 3600)
    if not obtained_at_str:
        return False
    obtained_at = datetime.fromisoformat(obtained_at_str)
    expiry = obtained_at + timedelta(seconds=int(expires_in) - 60)  # 60s buffer
    return datetime.now() < expiry


def get_connected_providers() -> list[str]:
    """Return list of providers with valid stored tokens."""
    providers = []
    for provider in ["gmail", "outlook"]:
        tokens = load_tokens(provider)
        if tokens:
            providers.append(provider)
    return providers
