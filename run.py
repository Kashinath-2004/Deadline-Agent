#!/usr/bin/env python3
"""
Deadline Agent - One-click launcher
Run: python run.py
"""

import subprocess
import sys
import os
from pathlib import Path

ROOT = Path(__file__).parent
BACKEND = ROOT / "backend"
ENV_FILE = ROOT / ".env"
ENV_EXAMPLE = ROOT / ".env.example"


def check_env():
    if not ENV_FILE.exists():
        print("⚠️  No .env file found.")
        print(f"   Copy .env.example → .env and fill in your credentials:\n")
        print(f"   cp .env.example .env\n")
        if ENV_EXAMPLE.exists():
            print("   Then edit .env with your Gmail/Outlook client IDs.\n")
        ans = input("   Continue anyway (keyword fallback mode)? [y/N]: ").strip().lower()
        if ans != "y":
            sys.exit(0)


def check_python():
    if sys.version_info < (3, 10):
        print("❌ Python 3.10+ required. Current:", sys.version)
        sys.exit(1)
    print(f"✅ Python {sys.version.split()[0]}")


def install_deps():
    req = BACKEND / "requirements.txt"
    print("📦 Installing dependencies...")
    result = subprocess.run(
        [sys.executable, "-m", "pip", "install", "-r", str(req), "-q"],
        cwd=str(BACKEND)
    )
    if result.returncode != 0:
        print("❌ Failed to install dependencies.")
        sys.exit(1)
    print("✅ Dependencies installed")


def check_ollama():
    import urllib.request
    try:
        urllib.request.urlopen("http://localhost:11434/api/tags", timeout=2)
        print("✅ Ollama is running")
    except Exception:
        print("⚠️  Ollama not detected at localhost:11434")
        print("   Install from https://ollama.com and run:")
        print("   ollama serve")
        print("   ollama pull llama3")
        print("   (App will use keyword fallback until Ollama is started)\n")


def start_server():
    print("\n🚀 Starting Deadline Agent at http://localhost:8000\n")
    print("   Press Ctrl+C to stop\n")
    print("─" * 48)
    os.chdir(str(BACKEND))
    os.execvp(
        sys.executable,
        [sys.executable, "-m", "uvicorn", "main:app",
         "--host", "127.0.0.1", "--port", "8000", "--reload"]
    )


if __name__ == "__main__":
    print("\n📬 Deadline Agent\n" + "─" * 48)
    check_python()
    check_env()
    install_deps()
    check_ollama()
    start_server()
