"""Claude Code provider — uses Claude Pro/Max subscription via the stored OAuth token.

Reads the OAuth token from macOS Keychain (where Claude Code stores it)
and uses it directly with the Anthropic API. No separate API key needed.
"""

from __future__ import annotations

import json
import platform
import subprocess
from pathlib import Path

from videomaker.ai.claude_client import ClaudeClient


def _read_oauth_token() -> str:
    """Read Claude Code's OAuth token from the system credential store."""
    system = platform.system()

    if system == "Darwin":
        # macOS Keychain
        result = subprocess.run(
            ["security", "find-generic-password", "-s", "Claude Code-credentials", "-w"],
            capture_output=True,
            text=True,
        )
        if result.returncode != 0:
            raise RuntimeError(
                "Could not read Claude Code credentials from Keychain.\n"
                "Make sure you're logged into Claude Code: run 'claude' and complete login."
            )
        data = json.loads(result.stdout.strip())
        token = data.get("claudeAiOauth", {}).get("accessToken", "")

    elif system == "Linux":
        # Try secret-tool (GNOME Keyring)
        result = subprocess.run(
            ["secret-tool", "lookup", "service", "Claude Code-credentials"],
            capture_output=True,
            text=True,
        )
        if result.returncode != 0:
            raise RuntimeError(
                "Could not read Claude Code credentials.\n"
                "Make sure you're logged into Claude Code: run 'claude' and complete login."
            )
        data = json.loads(result.stdout.strip())
        token = data.get("claudeAiOauth", {}).get("accessToken", "")

    elif system == "Windows":
        # Try Windows Credential Manager via PowerShell
        ps_cmd = (
            "[System.Text.Encoding]::UTF8.GetString("
            "(Get-StoredCredential -Target 'Claude Code-credentials').Password)"
        )
        result = subprocess.run(
            ["powershell", "-Command", ps_cmd],
            capture_output=True,
            text=True,
        )
        if result.returncode != 0:
            raise RuntimeError(
                "Could not read Claude Code credentials.\n"
                "Make sure you're logged into Claude Code: run 'claude' and complete login."
            )
        data = json.loads(result.stdout.strip())
        token = data.get("claudeAiOauth", {}).get("accessToken", "")

    else:
        raise RuntimeError(f"Unsupported platform: {system}")

    if not token:
        raise RuntimeError(
            "Claude Code OAuth token not found.\n"
            "Make sure you're logged into Claude Code: run 'claude' and complete login."
        )

    return token


class ClaudeCodeClient(ClaudeClient):
    """Claude client that auto-reads the OAuth token from Claude Code's login.

    Inherits all methods from ClaudeClient — same API, same quality,
    just uses your Pro/Max subscription instead of a separate API key.
    """

    def __init__(self, model: str = ""):
        token = _read_oauth_token()
        super().__init__(
            api_key=token,
            model=model or "claude-sonnet-4-20250514",
        )
