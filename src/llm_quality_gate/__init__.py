"""llm-quality-gate: smoke test semântico para LLMs self-hosted."""

from llm_quality_gate.checks import ALL_CHECKS, ChatClient, CheckResult
from llm_quality_gate.client import OpenAICompatClient

__all__ = ["ALL_CHECKS", "ChatClient", "CheckResult", "OpenAICompatClient", "main"]


def main() -> None:
    from llm_quality_gate.cli import app

    app()
