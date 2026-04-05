"""Factory for creating AI clients based on configuration."""

from __future__ import annotations

from videomaker.ai.base import AIClient
from videomaker.config import AIProvider, AIProviderConfig


def create_ai_client(config: AIProviderConfig) -> AIClient:
    """Create an AI client from config."""
    model = config.default_model()

    if config.provider == AIProvider.CLAUDE_CODE:
        from videomaker.ai.claude_code_client import ClaudeCodeClient
        return ClaudeCodeClient(model=model)

    # API-based providers require a key
    if not config.api_key:
        raise ValueError(
            f"API key required for provider '{config.provider.value}'. "
            f"Set --ai-key or VIDEOMAKER_AI__API_KEY environment variable."
        )

    if config.provider == AIProvider.CLAUDE:
        from videomaker.ai.claude_client import ClaudeClient
        return ClaudeClient(api_key=config.api_key, model=model)

    if config.provider == AIProvider.OPENAI:
        from videomaker.ai.openai_client import OpenAIClient
        return OpenAIClient(api_key=config.api_key, model=model)

    if config.provider == AIProvider.GEMINI:
        from videomaker.ai.gemini_client import GeminiClient
        return GeminiClient(api_key=config.api_key, model=model)

    raise ValueError(f"Unknown AI provider: {config.provider}")
