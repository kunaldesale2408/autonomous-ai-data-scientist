# Providers Package
from src.agents.providers.base import BaseLLMProvider, LLMResponse
from src.agents.providers.anthropic import AnthropicProvider
from src.agents.providers.gemini import GeminiProvider
from src.agents.providers.openai import OpenAIProvider
from src.agents.providers.ollama import OllamaProvider

def get_llm_provider(provider_name: str) -> BaseLLMProvider:
    """Factory to retrieve LLM provider dynamically based on config."""
    provider_name = provider_name.lower().strip()
    if provider_name == "anthropic":
        return AnthropicProvider()
    elif provider_name == "openai":
        return OpenAIProvider()
    elif provider_name == "gemini":
        return GeminiProvider()
    elif provider_name == "ollama":
        return OllamaProvider()
    else:
        raise ValueError(f"Unsupported LLM provider: {provider_name}")
