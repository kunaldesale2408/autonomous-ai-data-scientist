import pytest
from unittest.mock import MagicMock, AsyncMock, patch
from src.agents.providers import get_llm_provider
from src.agents.providers.base import LLMResponse
from src.agents.providers.anthropic import AnthropicProvider
from src.agents.providers.openai import OpenAIProvider
from src.agents.providers.gemini import GeminiProvider
from src.agents.providers.ollama import OllamaProvider
from src.config import settings

def test_provider_factory():
    """Test that the LLM provider factory instantiates the correct classes."""
    assert isinstance(get_llm_provider("anthropic"), AnthropicProvider)
    assert isinstance(get_llm_provider("openai"), OpenAIProvider)
    assert isinstance(get_llm_provider("gemini"), GeminiProvider)
    assert isinstance(get_llm_provider("ollama"), OllamaProvider)
    
    with pytest.raises(ValueError, match="Unsupported LLM provider"):
        get_llm_provider("unknown_provider")

def test_cost_calculation():
    """Test that cost calculations represent input/output prices correctly."""
    provider = get_llm_provider("anthropic")
    cost = provider.calculate_cost(100_000, 50_000)
    assert cost == 1.05

@patch("src.agents.providers.anthropic.ChatAnthropic")
def test_anthropic_generation(mock_chat):
    """Test Anthropic provider synchronous call mocking."""
    mock_instance = MagicMock()
    mock_response = MagicMock()
    mock_response.content = "Hello from Anthropic mock"
    mock_response.response_metadata = {
        "usage": {
            "input_tokens": 10,
            "output_tokens": 20
        }
    }
    mock_instance.invoke.return_value = mock_response
    mock_chat.return_value = mock_instance

    provider = get_llm_provider("anthropic")
    response = provider.generate("Hi")
    
    assert response.content == "Hello from Anthropic mock"
    assert response.prompt_tokens == 10
    assert response.completion_tokens == 20
    assert response.total_tokens == 30
    assert response.cost > 0

@patch("src.agents.providers.anthropic.ChatAnthropic")
@pytest.mark.asyncio
async def test_anthropic_async_generation(mock_chat):
    """Test Anthropic provider asynchronous call mocking."""
    mock_instance = MagicMock()
    mock_response = MagicMock()
    mock_response.content = "Hello from Anthropic async mock"
    mock_response.response_metadata = {
        "usage": {
            "input_tokens": 15,
            "output_tokens": 25
        }
    }
    mock_instance.ainvoke = AsyncMock(return_value=mock_response)
    mock_chat.return_value = mock_instance

    provider = get_llm_provider("anthropic")
    response = await provider.generate_async("Hi")
    
    assert response.content == "Hello from Anthropic async mock"
    assert response.prompt_tokens == 15
    assert response.completion_tokens == 25
    assert response.total_tokens == 40
    assert response.cost > 0

@patch("src.agents.providers.openai.ChatOpenAI")
def test_openai_generation(mock_chat):
    """Test OpenAI provider synchronous call mocking."""
    mock_instance = MagicMock()
    mock_response = MagicMock()
    mock_response.content = "Hello from OpenAI mock"
    mock_response.response_metadata = {
        "token_usage": {
            "prompt_tokens": 10,
            "completion_tokens": 20
        }
    }
    mock_instance.invoke.return_value = mock_response
    mock_chat.return_value = mock_instance

    provider = get_llm_provider("openai")
    response = provider.generate("Hi")
    
    assert response.content == "Hello from OpenAI mock"
    assert response.prompt_tokens == 10
    assert response.completion_tokens == 20
    assert response.cost > 0

@patch("src.agents.providers.openai.ChatOpenAI")
@pytest.mark.asyncio
async def test_openai_async_generation(mock_chat):
    """Test OpenAI provider asynchronous call mocking."""
    mock_instance = MagicMock()
    mock_response = MagicMock()
    mock_response.content = "Hello from OpenAI async mock"
    mock_response.response_metadata = {
        "token_usage": {
            "prompt_tokens": 15,
            "completion_tokens": 25
        }
    }
    mock_instance.ainvoke = AsyncMock(return_value=mock_response)
    mock_chat.return_value = mock_instance

    provider = get_llm_provider("openai")
    response = await provider.generate_async("Hi")
    
    assert response.content == "Hello from OpenAI async mock"
    assert response.prompt_tokens == 15
    assert response.completion_tokens == 25
    assert response.cost > 0

@patch("src.agents.providers.gemini.ChatGoogleGenerativeAI")
def test_gemini_generation(mock_chat):
    """Test Gemini provider synchronous call mocking."""
    mock_instance = MagicMock()
    mock_response = MagicMock()
    mock_response.content = "Hello from Gemini mock"
    mock_response.response_metadata = {
        "usage_metadata": {
            "prompt_token_count": 10,
            "candidates_token_count": 20
        }
    }
    mock_instance.invoke.return_value = mock_response
    mock_chat.return_value = mock_instance

    provider = get_llm_provider("gemini")
    response = provider.generate("Hi")
    
    assert response.content == "Hello from Gemini mock"
    assert response.prompt_tokens == 10
    assert response.completion_tokens == 20
    assert response.cost > 0

@patch("src.agents.providers.gemini.ChatGoogleGenerativeAI")
def test_gemini_list_content_and_usage_metadata(mock_chat):
    """Newer Gemini models return content blocks and standard usage_metadata."""
    mock_instance = MagicMock()
    mock_response = MagicMock()
    mock_response.content = [
        {"type": "text", "text": '{"problem_type": ', "extras": {"signature": "abc"}},
        {"type": "text", "text": '"classification"}'},
    ]
    mock_response.usage_metadata = {"input_tokens": 12, "output_tokens": 8, "total_tokens": 20}
    mock_instance.invoke.return_value = mock_response
    mock_chat.return_value = mock_instance

    provider = get_llm_provider("gemini")
    response = provider.generate("Hi")

    assert response.content == '{"problem_type": "classification"}'
    assert response.prompt_tokens == 12
    assert response.completion_tokens == 8
    assert provider.get_model_name() == settings.GEMINI_MODEL

@patch("src.agents.providers.gemini.ChatGoogleGenerativeAI")
@pytest.mark.asyncio
async def test_gemini_async_generation(mock_chat):
    """Test Gemini provider asynchronous call mocking."""
    mock_instance = MagicMock()
    mock_response = MagicMock()
    mock_response.content = "Hello from Gemini async mock"
    mock_response.response_metadata = {
        "usage_metadata": {
            "prompt_token_count": 15,
            "candidates_token_count": 25
        }
    }
    mock_instance.ainvoke = AsyncMock(return_value=mock_response)
    mock_chat.return_value = mock_instance

    provider = get_llm_provider("gemini")
    response = await provider.generate_async("Hi")
    
    assert response.content == "Hello from Gemini async mock"
    assert response.prompt_tokens == 15
    assert response.completion_tokens == 25
    assert response.cost > 0

@patch("httpx.Client")
def test_ollama_generation(mock_client):
    """Test Ollama provider synchronous call mocking."""
    mock_response = MagicMock()
    mock_response.json.return_value = {
        "response": "Hello from Ollama mock",
        "prompt_eval_count": 12,
        "eval_count": 24
    }
    mock_response.raise_for_status = MagicMock()
    
    mock_client_instance = MagicMock()
    mock_client_instance.post.return_value = mock_response
    mock_client.return_value.__enter__.return_value = mock_client_instance

    provider = get_llm_provider("ollama")
    response = provider.generate("Hi")
    
    assert response.content == "Hello from Ollama mock"
    assert response.prompt_tokens == 12
    assert response.completion_tokens == 24
    assert response.cost == 0.0

@patch("httpx.AsyncClient")
@pytest.mark.asyncio
async def test_ollama_async_generation(mock_client):
    """Test Ollama provider asynchronous call mocking."""
    mock_response = MagicMock()
    mock_response.json.return_value = {
        "response": "Hello from Ollama async mock",
        "prompt_eval_count": 14,
        "eval_count": 28
    }
    mock_response.raise_for_status = MagicMock()
    
    mock_client_instance = MagicMock()
    mock_client_instance.post = AsyncMock(return_value=mock_response)
    mock_client.return_value.__aenter__.return_value = mock_client_instance

    provider = get_llm_provider("ollama")
    response = await provider.generate_async("Hi")
    
    assert response.content == "Hello from Ollama async mock"
    assert response.prompt_tokens == 14
    assert response.completion_tokens == 28
    assert response.cost == 0.0
