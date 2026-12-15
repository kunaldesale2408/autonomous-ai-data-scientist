import time
from typing import Optional, Dict
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import SystemMessage, HumanMessage
from src.config import settings
from src.logger import logger
from src.agents.providers.base import BaseLLMProvider, LLMResponse

# USD per 1M tokens (input, output), used only for cost logging. Unknown models
# fall back to the Flash rate; check https://ai.google.dev/gemini-api/docs/pricing.
GEMINI_PRICING = {
    "gemini-3.8-flash": (1.50, 7.50),
    "gemini-3.5-flash-lite": (0.10, 0.40),
}
DEFAULT_GEMINI_PRICING = GEMINI_PRICING["gemini-3.8-flash"]

def _content_to_text(content) -> str:
    """Newer Gemini models may return a list of content blocks instead of a plain string."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict) and block.get("type", "text") == "text":
                parts.append(block.get("text", ""))
        return "".join(parts)
    return str(content)

class GeminiProvider(BaseLLMProvider):
    """Google Gemini LLM Provider integration."""

    def __init__(self):
        if not settings.GEMINI_API_KEY:
            logger.warning("GEMINI_API_KEY is not configured in settings.")
        self.model_name = settings.GEMINI_MODEL

    def _get_client(self, max_tokens: Optional[int], temperature: float) -> ChatGoogleGenerativeAI:
        return ChatGoogleGenerativeAI(
            model=self.model_name,
            google_api_key=settings.GEMINI_API_KEY,
            max_output_tokens=max_tokens or settings.MAX_TOKEN_BUDGET,
            temperature=temperature,
            timeout=settings.LLM_TIMEOUT
        )

    def get_model_name(self) -> str:
        return self.model_name

    def get_token_pricing(self) -> Dict[str, float]:
        input_price, output_price = GEMINI_PRICING.get(self.model_name, DEFAULT_GEMINI_PRICING)
        return {"input": input_price, "output": output_price}

    def _extract_usage(self, response) -> tuple[int, int, int]:
        try:
            # Standard LangChain usage fields (langchain-google-genai >= 1.x)
            usage = getattr(response, "usage_metadata", None)
            if isinstance(usage, dict) and usage:
                prompt_tokens = usage.get("input_tokens", 0)
                completion_tokens = usage.get("output_tokens", 0)
                return prompt_tokens, completion_tokens, usage.get("total_tokens", prompt_tokens + completion_tokens)
            metadata = response.response_metadata
            # Langchain Google GenAI can return usage in response_metadata
            token_usage = metadata.get("usage_metadata", {})
            prompt_tokens = token_usage.get("prompt_token_count", 0)
            completion_tokens = token_usage.get("candidates_token_count", 0)
            return prompt_tokens, completion_tokens, prompt_tokens + completion_tokens
        except Exception as e:
            logger.warning(f"Failed to extract Gemini token usage: {e}")
            return 0, 0, 0

    def generate(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        max_tokens: Optional[int] = None,
        temperature: float = 0.0
    ) -> LLMResponse:
        start_time = time.time()
        client = self._get_client(max_tokens, temperature)
        
        messages = []
        if system_prompt:
            messages.append(SystemMessage(content=system_prompt))
        messages.append(HumanMessage(content=prompt))
        
        logger.info(f"Sending request to Gemini Model: {self.model_name}")
        response = client.invoke(messages)
        latency = time.time() - start_time
        
        prompt_tokens, completion_tokens, total_tokens = self._extract_usage(response)
        cost = self.calculate_cost(prompt_tokens, completion_tokens)
        
        logger.info(
            f"Gemini Response completed. Latency: {latency:.2f}s | "
            f"Tokens: {total_tokens} (In: {prompt_tokens}, Out: {completion_tokens}) | Cost: ${cost:.6f}"
        )
        
        return LLMResponse(
            content=_content_to_text(response.content),
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=total_tokens,
            cost=cost,
            latency=latency
        )

    async def generate_async(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        max_tokens: Optional[int] = None,
        temperature: float = 0.0
    ) -> LLMResponse:
        start_time = time.time()
        client = self._get_client(max_tokens, temperature)
        
        messages = []
        if system_prompt:
            messages.append(SystemMessage(content=system_prompt))
        messages.append(HumanMessage(content=prompt))
        
        logger.info(f"Sending async request to Gemini Model: {self.model_name}")
        response = await client.ainvoke(messages)
        latency = time.time() - start_time
        
        prompt_tokens, completion_tokens, total_tokens = self._extract_usage(response)
        cost = self.calculate_cost(prompt_tokens, completion_tokens)
        
        logger.info(
            f"Gemini Async Response completed. Latency: {latency:.2f}s | "
            f"Tokens: {total_tokens} (In: {prompt_tokens}, Out: {completion_tokens}) | Cost: ${cost:.6f}"
        )
        
        return LLMResponse(
            content=_content_to_text(response.content),
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=total_tokens,
            cost=cost,
            latency=latency
        )
