import time
from typing import Optional, Dict
from langchain_anthropic import ChatAnthropic
from langchain_core.messages import SystemMessage, HumanMessage
from src.config import settings
from src.logger import logger
from src.agents.providers.base import BaseLLMProvider, LLMResponse

class AnthropicProvider(BaseLLMProvider):
    """Anthropic Claude LLM Provider integration."""
    
    def __init__(self):
        if not settings.ANTHROPIC_API_KEY:
            logger.warning("ANTHROPIC_API_KEY is not configured in settings.")
        self.model_name = "claude-3-5-sonnet-20240620"
        self._client = None

    def _get_client(self, max_tokens: Optional[int], temperature: float) -> ChatAnthropic:
        # Lazy initialization
        return ChatAnthropic(
            model=self.model_name,
            anthropic_api_key=settings.ANTHROPIC_API_KEY,
            max_tokens_to_sample=max_tokens or settings.MAX_TOKEN_BUDGET,
            temperature=temperature,
            timeout=settings.LLM_TIMEOUT
        )

    def get_model_name(self) -> str:
        return self.model_name

    def get_token_pricing(self) -> Dict[str, float]:
        # Pricing for Claude 3.5 Sonnet: $3.00 / M input, $15.00 / M output
        return {"input": 3.00, "output": 15.00}

    def _extract_usage(self, response) -> tuple[int, int, int]:
        try:
            metadata = response.response_metadata
            usage = metadata.get("usage", {})
            prompt_tokens = usage.get("input_tokens", 0)
            completion_tokens = usage.get("output_tokens", 0)
            return prompt_tokens, completion_tokens, prompt_tokens + completion_tokens
        except Exception as e:
            logger.warning(f"Failed to extract Anthropic token usage: {e}")
            # Rough fallback estimate: ~4 chars per token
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
        
        logger.info(f"Sending request to Anthropic Model: {self.model_name}")
        response = client.invoke(messages)
        latency = time.time() - start_time
        
        prompt_tokens, completion_tokens, total_tokens = self._extract_usage(response)
        cost = self.calculate_cost(prompt_tokens, completion_tokens)
        
        logger.info(
            f"Anthropic Response completed. Latency: {latency:.2f}s | "
            f"Tokens: {total_tokens} (In: {prompt_tokens}, Out: {completion_tokens}) | Cost: ${cost:.6f}"
        )
        
        return LLMResponse(
            content=response.content,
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
        
        logger.info(f"Sending async request to Anthropic Model: {self.model_name}")
        response = await client.ainvoke(messages)
        latency = time.time() - start_time
        
        prompt_tokens, completion_tokens, total_tokens = self._extract_usage(response)
        cost = self.calculate_cost(prompt_tokens, completion_tokens)
        
        logger.info(
            f"Anthropic Async Response completed. Latency: {latency:.2f}s | "
            f"Tokens: {total_tokens} (In: {prompt_tokens}, Out: {completion_tokens}) | Cost: ${cost:.6f}"
        )
        
        return LLMResponse(
            content=response.content,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=total_tokens,
            cost=cost,
            latency=latency
        )
