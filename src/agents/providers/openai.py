import time
from typing import Optional, Dict
from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage, HumanMessage
from src.config import settings
from src.logger import logger
from src.agents.providers.base import BaseLLMProvider, LLMResponse

class OpenAIProvider(BaseLLMProvider):
    """OpenAI GPT-4o LLM Provider integration."""
    
    def __init__(self):
        if not settings.OPENAI_API_KEY:
            logger.warning("OPENAI_API_KEY is not configured in settings.")
        self.model_name = "gpt-4o"

    def _get_client(self, max_tokens: Optional[int], temperature: float) -> ChatOpenAI:
        return ChatOpenAI(
            model=self.model_name,
            api_key=settings.OPENAI_API_KEY,
            max_tokens=max_tokens or settings.MAX_TOKEN_BUDGET,
            temperature=temperature,
            timeout=settings.LLM_TIMEOUT
        )

    def get_model_name(self) -> str:
        return self.model_name

    def get_token_pricing(self) -> Dict[str, float]:
        # Pricing for GPT-4o: $5.00 / M input, $15.00 / M output
        return {"input": 5.00, "output": 15.00}

    def _extract_usage(self, response) -> tuple[int, int, int]:
        try:
            metadata = response.response_metadata
            token_usage = metadata.get("token_usage", {})
            prompt_tokens = token_usage.get("prompt_tokens", 0)
            completion_tokens = token_usage.get("completion_tokens", 0)
            return prompt_tokens, completion_tokens, prompt_tokens + completion_tokens
        except Exception as e:
            logger.warning(f"Failed to extract OpenAI token usage: {e}")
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
        
        logger.info(f"Sending request to OpenAI Model: {self.model_name}")
        response = client.invoke(messages)
        latency = time.time() - start_time
        
        prompt_tokens, completion_tokens, total_tokens = self._extract_usage(response)
        cost = self.calculate_cost(prompt_tokens, completion_tokens)
        
        logger.info(
            f"OpenAI Response completed. Latency: {latency:.2f}s | "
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
        
        logger.info(f"Sending async request to OpenAI Model: {self.model_name}")
        response = await client.ainvoke(messages)
        latency = time.time() - start_time
        
        prompt_tokens, completion_tokens, total_tokens = self._extract_usage(response)
        cost = self.calculate_cost(prompt_tokens, completion_tokens)
        
        logger.info(
            f"OpenAI Async Response completed. Latency: {latency:.2f}s | "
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
