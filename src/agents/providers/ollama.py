import time
import httpx
from typing import Optional, Dict
from src.config import settings
from src.logger import logger
from src.agents.providers.base import BaseLLMProvider, LLMResponse

class OllamaProvider(BaseLLMProvider):
    """Local Ollama LLM Provider integration."""
    
    def __init__(self):
        self.model_name = "llama3"
        self.host = settings.OLLAMA_HOST

    def get_model_name(self) -> str:
        return self.model_name

    def get_token_pricing(self) -> Dict[str, float]:
        # Local Ollama execution is free
        return {"input": 0.0, "output": 0.0}

    def _estimate_tokens(self, text: str) -> int:
        # Rough heuristic: ~4 characters per token
        return max(1, len(text) // 4)

    def generate(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        max_tokens: Optional[int] = None,
        temperature: float = 0.0
    ) -> LLMResponse:
        start_time = time.time()
        
        payload = {
            "model": self.model_name,
            "prompt": prompt,
            "stream": False,
            "options": {
                "temperature": temperature,
                "num_predict": max_tokens or settings.MAX_TOKEN_BUDGET
            }
        }
        if system_prompt:
            payload["system"] = system_prompt

        logger.info(f"Sending request to Ollama host: {self.host} with model: {self.model_name}")
        
        try:
            with httpx.Client(timeout=settings.LLM_TIMEOUT) as client:
                response = client.post(f"{self.host}/api/generate", json=payload)
                response.raise_for_status()
                data = response.json()
                content = data.get("response", "")
                
                # Ollama can provide actual token metrics
                prompt_tokens = data.get("prompt_eval_count", self._estimate_tokens(prompt))
                completion_tokens = data.get("eval_count", self._estimate_tokens(content))
                total_tokens = prompt_tokens + completion_tokens
        except Exception as e:
            logger.error(f"Ollama generation failed: {e}")
            raise

        latency = time.time() - start_time
        cost = self.calculate_cost(prompt_tokens, completion_tokens)
        
        logger.info(
            f"Ollama Response completed. Latency: {latency:.2f}s | "
            f"Tokens: {total_tokens} (In: {prompt_tokens}, Out: {completion_tokens}) | Cost: ${cost:.6f}"
        )
        
        return LLMResponse(
            content=content,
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
        
        payload = {
            "model": self.model_name,
            "prompt": prompt,
            "stream": False,
            "options": {
                "temperature": temperature,
                "num_predict": max_tokens or settings.MAX_TOKEN_BUDGET
            }
        }
        if system_prompt:
            payload["system"] = system_prompt

        logger.info(f"Sending async request to Ollama host: {self.host} with model: {self.model_name}")
        
        try:
            async with httpx.AsyncClient(timeout=settings.LLM_TIMEOUT) as client:
                response = await client.post(f"{self.host}/api/generate", json=payload)
                response.raise_for_status()
                data = response.json()
                content = data.get("response", "")
                
                prompt_tokens = data.get("prompt_eval_count", self._estimate_tokens(prompt))
                completion_tokens = data.get("eval_count", self._estimate_tokens(content))
                total_tokens = prompt_tokens + completion_tokens
        except Exception as e:
            logger.error(f"Ollama async generation failed: {e}")
            raise

        latency = time.time() - start_time
        cost = self.calculate_cost(prompt_tokens, completion_tokens)
        
        logger.info(
            f"Ollama Async Response completed. Latency: {latency:.2f}s | "
            f"Tokens: {total_tokens} (In: {prompt_tokens}, Out: {completion_tokens}) | Cost: ${cost:.6f}"
        )
        
        return LLMResponse(
            content=content,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=total_tokens,
            cost=cost,
            latency=latency
        )
