import time
from abc import ABC, abstractmethod
from typing import Optional, Dict
from pydantic import BaseModel, Field

class LLMResponse(BaseModel):
    content: str
    prompt_tokens: int = Field(default=0)
    completion_tokens: int = Field(default=0)
    total_tokens: int = Field(default=0)
    cost: float = Field(default=0.0)
    latency: float = Field(default=0.0)

class BaseLLMProvider(ABC):
    """Abstract base class for all LLM providers, defining the standard interface."""
    
    @abstractmethod
    def get_model_name(self) -> str:
        """Get the model name used by the provider."""
        pass
        
    @abstractmethod
    def generate(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        max_tokens: Optional[int] = None,
        temperature: float = 0.0
    ) -> LLMResponse:
        """Synchronously generate text response from the LLM."""
        pass

    @abstractmethod
    async def generate_async(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        max_tokens: Optional[int] = None,
        temperature: float = 0.0
    ) -> LLMResponse:
        """Asynchronously generate text response from the LLM."""
        pass

    def calculate_cost(self, prompt_tokens: int, completion_tokens: int) -> float:
        """Calculate the USD cost of the call based on token usage rules."""
        pricing = self.get_token_pricing()
        input_cost = (prompt_tokens / 1_000_000) * pricing["input"]
        output_cost = (completion_tokens / 1_000_000) * pricing["output"]
        return round(input_cost + output_cost, 6)

    @abstractmethod
    def get_token_pricing(self) -> Dict[str, float]:
        """Get per-million token pricing in USD for 'input' and 'output'."""
        pass
