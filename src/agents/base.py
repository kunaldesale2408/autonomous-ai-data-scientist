import asyncio
import time
from abc import ABC, abstractmethod
from typing import List, Optional
from tenacity import retry, retry_if_exception, stop_after_attempt, wait_exponential, before_sleep_log
from src.agents.state import PipelineState
from src.agents.providers import get_llm_provider
from src.logger import logger
from src.config import settings

class BaseAgent(ABC):
    """Base class for all pipeline agents, implementing retry logic and timeout controls."""

    # Subclasses whose work is slow and deterministic can disable retrying after a timeout
    retry_on_timeout: bool = True

    def __init__(self, name: str, timeout: Optional[int] = None):
        self.name = name
        self.timeout = timeout or settings.LLM_TIMEOUT
        self.llm = get_llm_provider(settings.LLM_PROVIDER)
        logger.info(f"Agent '{self.name}' initialized using provider: {self.llm.get_model_name()}")

    @abstractmethod
    async def _execute(self, state: PipelineState) -> PipelineState:
        """Internal execution method implemented by subclass agents."""
        pass

    async def run(self, state: PipelineState) -> PipelineState:
        """Execute agent task with built-in retry logic, timeouts, and state management."""
        logger.info(f"[{self.name}] Starting execution for Session ID: {state.get('session_id')}")
        state["status"] = "running"
        
        # Define retry wrapper dynamically to capture logs correctly
        def should_retry(exc: BaseException) -> bool:
            if isinstance(exc, asyncio.TimeoutError):
                return self.retry_on_timeout
            return True

        @retry(
            retry=retry_if_exception(should_retry),
            stop=stop_after_attempt(3),
            wait=wait_exponential(multiplier=1, min=2, max=10),
            before_sleep=before_sleep_log(logger, "WARNING"),
            reraise=True
        )
        async def execute_with_retry():
            # Apply asyncio.timeout for strict service agreements
            async with asyncio.timeout(self.timeout):
                return await self._execute(state)

        start_time = time.time()
        try:
            state = await execute_with_retry()
            state["status"] = "completed"
            logger.info(f"[{self.name}] Successfully completed in {time.time() - start_time:.2f}s")
        except asyncio.TimeoutError as e:
            err_msg = f"Agent '{self.name}' execution timed out after {self.timeout}s."
            logger.error(f"[{self.name}] Timeout Error: {err_msg}")
            state["errors"].append(err_msg)
            state["status"] = "failed"
        except Exception as e:
            err_msg = f"Agent '{self.name}' failed with exception: {type(e).__name__}: {str(e)}"
            logger.exception(f"[{self.name}] Fatal Error: {err_msg}")
            state["errors"].append(err_msg)
            state["status"] = "failed"
            
        return state
