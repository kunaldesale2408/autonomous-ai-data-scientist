import pytest
import asyncio
from typing import Optional
from unittest.mock import patch, MagicMock
from src.agents.base import BaseAgent
from src.agents.state import PipelineState

class DummySuccessAgent(BaseAgent):
    """Dummy agent that executes successfully."""
    async def _execute(self, state: PipelineState) -> PipelineState:
        state["eda_report"] = {"success": True}
        return state

class DummyFailureAgent(BaseAgent):
    """Dummy agent that consistently raises an exception."""
    async def _execute(self, state: PipelineState) -> PipelineState:
        raise ValueError("Simulated Execution Failure")

class DummyTimeoutAgent(BaseAgent):
    """Dummy agent that sleeps longer than its timeout."""
    async def _execute(self, state: PipelineState) -> PipelineState:
        await asyncio.sleep(2)
        return state

@pytest.mark.asyncio
async def test_dummy_agent_success(mock_pipeline_state):
    """Verify that a successful agent run updates state correctly."""
    agent = DummySuccessAgent(name="SuccessAgent")
    result = await agent.run(mock_pipeline_state)
    
    assert result["status"] == "completed"
    assert result["eda_report"] == {"success": True}
    assert len(result["errors"]) == 0

@pytest.mark.asyncio
async def test_dummy_agent_failure(mock_pipeline_state):
    """Verify that agent failure is caught, logged, and marked in state."""
    agent = DummyFailureAgent(name="FailureAgent")
    # Execute run
    result = await agent.run(mock_pipeline_state)
    
    assert result["status"] == "failed"
    assert len(result["errors"]) > 0
    assert any("Simulated Execution Failure" in err for err in result["errors"])

@pytest.mark.asyncio
async def test_dummy_agent_timeout(mock_pipeline_state):
    """Verify that agent timeout is handled gracefully."""
    # Set timeout extremely small (0.1s)
    agent = DummyTimeoutAgent(name="TimeoutAgent", timeout=1)
    # We patch the timeout to be 0.1s to fail quickly in tests
    agent.timeout = 0.1
    
    result = await agent.run(mock_pipeline_state)

    assert result["status"] == "failed"
    assert len(result["errors"]) > 0
    assert any("timed out" in err for err in result["errors"])


class CountingTimeoutAgent(BaseAgent):
    """Counts attempts; every attempt overruns the timeout."""
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.attempts = 0

    async def _execute(self, state: PipelineState) -> PipelineState:
        self.attempts += 1
        await asyncio.sleep(2)
        return state


@pytest.mark.asyncio
@pytest.mark.parametrize("retry_on_timeout,expected_attempts", [(True, 3), (False, 1)])
async def test_agent_retry_on_timeout_flag(mock_pipeline_state, retry_on_timeout, expected_attempts):
    """Agents retry timeouts by default; agents with retry_on_timeout=False fail after one attempt."""
    agent = CountingTimeoutAgent(name="CountingTimeoutAgent", timeout=1)
    agent.timeout = 0.05
    agent.retry_on_timeout = retry_on_timeout

    result = await agent.run(mock_pipeline_state)

    assert result["status"] == "failed"
    assert agent.attempts == expected_attempts


def test_training_agent_uses_training_timeout_without_retry():
    """The training agent takes TRAINING_TIMEOUT from settings and never retries a timeout."""
    from src.agents.training import ModelTrainingAgent
    from src.config import settings

    agent = ModelTrainingAgent()
    assert agent.timeout == settings.TRAINING_TIMEOUT
    assert agent.retry_on_timeout is False
