import os
from src.config import Settings

def test_settings_load():
    """Verify that settings default to testing values."""
    settings = Settings()
    assert settings.ENVIRONMENT == "testing"
    assert settings.LLM_PROVIDER == "ollama"
    assert settings.DATABASE_URL.startswith("sqlite+aiosqlite://")
