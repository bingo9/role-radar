from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime config, read from env vars / .env (prefix ROLE_RADAR_)."""

    model_config = SettingsConfigDict(env_prefix="ROLE_RADAR_", env_file=".env", extra="ignore")

    # Any PydanticAI model string works: "openai:gpt-5.2", "google-gla:gemini-3-pro", ...
    model: str = "anthropic:claude-sonnet-5-5"
    # Cheaper/faster model for the writing sub-agent.
    writer_model: str = "anthropic:claude-haiku-5-5"
    max_posting_chars: int = 20_000
    logfire: bool = False


settings = Settings()
