"""Domain exceptions for the Customer Support Copilot service."""


class CopilotError(Exception):
    """Base exception for all application-level errors."""


class ConfigurationError(CopilotError):
    """Raised when required service or provider configuration is missing or invalid."""


class LLMTimeoutError(CopilotError):
    """Raised when an LLM provider request exceeds the configured timeout."""


class LLMProviderError(CopilotError):
    """Raised when an LLM provider fails after retries or returns an error response."""


class VectorStoreError(CopilotError):
    """Raised when ChromaDB initialization, indexing, or retrieval fails."""


class OrderDatabaseError(CopilotError):
    """Raised when SQLite order database initialization or querying fails."""
