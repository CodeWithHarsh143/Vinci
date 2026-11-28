from vinci.core.exceptions import LLMAPIError


class LLMError(LLMAPIError):
    """Base for all domain LLM failures."""


class ProviderError(LLMError):
    retryable = False

    def __init__(self, provider: str, message: str | None = None):
        self.provider = provider
        super().__init__(message or f"{type(self).__name__} ({provider})")


class ProviderUnavailable(ProviderError):
    retryable = True  # 5xx, timeout, connection


class RateLimited(ProviderError):
    retryable = True  # 429


class AuthFailed(ProviderError):
    retryable = False  # 401/403


class RequestRejected(LLMError):
    retryable = False  # 400


class ContextWindowExceeded(LLMError):
    retryable = False


class InvalidResponse(LLMError):
    retryable = True  # bad JSON / bad tool args


class AllProvidersFailed(LLMError):
    pass  # reserved for fallback
