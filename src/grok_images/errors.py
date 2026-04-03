class GrokImagesError(Exception):
    """grok_images パッケージの基底例外."""

    def __init__(self, message: str = "") -> None:
        self.message = message
        super().__init__(message)


class InputValidationError(GrokImagesError):
    """入力値が不正な場合の例外."""


class ApiAuthenticationError(GrokImagesError):
    """API 認証に失敗した場合の例外."""


class ApiInputError(GrokImagesError):
    """API への入力が不備である場合の例外."""


class ApiTemporaryError(GrokImagesError):
    """一時的な API 障害に関する例外."""


class ApiTimeoutError(GrokImagesError):
    """API 呼び出しがタイムアウトした場合の例外."""
