from __future__ import annotations

import logging
import uuid
from pathlib import Path
from typing import Protocol

import structlog

from grok_images.domain.models import GenerationRequest, GenerationResult
from grok_images.structlog_context_types import StructlogContextTokens
from grok_images.errors import InputValidationError

logger = logging.getLogger(__name__)


class I2IClient(Protocol):
    """i2i API クライアント抽象."""

    def generate_image_to_image(self, request: GenerationRequest) -> GenerationResult:
        """i2i 生成を実行する."""


class GenerateI2IUseCase:
    """i2i 生成ユースケース."""

    def __init__(self, client: I2IClient) -> None:
        self._client = client

    def run(
        self,
        *,
        source_image_path: str,
        prompt: str,
        model: str = "grok-imagine-image",
        number_of_images: int = 1,
        resolution: str | None = None,
    ) -> GenerationResult:
        """入力検証後に i2i 生成を実行する."""
        normalized_prompt = prompt.strip()
        if not normalized_prompt:
            raise InputValidationError("プロンプトは必須である")

        normalized_model = model.strip()
        if normalized_model not in {"grok-imagine-image", "grok-imagine-image-pro"}:
            raise InputValidationError(
                "model は grok-imagine-image または grok-imagine-image-pro であること"
            )
        if number_of_images < 1 or number_of_images > 4:
            raise InputValidationError("number_of_images は 1 から 4 の範囲であること")
        if resolution is not None and resolution not in {"1k", "2k"}:
            raise InputValidationError("resolution は 1k または 2k であること")

        image_path = Path(source_image_path)
        if not image_path.is_file():
            raise InputValidationError("入力画像ファイルが存在しない")

        request = GenerationRequest(
            prompt=normalized_prompt,
            source_image_path=image_path,
            model=normalized_model,
            n=number_of_images,
            resolution=resolution,
        )

        current_context = structlog.contextvars.get_contextvars()
        trace_id = current_context.get("trace_id")
        if not isinstance(trace_id, str) or not trace_id:
            trace_id = uuid.uuid4().hex
        base_tokens = structlog.contextvars.bind_contextvars(
            mode="i2i", trace_id=trace_id
        )
        request_tokens: StructlogContextTokens | None = None
        try:
            logger.info("i2i 生成を開始する")
            result = self._client.generate_image_to_image(request)
            if result.request_id is not None:
                request_tokens = structlog.contextvars.bind_contextvars(
                    request_id=result.request_id
                )
            logger.info("i2i 生成が成功した", extra={"request_id": result.request_id})
            return result
        finally:
            if request_tokens is not None:
                structlog.contextvars.reset_contextvars(**request_tokens)
            structlog.contextvars.reset_contextvars(**base_tokens)
