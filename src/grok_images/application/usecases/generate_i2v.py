from __future__ import annotations

import logging
import time
import uuid
from typing import Protocol

import structlog

from grok_images.domain.models import VideoGenerationRequest, VideoGenerationResult
from grok_images.structlog_context_types import StructlogContextTokens
from grok_images.errors import (
    ApiInputError,
    ApiTemporaryError,
    ApiTimeoutError,
    InputValidationError,
)

logger = logging.getLogger(__name__)


class I2VClient(Protocol):
    """i2v API クライアント抽象."""

    def generate_image_to_video(
        self, request: VideoGenerationRequest
    ) -> VideoGenerationResult:
        """i2v 生成を実行する."""

    def get_video_generation(self, request_id: str) -> VideoGenerationResult:
        """i2v 生成ジョブの状態を取得する."""


class GenerateI2VUseCase:
    """i2v 生成ユースケース."""

    def __init__(
        self,
        client: I2VClient,
        *,
        poll_interval_seconds: float = 5.0,
        poll_max_attempts: int = 180,
        poll_error_retry_limit: int = 3,
    ) -> None:
        self._client = client
        self._poll_interval_seconds = poll_interval_seconds
        self._poll_max_attempts = poll_max_attempts
        self._poll_error_retry_limit = poll_error_retry_limit

    def run(
        self,
        *,
        source_image_url: str,
        prompt: str,
        model: str = "grok-imagine-video",
        duration_seconds: int = 5,
        resolution: str = "720p",
        output_format: str = "mp4",
    ) -> VideoGenerationResult:
        """入力検証後に i2v 生成を実行する."""
        normalized_prompt = prompt.strip()
        if not normalized_prompt:
            raise InputValidationError("プロンプトは必須である")

        normalized_source = source_image_url.strip()
        if not normalized_source:
            raise InputValidationError("i2v 入力画像 URL は必須である")

        normalized_model = model.strip()
        if not normalized_model:
            raise InputValidationError("i2v model は必須である")

        if duration_seconds < 1 or duration_seconds > 15:
            raise InputValidationError("duration_seconds は 1 から 15 の範囲であること")
        if resolution not in {"480p", "720p"}:
            raise InputValidationError("resolution は 480p または 720p であること")
        if output_format not in {"mp4", "webm"}:
            raise InputValidationError("output_format は mp4 または webm であること")

        request = VideoGenerationRequest(
            prompt=normalized_prompt,
            source_image_url=normalized_source,
            model=normalized_model,
            duration_seconds=duration_seconds,
            resolution=resolution,
            output_format=output_format,
        )

        current_context = structlog.contextvars.get_contextvars()
        trace_id = current_context.get("trace_id")
        if not isinstance(trace_id, str) or not trace_id:
            trace_id = uuid.uuid4().hex
        base_tokens = structlog.contextvars.bind_contextvars(
            mode="i2v", trace_id=trace_id
        )
        request_tokens: StructlogContextTokens | None = None
        job_tokens: StructlogContextTokens | None = None
        try:
            logger.info("i2v 生成を開始する")
            result = self._client.generate_image_to_video(request)
            if result.request_id is not None:
                request_tokens = structlog.contextvars.bind_contextvars(
                    request_id=result.request_id
                )
            if result.job_id is not None:
                job_tokens = structlog.contextvars.bind_contextvars(
                    job_id=result.job_id
                )
            result = self._poll_until_video_ready(result)
            if result.request_id is not None:
                if request_tokens is not None:
                    structlog.contextvars.reset_contextvars(**request_tokens)
                request_tokens = structlog.contextvars.bind_contextvars(
                    request_id=result.request_id
                )
            if result.job_id is not None:
                if job_tokens is not None:
                    structlog.contextvars.reset_contextvars(**job_tokens)
                job_tokens = structlog.contextvars.bind_contextvars(
                    job_id=result.job_id
                )
            if result.video_url:
                logger.info(
                    "i2v 生成が成功した", extra={"request_id": result.request_id}
                )
            else:
                logger.warning(
                    "i2v 生成が未完了または失敗で終了した",
                    extra={
                        "request_id": result.request_id,
                        "job_id": result.job_id,
                        "status": result.status,
                    },
                )
            return result
        finally:
            if job_tokens is not None:
                structlog.contextvars.reset_contextvars(**job_tokens)
            if request_tokens is not None:
                structlog.contextvars.reset_contextvars(**request_tokens)
            structlog.contextvars.reset_contextvars(**base_tokens)

    def _poll_until_video_ready(
        self, initial_result: VideoGenerationResult
    ) -> VideoGenerationResult:
        if initial_result.video_url:
            return initial_result

        poll_target_ids = self._build_poll_target_ids(initial_result)
        if not poll_target_ids:
            return initial_result

        last_result = initial_result
        poll_error_count = 0
        for attempt in range(self._poll_max_attempts):
            time.sleep(self._poll_interval_seconds)
            last_error_message: str | None = None
            try:
                current_result = self._poll_once(poll_target_ids)
            except ApiInputError as error:
                return VideoGenerationResult(
                    video_url=None,
                    request_id=last_result.request_id,
                    job_id=last_result.job_id,
                    status="blocked",
                    raw_response={
                        "error": str(error),
                        "poll_target_ids": poll_target_ids,
                    },
                )
            except (ApiTemporaryError, ApiTimeoutError) as error:
                poll_error_count += 1
                last_error_message = str(error)
                logger.warning(
                    "i2v ポーリング失敗。再試行する",
                    extra={
                        "poll_target_ids": ",".join(poll_target_ids),
                        "attempt": attempt + 1,
                        "error": str(error),
                    },
                )
                if poll_error_count >= self._poll_error_retry_limit:
                    return VideoGenerationResult(
                        video_url=None,
                        request_id=last_result.request_id,
                        job_id=last_result.job_id,
                        status="polling_failed",
                        raw_response={
                            "error": last_error_message,
                            "poll_error_count": poll_error_count,
                            "poll_target_ids": poll_target_ids,
                        },
                    )
                continue
            current_status = (current_result.status or "").lower()
            last_result = current_result
            poll_error_count = 0
            poll_target_ids = self._build_poll_target_ids(current_result)
            if current_result.video_url:
                return current_result
            if current_status in {"failed", "error", "expired", "cancelled"}:
                return current_result
            if current_status in {"done", "completed", "succeeded"}:
                return current_result
        return VideoGenerationResult(
            video_url=None,
            request_id=last_result.request_id,
            job_id=last_result.job_id,
            status="timed_out",
            raw_response={
                "last_status": last_result.status,
                "poll_max_attempts": self._poll_max_attempts,
            },
        )

    def _poll_once(self, poll_target_ids: list[str]) -> VideoGenerationResult:
        last_error: ApiTemporaryError | ApiTimeoutError | None = None
        for poll_target_id in poll_target_ids:
            try:
                return self._client.get_video_generation(poll_target_id)
            except (ApiTemporaryError, ApiTimeoutError) as error:
                last_error = error
        if last_error is None:
            raise ApiTemporaryError("i2v ポーリング対象 ID が存在しない")
        raise last_error

    def _build_poll_target_ids(self, result: VideoGenerationResult) -> list[str]:
        poll_target_ids: list[str] = []
        for candidate_id in (result.request_id, result.job_id):
            if candidate_id is None:
                continue
            normalized_id = candidate_id.strip()
            if not normalized_id:
                continue
            if normalized_id not in poll_target_ids:
                poll_target_ids.append(normalized_id)
        return poll_target_ids
