from __future__ import annotations

import logging
import time
import uuid
from typing import Literal, Protocol

import structlog

from grok_images.domain.models import (
    VideoEditRequest,
    VideoExtendRequest,
    VideoGenerationResult,
)
from grok_images.structlog_context_types import StructlogContextTokens
from grok_images.errors import (
    ApiTemporaryError,
    ApiTimeoutError,
    InputValidationError,
)

logger = logging.getLogger(__name__)

V2VOperation = Literal["edit", "extend"]


class V2VClient(Protocol):
    """v2v API クライアント抽象."""

    def generate_video_to_video(
        self, request: VideoEditRequest
    ) -> VideoGenerationResult:
        """v2v 編集を実行する."""

    def extend_video(self, request: VideoExtendRequest) -> VideoGenerationResult:
        """v2v 延長を実行する."""

    def get_video_generation(self, request_id: str) -> VideoGenerationResult:
        """v2v 編集ジョブの状態を取得する."""


class GenerateV2VUseCase:
    """v2v 編集ユースケース."""

    def __init__(
        self,
        client: V2VClient,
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
        source_video_url: str,
        prompt: str,
        model: str = "grok-imagine-video",
        operation: str = "edit",
        extension_duration_seconds: int = 5,
    ) -> VideoGenerationResult:
        """入力検証後に v2v 編集または延長を実行する."""
        normalized_prompt = prompt.strip()
        if not normalized_prompt:
            raise InputValidationError("プロンプトは必須である")

        normalized_source = source_video_url.strip()
        if not normalized_source:
            raise InputValidationError("v2v 入力動画 URL は必須である")

        normalized_model = model.strip()
        if not normalized_model:
            raise InputValidationError("v2v model は必須である")

        op_key = operation.strip().lower()
        if op_key not in ("edit", "extend"):
            raise InputValidationError('v2v モードは "edit" または "extend" である')
        normalized_operation: V2VOperation = "extend" if op_key == "extend" else "edit"

        if normalized_operation == "extend":
            if extension_duration_seconds < 2 or extension_duration_seconds > 10:
                raise InputValidationError(
                    "延長秒数は 2〜10 の整数である（API 制約に従うこと）"
                )

        current_context = structlog.contextvars.get_contextvars()
        trace_id = current_context.get("trace_id")
        if not isinstance(trace_id, str) or not trace_id:
            trace_id = uuid.uuid4().hex
        base_tokens = structlog.contextvars.bind_contextvars(
            mode="v2v",
            trace_id=trace_id,
            v2v_operation=normalized_operation,
        )
        request_tokens: StructlogContextTokens | None = None
        job_tokens: StructlogContextTokens | None = None
        try:
            if normalized_operation == "extend":
                logger.info("v2v 延長を開始する")
                extend_request = VideoExtendRequest(
                    prompt=normalized_prompt,
                    source_video_url=normalized_source,
                    model=normalized_model,
                    extension_duration_seconds=extension_duration_seconds,
                )
                result = self._client.extend_video(extend_request)
            else:
                logger.info("v2v 編集を開始する")
                edit_request = VideoEditRequest(
                    prompt=normalized_prompt,
                    source_video_url=normalized_source,
                    model=normalized_model,
                )
                result = self._client.generate_video_to_video(edit_request)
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
            result_status = (result.status or "").lower()
            action_label = "延長" if normalized_operation == "extend" else "編集"
            if result.video_url or result_status in {"done", "completed", "succeeded"}:
                logger.info(
                    f"v2v {action_label}が成功した",
                    extra={"request_id": result.request_id},
                )
            else:
                logger.warning(
                    f"v2v {action_label}が完了しなかった",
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
            except (ApiTemporaryError, ApiTimeoutError) as error:
                poll_error_count += 1
                last_error_message = str(error)
                logger.warning(
                    "v2v ポーリング失敗。再試行する",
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
            raise ApiTemporaryError("v2v ポーリング対象 ID が存在しない")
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
