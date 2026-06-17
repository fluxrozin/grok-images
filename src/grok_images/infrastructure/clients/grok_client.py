from __future__ import annotations

import base64
import logging
import time
from pathlib import Path
from typing import Protocol

import requests

from grok_images.config import Settings
from grok_images.domain.models import (
    GenerationRequest,
    GenerationResult,
    VideoEditRequest,
    VideoExtendRequest,
    VideoGenerationRequest,
    VideoGenerationResult,
)
from grok_images.errors import (
    ApiAuthenticationError,
    ApiInputError,
    ApiTemporaryError,
    ApiTimeoutError,
)

logger = logging.getLogger(__name__)


class HttpResponse(Protocol):
    """HTTP レスポンス抽象."""

    status_code: int
    text: str
    headers: dict[str, str]

    def json(self) -> object:
        """JSON レスポンスを返す."""


class HttpSession(Protocol):
    """HTTP クライアント抽象."""

    def post(
        self,
        url: str,
        *,
        headers: dict[str, str],
        json: dict[str, object],
        timeout: float,
    ) -> HttpResponse:
        """POST リクエストを送信する."""

    def get(
        self,
        url: str,
        *,
        headers: dict[str, str],
        timeout: float,
    ) -> HttpResponse:
        """GET リクエストを送信する."""


class GrokApiClient:
    """Grok API クライアント（i2i / i2v / v2v）."""

    def __init__(self, settings: Settings, session: HttpSession | None = None) -> None:
        self._settings = settings
        self._session = session or requests.Session()

    def generate_image_to_image(self, request: GenerationRequest) -> GenerationResult:
        """i2i 生成を実行する."""
        if not self._settings.xai_api_key:
            raise ApiAuthenticationError("XAI_API_KEY が設定されていない")

        url = f"{self._settings.xai_base_url.rstrip('/')}{self._settings.xai_i2i_path}"
        headers = {
            "Authorization": f"Bearer {self._settings.xai_api_key}",
            "Content-Type": "application/json",
        }
        payload = self._build_payload(request)

        response = self._post_json(
            url=url,
            headers=headers,
            payload=payload,
            timeout=self._settings.xai_i2i_timeout_seconds,
        )
        response_data = self._parse_json(response)
        image_urls = self._extract_image_urls(response_data)
        image_url = image_urls[0] if image_urls else None
        request_id = response.headers.get("x-request-id")
        if image_url is None:
            raise ApiTemporaryError("API 応答に生成画像 URL が含まれていない")
        return GenerationResult(
            image_url=image_url,
            image_urls=image_urls,
            request_id=request_id,
            raw_response=response_data,
        )

    def generate_image_to_video(
        self, request: VideoGenerationRequest
    ) -> VideoGenerationResult:
        """i2v 生成を実行する."""
        if not self._settings.xai_api_key:
            raise ApiAuthenticationError("XAI_API_KEY が設定されていない")

        url = f"{self._settings.xai_base_url.rstrip('/')}{self._settings.xai_i2v_path}"
        headers = {
            "Authorization": f"Bearer {self._settings.xai_api_key}",
            "Content-Type": "application/json",
        }
        payload = self._build_i2v_payload(request)
        response = self._post_json(
            url=url,
            headers=headers,
            payload=payload,
            timeout=self._settings.request_timeout_seconds,
        )
        response_data = self._parse_json(response)
        return self._build_video_generation_result(
            response_data=response_data,
            header_request_id=response.headers.get("x-request-id"),
        )

    def generate_video_to_video(
        self, request: VideoEditRequest
    ) -> VideoGenerationResult:
        """v2v 編集を実行する."""
        if not self._settings.xai_api_key:
            raise ApiAuthenticationError("XAI_API_KEY が設定されていない")

        url = f"{self._settings.xai_base_url.rstrip('/')}{self._settings.xai_v2v_path}"
        headers = {
            "Authorization": f"Bearer {self._settings.xai_api_key}",
            "Content-Type": "application/json",
        }
        payload = self._build_v2v_payload(request)
        response = self._post_json(
            url=url,
            headers=headers,
            payload=payload,
            timeout=self._settings.request_timeout_seconds,
        )
        response_data = self._parse_json(response)
        return self._build_video_generation_result(
            response_data=response_data,
            header_request_id=response.headers.get("x-request-id"),
        )

    def extend_video(self, request: VideoExtendRequest) -> VideoGenerationResult:
        """v2v 延長を実行する."""
        if not self._settings.xai_api_key:
            raise ApiAuthenticationError("XAI_API_KEY が設定されていない")

        url = (
            f"{self._settings.xai_base_url.rstrip('/')}"
            f"{self._settings.xai_v2v_extend_path}"
        )
        headers = {
            "Authorization": f"Bearer {self._settings.xai_api_key}",
            "Content-Type": "application/json",
        }
        payload = self._build_v2v_extend_payload(request)
        response = self._post_json(
            url=url,
            headers=headers,
            payload=payload,
            timeout=self._settings.request_timeout_seconds,
        )
        response_data = self._parse_json(response)
        return self._build_video_generation_result(
            response_data=response_data,
            header_request_id=response.headers.get("x-request-id"),
        )

    def get_video_generation(self, request_id: str) -> VideoGenerationResult:
        """i2v 生成ジョブの状態を取得する."""
        if not self._settings.xai_api_key:
            raise ApiAuthenticationError("XAI_API_KEY が設定されていない")

        path = self._settings.xai_i2v_status_path_template.format(request_id=request_id)
        url = f"{self._settings.xai_base_url.rstrip('/')}{path}"
        headers = {"Authorization": f"Bearer {self._settings.xai_api_key}"}
        response = self._get_json(
            url=url,
            headers=headers,
            timeout=self._settings.request_timeout_seconds,
        )
        response_data = self._parse_json(response)
        return self._build_video_generation_result(
            response_data=response_data,
            header_request_id=response.headers.get("x-request-id"),
            fallback_request_id=request_id,
        )

    def _post_json(
        self,
        *,
        url: str,
        headers: dict[str, str],
        payload: dict[str, object],
        timeout: float,
    ) -> HttpResponse:
        started_at = time.perf_counter()
        logger.info(
            "API POST リクエストを送信する",
            extra={"url": url, "timeout_seconds": timeout},
        )
        try:
            response = self._session.post(
                url, headers=headers, json=payload, timeout=timeout
            )
        except requests.Timeout as error:
            elapsed_ms = int((time.perf_counter() - started_at) * 1000)
            logger.warning(
                "API POST リクエストがタイムアウトした",
                extra={
                    "url": url,
                    "timeout_seconds": timeout,
                    "elapsed_ms": elapsed_ms,
                },
            )
            raise ApiTimeoutError("API リクエストがタイムアウトした") from error
        except requests.RequestException as error:
            elapsed_ms = int((time.perf_counter() - started_at) * 1000)
            logger.warning(
                "API POST リクエストが失敗した",
                extra={
                    "url": url,
                    "timeout_seconds": timeout,
                    "elapsed_ms": elapsed_ms,
                    "error": str(error),
                },
            )
            raise ApiTemporaryError(f"API リクエストに失敗した: {error}") from error

        self._raise_for_status(response)
        elapsed_ms = int((time.perf_counter() - started_at) * 1000)
        logger.info(
            "API POST リクエストが成功した",
            extra={
                "url": url,
                "status_code": response.status_code,
                "elapsed_ms": elapsed_ms,
            },
        )
        return response

    def _get_json(
        self,
        *,
        url: str,
        headers: dict[str, str],
        timeout: float,
    ) -> HttpResponse:
        started_at = time.perf_counter()
        logger.info(
            "API GET リクエストを送信する",
            extra={"url": url, "timeout_seconds": timeout},
        )
        try:
            response = self._session.get(url, headers=headers, timeout=timeout)
        except requests.Timeout as error:
            elapsed_ms = int((time.perf_counter() - started_at) * 1000)
            logger.warning(
                "API GET リクエストがタイムアウトした",
                extra={
                    "url": url,
                    "timeout_seconds": timeout,
                    "elapsed_ms": elapsed_ms,
                },
            )
            raise ApiTimeoutError("API リクエストがタイムアウトした") from error
        except requests.RequestException as error:
            elapsed_ms = int((time.perf_counter() - started_at) * 1000)
            logger.warning(
                "API GET リクエストが失敗した",
                extra={
                    "url": url,
                    "timeout_seconds": timeout,
                    "elapsed_ms": elapsed_ms,
                    "error": str(error),
                },
            )
            raise ApiTemporaryError(f"API リクエストに失敗した: {error}") from error

        self._raise_for_status(response)
        elapsed_ms = int((time.perf_counter() - started_at) * 1000)
        logger.info(
            "API GET リクエストが成功した",
            extra={
                "url": url,
                "status_code": response.status_code,
                "elapsed_ms": elapsed_ms,
            },
        )
        return response

    def _build_video_generation_result(
        self,
        *,
        response_data: dict[str, object],
        header_request_id: str | None,
        fallback_request_id: str | None = None,
    ) -> VideoGenerationResult:
        video_url = self._extract_video_url(response_data)
        job_id = self._extract_video_job_id(response_data)
        status = self._extract_video_status(response_data)
        request_id = (
            self._extract_video_request_id(response_data)
            or header_request_id
            or fallback_request_id
        )
        if video_url is None and job_id is None and status is None:
            top_level_keys = ",".join(sorted(response_data.keys()))
            raise ApiTemporaryError(
                "API 応答に生成動画 URL が含まれていない"
                f" (top_level_keys={top_level_keys})"
            )
        return VideoGenerationResult(
            video_url=video_url,
            request_id=request_id,
            job_id=job_id,
            status=status,
            raw_response=response_data,
        )

    def _build_payload(self, request: GenerationRequest) -> dict[str, object]:
        image_data_url = _encode_image_as_data_url(request.source_image_path)
        payload: dict[str, object] = {
            "model": request.model,
            "prompt": request.prompt,
            "image": {"type": "image_url", "url": image_data_url},
            "n": request.n,
        }
        if request.resolution is not None:
            payload["resolution"] = request.resolution
        return payload

    def _build_i2v_payload(self, request: VideoGenerationRequest) -> dict[str, object]:
        payload: dict[str, object] = {
            "model": request.model,
            "prompt": request.prompt,
            "image": {"type": "image_url", "url": request.source_image_url},
            "duration": request.duration_seconds,
            "resolution": request.resolution,
            "output_format": request.output_format,
        }
        return payload

    def _build_v2v_payload(self, request: VideoEditRequest) -> dict[str, object]:
        payload: dict[str, object] = {
            "model": request.model,
            "prompt": request.prompt,
            "video": {"type": "video_url", "url": request.source_video_url},
        }
        return payload

    def _build_v2v_extend_payload(
        self, request: VideoExtendRequest
    ) -> dict[str, object]:
        return {
            "model": request.model,
            "prompt": request.prompt,
            "duration": request.extension_duration_seconds,
            "video": {"url": request.source_video_url},
        }

    def _raise_for_status(self, response: HttpResponse) -> None:
        if response.status_code in {401, 403}:
            logger.warning(
                "API 認証エラー応答を受信した",
                extra={"status_code": response.status_code},
            )
            raise ApiAuthenticationError("認証に失敗した。API キーを確認すること")
        if response.status_code in {400, 422}:
            detail = _extract_error_message(response)
            logger.warning(
                "API 入力不備応答を受信した",
                extra={"status_code": response.status_code, "detail": detail},
            )
            raise ApiInputError(f"入力不備で API が受理しなかった: {detail}")
        if response.status_code == 429 or response.status_code >= 500:
            detail = _extract_error_message(response)
            logger.warning(
                "API 一時障害応答を受信した",
                extra={"status_code": response.status_code, "detail": detail},
            )
            raise ApiTemporaryError(f"API 一時障害が発生した: {detail}")
        if response.status_code >= 400:
            detail = _extract_error_message(response)
            logger.warning(
                "API 想定外エラー応答を受信した",
                extra={"status_code": response.status_code, "detail": detail},
            )
            raise ApiTemporaryError(f"想定外の API エラーが発生した: {detail}")

    def _parse_json(self, response: HttpResponse) -> dict[str, object]:
        payload = response.json()
        if not isinstance(payload, dict):
            raise ApiTemporaryError("API 応答形式が不正である")
        return {str(key): value for key, value in payload.items()}

    def _extract_image_urls(self, payload: dict[str, object]) -> list[str]:
        urls: list[str] = []
        direct_url = payload.get("image_url")
        if isinstance(direct_url, str) and direct_url:
            urls.append(direct_url)

        data = payload.get("data")
        if isinstance(data, list) and data:
            for item in data:
                if not isinstance(item, dict):
                    continue
                normalized_item = {str(key): value for key, value in item.items()}
                url = normalized_item.get("url")
                if isinstance(url, str) and url:
                    urls.append(url)
        return urls

    def _extract_video_url(self, payload: dict[str, object]) -> str | None:
        return _find_first_string_value(
            payload,
            candidate_keys=(
                "video_url",
                "output_url",
                "download_url",
                "asset_url",
                "url",
                "video",
            ),
        )

    def _extract_video_job_id(self, payload: dict[str, object]) -> str | None:
        return _find_first_string_value(
            payload,
            candidate_keys=(
                "job_id",
                "id",
                "video_id",
                "generation_id",
                "task_id",
                "request_id",
            ),
        )

    def _extract_video_status(self, payload: dict[str, object]) -> str | None:
        return _find_first_string_value(
            payload,
            candidate_keys=("status", "state", "job_status"),
        )

    def _extract_video_request_id(self, payload: dict[str, object]) -> str | None:
        return _find_first_string_value(
            payload,
            candidate_keys=("request_id", "id", "generation_id", "task_id"),
        )


def _extract_error_message(response: HttpResponse) -> str:
    try:
        payload = response.json()
    except ValueError:
        return response.text
    if isinstance(payload, dict):
        normalized_payload = {str(key): value for key, value in payload.items()}
        error_detail = normalized_payload.get("error")
        if isinstance(error_detail, str):
            return error_detail
        if isinstance(error_detail, dict):
            normalized_error = {str(key): value for key, value in error_detail.items()}
            message = normalized_error.get("message")
            if isinstance(message, str):
                return message
    return response.text


def _infer_content_type(image_path: Path) -> str:
    suffix = image_path.suffix.lower()
    if suffix in {".jpg", ".jpeg"}:
        return "image/jpeg"
    if suffix == ".png":
        return "image/png"
    return "application/octet-stream"


def _encode_image_as_data_url(image_path: Path) -> str:
    content_type = _infer_content_type(image_path)
    image_bytes = image_path.read_bytes()
    encoded = base64.b64encode(image_bytes).decode("ascii")
    return f"data:{content_type};base64,{encoded}"


def _find_first_string_value(
    payload: dict[str, object], *, candidate_keys: tuple[str, ...]
) -> str | None:
    for node in _walk_nodes(payload):
        for key in candidate_keys:
            value = node.get(key)
            if isinstance(value, str) and value:
                return value
    return None


def _walk_nodes(payload: dict[str, object]) -> list[dict[str, object]]:
    nodes: list[dict[str, object]] = []
    stack: list[object] = [payload]

    while stack:
        current = stack.pop()
        if isinstance(current, dict):
            normalized = {str(key): value for key, value in current.items()}
            nodes.append(normalized)
            for value in normalized.values():
                if isinstance(value, (dict, list)):
                    stack.append(value)
        elif isinstance(current, list):
            for item in current:
                if isinstance(item, (dict, list)):
                    stack.append(item)

    return nodes
