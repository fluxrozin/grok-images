from __future__ import annotations

from pathlib import Path
from typing import cast

import pytest
import requests

from grok_images.config import Settings
from grok_images.domain.models import (
    GenerationRequest,
    VideoEditRequest,
    VideoExtendRequest,
    VideoGenerationRequest,
)
from grok_images.errors import (
    ApiAuthenticationError,
    ApiInputError,
    ApiTemporaryError,
    ApiTimeoutError,
)
from grok_images.infrastructure.clients.grok_client import (
    GrokApiClient,
    HttpResponse,
    HttpSession,
    _encode_image_as_data_url,
    _extract_error_message,
    _find_first_string_value,
)


class StubResponse:
    """HTTP レスポンスのスタブ."""

    def __init__(
        self,
        *,
        status_code: int,
        payload: object,
        text: str = "",
        headers: dict[str, str] | None = None,
    ) -> None:
        self.status_code = status_code
        self._payload = payload
        self.text = text
        self.headers = headers or {}

    def json(self) -> object:
        return self._payload


class StubSession:
    """HTTP セッションのスタブ."""

    def __init__(self, response: StubResponse) -> None:
        self.response = response
        self.last_json: dict[str, object] | None = None
        self.last_post_url: str | None = None
        self.last_get_url: str | None = None

    def post(
        self,
        url: str,
        *,
        headers: dict[str, str],
        json: dict[str, object],
        timeout: float,
    ) -> StubResponse:
        _ = timeout
        self.last_post_url = url
        self.last_json = json
        return self.response

    def get(
        self,
        url: str,
        *,
        headers: dict[str, str],
        timeout: float,
    ) -> StubResponse:
        _ = (headers, timeout)
        self.last_get_url = url
        return self.response


def test_generate_image_to_image_returns_generation_result(tmp_path: Path) -> None:
    """i2i 正常系で画像 URL と request_id を返すこと."""
    image_path = tmp_path / "input.png"
    image_path.write_bytes(b"dummy-image")
    response = StubResponse(
        status_code=200,
        payload={"data": [{"url": "https://example.com/result.png"}]},
        headers={"x-request-id": "req-001"},
    )
    session = StubSession(response=response)
    settings = Settings.model_construct(
        xai_api_key="test-key",
        xai_base_url="https://api.example.com",
        xai_i2i_path="/v1/images/edits",
        request_timeout_seconds=1.0,
    )
    client = GrokApiClient(settings=settings, session=session)
    request = GenerationRequest(prompt="castle", source_image_path=image_path)

    result = client.generate_image_to_image(request)

    assert result.image_url == "https://example.com/result.png"
    assert result.image_urls == ["https://example.com/result.png"]
    assert result.request_id == "req-001"
    assert session.last_json is not None
    assert session.last_json["model"] == "grok-imagine-image"
    assert session.last_json["n"] == 1


def test_generate_image_to_image_applies_ui_selectable_options(tmp_path: Path) -> None:
    """モデル・枚数・解像度を payload に反映すること."""
    image_path = tmp_path / "input.png"
    image_path.write_bytes(b"dummy-image")
    response = StubResponse(
        status_code=200,
        payload={
            "data": [
                {"url": "https://example.com/result-1.png"},
                {"url": "https://example.com/result-2.png"},
            ]
        },
        headers={"x-request-id": "req-001b"},
    )
    session = StubSession(response=response)
    settings = Settings.model_construct(
        xai_api_key="test-key",
        xai_base_url="https://api.example.com",
        xai_i2i_path="/v1/images/edits",
        request_timeout_seconds=1.0,
    )
    client = GrokApiClient(settings=settings, session=session)
    request = GenerationRequest(
        prompt="castle",
        source_image_path=image_path,
        model="grok-imagine-image-pro",
        n=2,
        resolution="2k",
    )

    result = client.generate_image_to_image(request)

    assert result.image_url == "https://example.com/result-1.png"
    assert result.image_urls == [
        "https://example.com/result-1.png",
        "https://example.com/result-2.png",
    ]
    assert session.last_json is not None
    assert session.last_json["model"] == "grok-imagine-image-pro"
    assert session.last_json["n"] == 2
    assert session.last_json["resolution"] == "2k"


def test_generate_image_to_image_raises_authentication_error(tmp_path: Path) -> None:
    """401 応答時に認証エラーへ変換すること."""
    image_path = tmp_path / "input.png"
    image_path.write_bytes(b"dummy-image")
    response = StubResponse(status_code=401, payload={"error": "unauthorized"})
    session = StubSession(response=response)
    settings = Settings.model_construct(
        xai_api_key="test-key",
        xai_base_url="https://api.example.com",
        xai_i2i_path="/v1/images/edits",
        request_timeout_seconds=1.0,
    )
    client = GrokApiClient(settings=settings, session=session)
    request = GenerationRequest(prompt="castle", source_image_path=image_path)

    with pytest.raises(ApiAuthenticationError):
        client.generate_image_to_image(request)


def test_generate_image_to_image_raises_input_error(tmp_path: Path) -> None:
    """400 応答時に入力不備エラーへ変換すること."""
    image_path = tmp_path / "input.png"
    image_path.write_bytes(b"dummy-image")
    response = StubResponse(status_code=400, payload={"error": "invalid prompt"})
    session = StubSession(response=response)
    settings = Settings.model_construct(
        xai_api_key="test-key",
        xai_base_url="https://api.example.com",
        xai_i2i_path="/v1/images/edits",
        request_timeout_seconds=1.0,
    )
    client = GrokApiClient(settings=settings, session=session)
    request = GenerationRequest(prompt="castle", source_image_path=image_path)

    with pytest.raises(ApiInputError):
        client.generate_image_to_image(request)


def test_generate_image_to_video_returns_video_result() -> None:
    """i2v 正常系で動画 URL と request_id を返すこと."""
    response = StubResponse(
        status_code=200,
        payload={"data": [{"url": "https://example.com/result.mp4"}]},
        headers={"x-request-id": "req-v001"},
    )
    session = StubSession(response=response)
    settings = Settings.model_construct(
        xai_api_key="test-key",
        xai_base_url="https://api.example.com",
        xai_v2v_path="/v1/videos/edits",
        request_timeout_seconds=1.0,
    )
    client = GrokApiClient(settings=settings, session=session)
    request = VideoGenerationRequest(
        prompt="make it move",
        source_image_url="https://example.com/input.png",
        duration_seconds=5,
        resolution="480p",
        output_format="mp4",
    )

    result = client.generate_image_to_video(request)

    assert result.video_url == "https://example.com/result.mp4"
    assert result.request_id == "req-v001"
    assert result.job_id is None
    assert result.status is None
    assert session.last_json is not None
    assert session.last_json["model"] == "grok-imagine-video"


def test_generate_image_to_video_accepts_queued_job_response() -> None:
    """i2v がジョブ受付レスポンスでもエラーにしないこと."""
    response = StubResponse(
        status_code=200,
        payload={"id": "job-001", "status": "queued"},
        headers={"x-request-id": "req-v002"},
    )
    session = StubSession(response=response)
    settings = Settings.model_construct(
        xai_api_key="test-key",
        xai_base_url="https://api.example.com",
        xai_v2v_path="/v1/videos/edits",
        request_timeout_seconds=1.0,
    )
    client = GrokApiClient(settings=settings, session=session)
    request = VideoGenerationRequest(
        prompt="make it move",
        source_image_url="https://example.com/input.png",
        duration_seconds=5,
        resolution="480p",
        output_format="mp4",
    )

    result = client.generate_image_to_video(request)

    assert result.video_url is None
    assert result.job_id == "job-001"
    assert result.status == "queued"


def test_generate_image_to_video_extracts_nested_response_fields() -> None:
    """ネストされた i2v 応答から url/job_id/status を抽出できること."""
    response = StubResponse(
        status_code=200,
        payload={
            "data": {
                "job": {"id": "job-xyz", "status": "running"},
                "result": {"asset": {"url": "https://example.com/r.mp4"}},
            }
        },
        headers={"x-request-id": "req-v003"},
    )
    session = StubSession(response=response)
    settings = Settings.model_construct(
        xai_api_key="test-key",
        xai_base_url="https://api.example.com",
        xai_i2v_path="/v1/videos/generations",
        request_timeout_seconds=1.0,
    )
    client = GrokApiClient(settings=settings, session=session)
    request = VideoGenerationRequest(
        prompt="make it move",
        source_image_url="https://example.com/input.png",
        duration_seconds=5,
        resolution="480p",
        output_format="mp4",
    )

    result = client.generate_image_to_video(request)

    assert result.video_url == "https://example.com/r.mp4"
    assert result.job_id == "job-xyz"
    assert result.status == "running"


def test_generate_image_to_video_uses_request_id_as_job_id() -> None:
    """request_id のみ返る i2v 応答でもジョブIDとして扱うこと."""
    response = StubResponse(
        status_code=200,
        payload={"request_id": "req-only-001"},
        headers={},
    )
    session = StubSession(response=response)
    settings = Settings.model_construct(
        xai_api_key="test-key",
        xai_base_url="https://api.example.com",
        xai_i2v_path="/v1/videos/generations",
        request_timeout_seconds=1.0,
    )
    client = GrokApiClient(settings=settings, session=session)
    request = VideoGenerationRequest(
        prompt="make it move",
        source_image_url="https://example.com/input.png",
        duration_seconds=5,
        resolution="480p",
        output_format="mp4",
    )

    result = client.generate_image_to_video(request)

    assert result.video_url is None
    assert result.job_id == "req-only-001"


def test_get_video_generation_builds_status_endpoint() -> None:
    """i2v 状態取得で request_id エンドポイントを呼ぶこと."""
    response = StubResponse(
        status_code=200,
        payload={"status": "done", "video": {"url": "https://example.com/final.mp4"}},
        headers={"x-request-id": "req-v-final"},
    )
    session = StubSession(response=response)
    settings = Settings.model_construct(
        xai_api_key="test-key",
        xai_base_url="https://api.example.com",
        xai_i2v_status_path_template="/v1/videos/{request_id}",
        request_timeout_seconds=1.0,
    )
    client = GrokApiClient(settings=settings, session=session)

    result = client.get_video_generation("job-123")

    assert session.last_get_url == "https://api.example.com/v1/videos/job-123"
    assert result.video_url == "https://example.com/final.mp4"


def test_methods_raise_authentication_error_when_api_key_missing(
    tmp_path: Path,
) -> None:
    """API キー未設定時に各メソッドが認証エラーを返すこと."""
    image_path = tmp_path / "input.png"
    image_path.write_bytes(b"dummy-image")
    response = StubResponse(status_code=200, payload={"ok": True})
    session = StubSession(response=response)
    settings = Settings.model_construct(
        xai_api_key="",
        xai_base_url="https://api.example.com",
        xai_i2i_path="/v1/images/edits",
        xai_i2v_path="/v1/videos/generations",
        xai_i2v_status_path_template="/v1/videos/{request_id}",
    )
    client = GrokApiClient(settings=settings, session=session)
    i2i_request = GenerationRequest(prompt="castle", source_image_path=image_path)
    i2v_request = VideoGenerationRequest(
        prompt="move",
        source_image_url="https://example.com/input.png",
        duration_seconds=5,
        resolution="480p",
        output_format="mp4",
    )
    v2v_request = VideoEditRequest(
        prompt="edit",
        source_video_url="https://example.com/input.mp4",
    )

    with pytest.raises(ApiAuthenticationError):
        client.generate_image_to_image(i2i_request)
    with pytest.raises(ApiAuthenticationError):
        client.generate_image_to_video(i2v_request)
    with pytest.raises(ApiAuthenticationError):
        client.generate_video_to_video(v2v_request)
    with pytest.raises(ApiAuthenticationError):
        client.get_video_generation("job-123")
    extend_request = VideoExtendRequest(
        prompt="continue",
        source_video_url="https://example.com/in.mp4",
        extension_duration_seconds=5,
    )
    with pytest.raises(ApiAuthenticationError):
        client.extend_video(extend_request)


def test_generate_image_to_image_raises_timeout_when_post_timeouts(
    tmp_path: Path,
) -> None:
    """POST タイムアウトを ApiTimeoutError へ変換すること."""

    class _TimeoutSession:
        def post(
            self,
            url: str,
            *,
            headers: dict[str, str],
            json: dict[str, object],
            timeout: float,
        ) -> StubResponse:
            _ = (url, headers, json, timeout)
            raise requests.Timeout("timeout")

    image_path = tmp_path / "input.png"
    image_path.write_bytes(b"dummy-image")
    settings = Settings.model_construct(xai_api_key="test-key")
    client = GrokApiClient(
        settings=settings, session=cast(HttpSession, _TimeoutSession())
    )
    request = GenerationRequest(prompt="castle", source_image_path=image_path)

    with pytest.raises(ApiTimeoutError):
        client.generate_image_to_image(request)


def test_get_video_generation_raises_temporary_error_when_get_fails() -> None:
    """GET 失敗を ApiTemporaryError へ変換すること."""

    class _ErrorSession:
        def post(
            self,
            url: str,
            *,
            headers: dict[str, str],
            json: dict[str, object],
            timeout: float,
        ) -> StubResponse:
            _ = (url, headers, json, timeout)
            return StubResponse(status_code=200, payload={})

        def get(
            self,
            url: str,
            *,
            headers: dict[str, str],
            timeout: float,
        ) -> StubResponse:
            _ = (url, headers, timeout)
            raise requests.RequestException("network")

    settings = Settings.model_construct(xai_api_key="test-key")
    client = GrokApiClient(settings=settings, session=_ErrorSession())

    with pytest.raises(ApiTemporaryError):
        client.get_video_generation("job-123")


@pytest.mark.parametrize("status_code", [403, 422, 429, 418])
def test_generate_image_to_image_maps_http_status_to_domain_errors(
    tmp_path: Path, status_code: int
) -> None:
    """HTTP ステータスに応じたドメイン例外へ変換すること."""
    image_path = tmp_path / "input.png"
    image_path.write_bytes(b"dummy-image")
    response = StubResponse(
        status_code=status_code,
        payload={"error": {"message": "detail-message"}},
        text="fallback-text",
    )
    session = StubSession(response=response)
    settings = Settings.model_construct(xai_api_key="test-key")
    client = GrokApiClient(settings=settings, session=session)
    request = GenerationRequest(prompt="castle", source_image_path=image_path)

    if status_code in {403}:
        with pytest.raises(ApiAuthenticationError):
            client.generate_image_to_image(request)
    elif status_code in {422}:
        with pytest.raises(ApiInputError):
            client.generate_image_to_image(request)
    else:
        with pytest.raises(ApiTemporaryError):
            client.generate_image_to_image(request)


def test_generate_image_to_image_raises_when_payload_is_not_dict(
    tmp_path: Path,
) -> None:
    """JSON 応答が dict でない場合に ApiTemporaryError を返すこと."""
    image_path = tmp_path / "input.png"
    image_path.write_bytes(b"dummy-image")
    response = StubResponse(status_code=200, payload=["invalid"])
    session = StubSession(response=response)
    settings = Settings.model_construct(xai_api_key="test-key")
    client = GrokApiClient(settings=settings, session=session)
    request = GenerationRequest(prompt="castle", source_image_path=image_path)

    with pytest.raises(ApiTemporaryError):
        client.generate_image_to_image(request)


def test_generate_image_to_image_raises_when_response_has_no_image_url(
    tmp_path: Path,
) -> None:
    """i2i 応答に画像 URL がない場合は ApiTemporaryError とすること."""
    image_path = tmp_path / "input.png"
    image_path.write_bytes(b"dummy-image")
    response = StubResponse(status_code=200, payload={"data": []})
    session = StubSession(response=response)
    settings = Settings.model_construct(xai_api_key="test-key")
    client = GrokApiClient(settings=settings, session=session)
    request = GenerationRequest(prompt="castle", source_image_path=image_path)

    with pytest.raises(ApiTemporaryError):
        client.generate_image_to_image(request)


def test_generate_image_to_video_raises_when_no_result_fields_exist() -> None:
    """i2v 応答に URL/job_id/status がない場合は ApiTemporaryError とすること."""
    response = StubResponse(
        status_code=200,
        payload={"unexpected": {"nested": True}},
    )
    session = StubSession(response=response)
    settings = Settings.model_construct(xai_api_key="test-key")
    client = GrokApiClient(settings=settings, session=session)
    request = VideoGenerationRequest(
        prompt="move",
        source_image_url="https://example.com/input.png",
        duration_seconds=5,
        resolution="480p",
        output_format="mp4",
    )

    with pytest.raises(ApiTemporaryError):
        client.generate_image_to_video(request)


def test_generate_image_to_video_does_not_set_aspect_ratio_in_payload() -> None:
    """i2v payload に aspect_ratio を含めないこと."""
    response = StubResponse(
        status_code=200,
        payload={"id": "job-1", "status": "queued"},
    )
    session = StubSession(response=response)
    settings = Settings.model_construct(xai_api_key="test-key")
    client = GrokApiClient(settings=settings, session=session)
    request = VideoGenerationRequest(
        prompt="move",
        source_image_url="https://example.com/input.png",
        duration_seconds=5,
        resolution="480p",
        output_format="mp4",
    )
    client.generate_image_to_video(request)
    assert session.last_json is not None
    assert "aspect_ratio" not in session.last_json


def test_generate_video_to_video_returns_video_result() -> None:
    """v2v 正常系で動画 URL と request_id を返すこと."""
    response = StubResponse(
        status_code=200,
        payload={"video": {"url": "https://example.com/edited.mp4"}},
        headers={"x-request-id": "req-v2v-001"},
    )
    session = StubSession(response=response)
    settings = Settings.model_construct(
        xai_api_key="test-key",
        xai_base_url="https://api.example.com",
        xai_i2v_path="/v1/videos/generations",
        request_timeout_seconds=1.0,
    )
    client = GrokApiClient(settings=settings, session=session)
    request = VideoEditRequest(
        prompt="add hat",
        source_video_url="https://example.com/source.mp4",
    )

    result = client.generate_video_to_video(request)

    assert result.video_url == "https://example.com/edited.mp4"
    assert result.request_id == "req-v2v-001"
    assert session.last_json is not None
    assert session.last_json["model"] == "grok-imagine-video"
    assert session.last_json["video"] == {
        "type": "video_url",
        "url": "https://example.com/source.mp4",
    }


def test_generate_video_to_video_accepts_queued_response() -> None:
    """v2v がジョブ受付レスポンスでもエラーにしないこと."""
    response = StubResponse(
        status_code=200,
        payload={"request_id": "job-v2v-001", "status": "queued"},
        headers={"x-request-id": "00-trace-id-01"},
    )
    session = StubSession(response=response)
    settings = Settings.model_construct(
        xai_api_key="test-key",
        xai_base_url="https://api.example.com",
        xai_i2v_path="/v1/videos/generations",
        request_timeout_seconds=1.0,
    )
    client = GrokApiClient(settings=settings, session=session)
    request = VideoEditRequest(
        prompt="add hat",
        source_video_url="https://example.com/source.mp4",
    )

    result = client.generate_video_to_video(request)

    assert result.video_url is None
    assert result.request_id == "job-v2v-001"
    assert result.job_id == "job-v2v-001"
    assert result.status == "queued"


def test_extend_video_posts_extensions_endpoint_and_payload() -> None:
    """v2v 延長が extensions エンドポイントへ公式形の JSON を送ること."""
    response = StubResponse(
        status_code=200,
        payload={"request_id": "req-ext-001", "status": "queued"},
        headers={"x-request-id": "hdr-ext-001"},
    )
    session = StubSession(response=response)
    settings = Settings.model_construct(
        xai_api_key="test-key",
        xai_base_url="https://api.example.com",
        xai_v2v_extend_path="/v1/videos/extensions",
        request_timeout_seconds=1.0,
    )
    client = GrokApiClient(settings=settings, session=session)
    request = VideoExtendRequest(
        prompt="pan right",
        source_video_url="https://example.com/source.mp4",
        extension_duration_seconds=7,
    )

    result = client.extend_video(request)

    assert session.last_post_url == "https://api.example.com/v1/videos/extensions"
    assert session.last_json is not None
    assert session.last_json == {
        "model": "grok-imagine-video",
        "prompt": "pan right",
        "duration": 7,
        "video": {"url": "https://example.com/source.mp4"},
    }
    assert result.request_id == "req-ext-001"
    assert result.status == "queued"


def test_extract_error_message_fallback_paths() -> None:
    """エラーメッセージ抽出で ValueError と文字列 error を処理できること."""

    class _ValueErrorResponse:
        status_code = 500
        headers: dict[str, str] = {}
        text = "plain-text"

        def json(self) -> object:
            raise ValueError("invalid")

    class _StringErrorResponse:
        status_code = 500
        headers: dict[str, str] = {}
        text = "fallback"

        def json(self) -> object:
            return {"error": "string-error"}

    assert (
        _extract_error_message(cast(HttpResponse, _ValueErrorResponse()))
        == "plain-text"
    )
    assert (
        _extract_error_message(cast(HttpResponse, _StringErrorResponse()))
        == "string-error"
    )


def test_encode_image_as_data_url_supports_jpg_and_default_content_type(
    tmp_path: Path,
) -> None:
    """data URL 生成で jpg とその他拡張子を判定できること."""
    jpg_path = tmp_path / "a.jpg"
    jpg_path.write_bytes(b"abc")
    bin_path = tmp_path / "a.bin"
    bin_path.write_bytes(b"abc")

    jpg_data_url = _encode_image_as_data_url(jpg_path)
    bin_data_url = _encode_image_as_data_url(bin_path)

    assert jpg_data_url.startswith("data:image/jpeg;base64,")
    assert bin_data_url.startswith("data:application/octet-stream;base64,")


def test_find_first_string_value_handles_nested_list_nodes() -> None:
    """ネストした list 内の候補キーから文字列を検出できること."""
    payload: dict[str, object] = {
        "items": [
            {"meta": {"state": "running"}},
            {"nested": [{"job_status": "done"}]},
        ]
    }
    value = _find_first_string_value(payload, candidate_keys=("job_status", "state"))
    assert value in {"running", "done"}


def test_generate_image_to_image_raises_temporary_when_post_request_exception(
    tmp_path: Path,
) -> None:
    """POST の RequestException を ApiTemporaryError へ変換すること."""

    class _ErrorSession:
        def post(
            self,
            url: str,
            *,
            headers: dict[str, str],
            json: dict[str, object],
            timeout: float,
        ) -> StubResponse:
            _ = (url, headers, json, timeout)
            raise requests.RequestException("network error")

    image_path = tmp_path / "input.png"
    image_path.write_bytes(b"dummy-image")
    settings = Settings.model_construct(xai_api_key="test-key")
    client = GrokApiClient(
        settings=settings, session=cast(HttpSession, _ErrorSession())
    )
    request = GenerationRequest(prompt="castle", source_image_path=image_path)

    with pytest.raises(ApiTemporaryError):
        client.generate_image_to_image(request)


def test_get_video_generation_raises_timeout_when_get_timeouts() -> None:
    """GET timeout を ApiTimeoutError へ変換すること."""

    class _TimeoutSession:
        def post(
            self,
            url: str,
            *,
            headers: dict[str, str],
            json: dict[str, object],
            timeout: float,
        ) -> StubResponse:
            _ = (url, headers, json, timeout)
            return StubResponse(status_code=200, payload={})

        def get(
            self,
            url: str,
            *,
            headers: dict[str, str],
            timeout: float,
        ) -> StubResponse:
            _ = (url, headers, timeout)
            raise requests.Timeout("timeout")

    settings = Settings.model_construct(xai_api_key="test-key")
    client = GrokApiClient(settings=settings, session=_TimeoutSession())

    with pytest.raises(ApiTimeoutError):
        client.get_video_generation("job-123")


def test_extract_image_urls_handles_direct_and_non_dict_items(tmp_path: Path) -> None:
    """image_url 直指定と non-dict data 要素を処理できること."""
    image_path = tmp_path / "input.png"
    image_path.write_bytes(b"dummy-image")
    response = StubResponse(
        status_code=200,
        payload={
            "image_url": "https://example.com/direct.png",
            "data": ["invalid", {"url": "https://example.com/from-list.png"}],
        },
    )
    session = StubSession(response=response)
    settings = Settings.model_construct(xai_api_key="test-key")
    client = GrokApiClient(settings=settings, session=session)
    request = GenerationRequest(prompt="castle", source_image_path=image_path)

    result = client.generate_image_to_image(request)

    assert result.image_url == "https://example.com/direct.png"
    assert result.image_urls == [
        "https://example.com/direct.png",
        "https://example.com/from-list.png",
    ]


def test_extract_error_message_returns_text_when_no_error_key() -> None:
    """error キーがない JSON の場合は text を返すこと."""

    class _NoErrorResponse:
        status_code = 500
        headers: dict[str, str] = {}
        text = "fallback-text"

        def json(self) -> object:
            return {"detail": "x"}

    assert (
        _extract_error_message(cast(HttpResponse, _NoErrorResponse()))
        == "fallback-text"
    )
