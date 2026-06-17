from __future__ import annotations

from unittest.mock import MagicMock

import pytest
from pytest_mock import MockerFixture

from grok_images.application.usecases.generate_v2v import GenerateV2VUseCase
from grok_images.domain.models import VideoExtendRequest, VideoGenerationResult
from grok_images.errors import (
    ApiTemporaryError,
    InputValidationError,
)


def test_run_calls_client_and_returns_result(mocker: MockerFixture) -> None:
    """正常系で v2v クライアント呼び出し結果を返すこと."""
    expected = VideoGenerationResult(
        video_url="https://example.com/result.mp4",
        request_id="req-v2v-123",
        job_id=None,
        status="succeeded",
        raw_response={"ok": True},
    )
    mock_client = MagicMock()
    mocker.patch.object(mock_client, "generate_video_to_video", return_value=expected)
    use_case = GenerateV2VUseCase(client=mock_client)

    result = use_case.run(
        source_video_url="https://example.com/input.mp4",
        prompt="add hat",
    )

    assert result == expected
    assert mock_client.generate_video_to_video.call_count == 1


def test_run_polls_until_video_url_is_returned(mocker: MockerFixture) -> None:
    """ジョブ受付レスポンス時に状態取得をポーリングすること."""
    initial = VideoGenerationResult(
        video_url=None,
        request_id="req-v2v-001",
        job_id="job-v2v-001",
        status="queued",
        raw_response={"request_id": "job-v2v-001"},
    )
    finished = VideoGenerationResult(
        video_url="https://example.com/final.mp4",
        request_id="req-v2v-001",
        job_id="job-v2v-001",
        status="done",
        raw_response={"status": "done"},
    )
    mock_client = MagicMock()
    mocker.patch.object(mock_client, "generate_video_to_video", return_value=initial)
    mocker.patch.object(mock_client, "get_video_generation", return_value=finished)
    mocker.patch("grok_images.application.usecases.generate_v2v.time.sleep")
    use_case = GenerateV2VUseCase(
        client=mock_client, poll_interval_seconds=0.01, poll_max_attempts=3
    )

    result = use_case.run(
        source_video_url="https://example.com/input.mp4",
        prompt="add hat",
    )

    assert result == finished
    assert mock_client.get_video_generation.call_count == 1


def test_run_raises_error_when_source_video_url_is_empty() -> None:
    """v2v 入力動画 URL が空文字時に入力検証エラーとなること."""
    mock_client = MagicMock()
    use_case = GenerateV2VUseCase(client=mock_client)

    with pytest.raises(InputValidationError):
        use_case.run(
            source_video_url="  ",
            prompt="ok",
        )


def test_run_retries_polling_after_temporary_error(mocker: MockerFixture) -> None:
    """ポーリング一時障害時に再試行して成功結果を返すこと."""
    initial = VideoGenerationResult(
        video_url=None,
        request_id="req-v2v-100",
        job_id="job-v2v-100",
        status="queued",
        raw_response={"status": "queued"},
    )
    finished = VideoGenerationResult(
        video_url="https://example.com/final.mp4",
        request_id="req-v2v-100",
        job_id="job-v2v-100",
        status="done",
        raw_response={"status": "done"},
    )
    mock_client = MagicMock()
    mocker.patch.object(mock_client, "generate_video_to_video", return_value=initial)
    mocker.patch.object(
        mock_client,
        "get_video_generation",
        side_effect=[ApiTemporaryError("temporary"), finished],
    )
    mocker.patch("grok_images.application.usecases.generate_v2v.time.sleep")
    use_case = GenerateV2VUseCase(
        client=mock_client,
        poll_interval_seconds=0.01,
        poll_max_attempts=3,
        poll_error_retry_limit=2,
    )

    result = use_case.run(
        source_video_url="https://example.com/input.mp4",
        prompt="add hat",
    )

    assert result == finished
    assert mock_client.get_video_generation.call_count == 2


def test_run_returns_timeout_status_when_polling_limit_exceeded(
    mocker: MockerFixture,
) -> None:
    """ポーリング上限到達時に timed_out を返すこと."""
    initial = VideoGenerationResult(
        video_url=None,
        request_id="req-v2v-200",
        job_id="job-v2v-200",
        status="queued",
        raw_response={"status": "queued"},
    )
    running = VideoGenerationResult(
        video_url=None,
        request_id="req-v2v-200",
        job_id="job-v2v-200",
        status="running",
        raw_response={"status": "running"},
    )
    mock_client = MagicMock()
    mocker.patch.object(mock_client, "generate_video_to_video", return_value=initial)
    mocker.patch.object(mock_client, "get_video_generation", return_value=running)
    mocker.patch("grok_images.application.usecases.generate_v2v.time.sleep")
    use_case = GenerateV2VUseCase(
        client=mock_client, poll_interval_seconds=0.01, poll_max_attempts=2
    )

    result = use_case.run(
        source_video_url="https://example.com/input.mp4",
        prompt="add hat",
    )

    assert result.status == "timed_out"
    assert result.video_url is None
    assert result.raw_response["last_status"] == "running"


def test_run_falls_back_poll_target_id_when_first_id_fails(
    mocker: MockerFixture,
) -> None:
    """v2v ポーリングで request_id 失敗時に job_id へフォールバックすること."""
    initial = VideoGenerationResult(
        video_url=None,
        request_id="trace-request-id",
        job_id="job-v2v-300",
        status="queued",
        raw_response={"status": "queued"},
    )
    finished = VideoGenerationResult(
        video_url="https://example.com/final.mp4",
        request_id="request-real-300",
        job_id="job-v2v-300",
        status="done",
        raw_response={"status": "done"},
    )
    mock_client = MagicMock()
    mocker.patch.object(mock_client, "generate_video_to_video", return_value=initial)
    mock_get_video_generation = mocker.patch.object(mock_client, "get_video_generation")

    def _side_effect(request_id: str) -> VideoGenerationResult:
        if request_id == "trace-request-id":
            raise ApiTemporaryError("request not found")
        return finished

    mock_get_video_generation.side_effect = _side_effect
    mocker.patch("grok_images.application.usecases.generate_v2v.time.sleep")
    use_case = GenerateV2VUseCase(
        client=mock_client,
        poll_interval_seconds=0.01,
        poll_max_attempts=2,
        poll_error_retry_limit=2,
    )

    result = use_case.run(
        source_video_url="https://example.com/input.mp4",
        prompt="add hat",
    )

    assert result == finished
    assert mock_client.get_video_generation.call_count == 2
    poll_ids = [
        call.args[0] for call in mock_client.get_video_generation.call_args_list
    ]
    assert poll_ids == ["trace-request-id", "job-v2v-300"]


def test_run_calls_extend_video_when_operation_extend(mocker: MockerFixture) -> None:
    """延長モードで extend_video が呼ばれること."""
    expected = VideoGenerationResult(
        video_url="https://example.com/extended.mp4",
        request_id="req-ext",
        job_id=None,
        status="done",
        raw_response={"ok": True},
    )
    mock_client = MagicMock()
    mocker.patch.object(mock_client, "extend_video", return_value=expected)
    use_case = GenerateV2VUseCase(client=mock_client)

    result = use_case.run(
        source_video_url="https://example.com/in.mp4",
        prompt="continue scene",
        operation="extend",
        extension_duration_seconds=6,
    )

    assert result == expected
    assert mock_client.extend_video.call_count == 1
    assert mock_client.generate_video_to_video.call_count == 0
    extend_arg = mock_client.extend_video.call_args[0][0]
    assert isinstance(extend_arg, VideoExtendRequest)
    assert extend_arg.extension_duration_seconds == 6
    assert extend_arg.prompt == "continue scene"


def test_run_raises_when_extend_duration_out_of_range() -> None:
    """延長モードで秒数が API 範囲外のとき入力検証エラーとすること."""
    mock_client = MagicMock()
    use_case = GenerateV2VUseCase(client=mock_client)

    with pytest.raises(InputValidationError):
        use_case.run(
            source_video_url="https://example.com/in.mp4",
            prompt="x",
            operation="extend",
            extension_duration_seconds=1,
        )

    with pytest.raises(InputValidationError):
        use_case.run(
            source_video_url="https://example.com/in.mp4",
            prompt="x",
            operation="extend",
            extension_duration_seconds=11,
        )

    assert mock_client.extend_video.call_count == 0


def test_run_rejects_unknown_operation() -> None:
    """不明なモード文字列は入力検証エラーとすること."""
    mock_client = MagicMock()
    use_case = GenerateV2VUseCase(client=mock_client)

    with pytest.raises(InputValidationError):
        use_case.run(
            source_video_url="https://example.com/in.mp4",
            prompt="x",
            operation="merge",
        )

    assert mock_client.generate_video_to_video.call_count == 0
