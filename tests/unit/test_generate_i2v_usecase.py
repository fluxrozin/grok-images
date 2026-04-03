from __future__ import annotations

from unittest.mock import MagicMock

import pytest
from pytest_mock import MockerFixture

from grok_images.application.usecases.generate_i2v import GenerateI2VUseCase
from grok_images.domain.models import VideoGenerationResult
from grok_images.errors import (
    ApiInputError,
    ApiTemporaryError,
    InputValidationError,
)


def test_run_calls_client_and_returns_result(mocker: MockerFixture) -> None:
    """正常系で i2v クライアント呼び出し結果を返すこと."""
    expected = VideoGenerationResult(
        video_url="https://example.com/result.mp4",
        request_id="req-v123",
        job_id=None,
        status="succeeded",
        raw_response={"ok": True},
    )
    mock_client = MagicMock()
    mocker.patch.object(mock_client, "generate_image_to_video", return_value=expected)
    use_case = GenerateI2VUseCase(client=mock_client)

    result = use_case.run(
        source_image_url="https://example.com/input.png",
        prompt="pan camera slowly",
        duration_seconds=5,
        resolution="480p",
        output_format="mp4",
    )

    assert result == expected
    assert mock_client.generate_image_to_video.call_count == 1


def test_run_polls_until_video_url_is_returned(mocker: MockerFixture) -> None:
    """ジョブ受付レスポンス時に状態取得をポーリングすること."""
    initial = VideoGenerationResult(
        video_url=None,
        request_id="req-v001",
        job_id="job-001",
        status="queued",
        raw_response={"request_id": "job-001"},
    )
    finished = VideoGenerationResult(
        video_url="https://example.com/final.mp4",
        request_id="req-v001",
        job_id="job-001",
        status="done",
        raw_response={"status": "done"},
    )
    mock_client = MagicMock()
    mocker.patch.object(mock_client, "generate_image_to_video", return_value=initial)
    mocker.patch.object(mock_client, "get_video_generation", return_value=finished)
    mocker.patch("grok_images.application.usecases.generate_i2v.time.sleep")
    use_case = GenerateI2VUseCase(
        client=mock_client, poll_interval_seconds=0.01, poll_max_attempts=3
    )

    result = use_case.run(
        source_image_url="https://example.com/input.png",
        prompt="pan camera slowly",
        duration_seconds=5,
        resolution="480p",
        output_format="mp4",
    )

    assert result == finished
    assert mock_client.get_video_generation.call_count == 1


def test_run_raises_error_when_source_image_url_is_empty() -> None:
    """i2v 入力画像 URL が空文字時に入力検証エラーとなること."""
    mock_client = MagicMock()
    use_case = GenerateI2VUseCase(client=mock_client)

    with pytest.raises(InputValidationError):
        use_case.run(
            source_image_url="  ",
            prompt="ok",
            duration_seconds=5,
            resolution="480p",
            output_format="mp4",
        )


def test_run_raises_error_when_output_format_is_invalid() -> None:
    """出力形式が不正値のとき入力検証エラーとなること."""
    mock_client = MagicMock()
    use_case = GenerateI2VUseCase(client=mock_client)

    with pytest.raises(InputValidationError):
        use_case.run(
            source_image_url="https://example.com/input.png",
            prompt="ok",
            duration_seconds=5,
            resolution="480p",
            output_format="gif",
        )


def test_run_retries_polling_after_temporary_error(mocker: MockerFixture) -> None:
    """ポーリング一時障害時に再試行して成功結果を返すこと."""
    initial = VideoGenerationResult(
        video_url=None,
        request_id="req-v100",
        job_id="job-100",
        status="queued",
        raw_response={"status": "queued"},
    )
    finished = VideoGenerationResult(
        video_url="https://example.com/final.mp4",
        request_id="req-v100",
        job_id="job-100",
        status="done",
        raw_response={"status": "done"},
    )
    mock_client = MagicMock()
    mocker.patch.object(mock_client, "generate_image_to_video", return_value=initial)
    mocker.patch.object(
        mock_client,
        "get_video_generation",
        side_effect=[ApiTemporaryError("temporary"), finished],
    )
    mocker.patch("grok_images.application.usecases.generate_i2v.time.sleep")
    use_case = GenerateI2VUseCase(
        client=mock_client,
        poll_interval_seconds=0.01,
        poll_max_attempts=3,
        poll_error_retry_limit=2,
    )

    result = use_case.run(
        source_image_url="https://example.com/input.png",
        prompt="pan camera slowly",
        duration_seconds=5,
        resolution="480p",
        output_format="mp4",
    )

    assert result == finished
    assert mock_client.get_video_generation.call_count == 2


def test_run_returns_timeout_status_when_polling_limit_exceeded(
    mocker: MockerFixture,
) -> None:
    """ポーリング上限到達時に timed_out を返すこと."""
    initial = VideoGenerationResult(
        video_url=None,
        request_id="req-v200",
        job_id="job-200",
        status="queued",
        raw_response={"status": "queued"},
    )
    running = VideoGenerationResult(
        video_url=None,
        request_id="req-v200",
        job_id="job-200",
        status="running",
        raw_response={"status": "running"},
    )
    mock_client = MagicMock()
    mocker.patch.object(mock_client, "generate_image_to_video", return_value=initial)
    mocker.patch.object(mock_client, "get_video_generation", return_value=running)
    mocker.patch("grok_images.application.usecases.generate_i2v.time.sleep")
    use_case = GenerateI2VUseCase(
        client=mock_client, poll_interval_seconds=0.01, poll_max_attempts=2
    )

    result = use_case.run(
        source_image_url="https://example.com/input.png",
        prompt="pan camera slowly",
        duration_seconds=5,
        resolution="480p",
        output_format="mp4",
    )

    assert result.status == "timed_out"
    assert result.video_url is None
    assert result.raw_response["last_status"] == "running"


def test_run_returns_polling_failed_when_poll_errors_reach_limit(
    mocker: MockerFixture,
) -> None:
    """ポーリング失敗が上限到達時に polling_failed を返すこと."""
    initial = VideoGenerationResult(
        video_url=None,
        request_id="req-v300",
        job_id="job-300",
        status="queued",
        raw_response={"status": "queued"},
    )
    mock_client = MagicMock()
    mocker.patch.object(mock_client, "generate_image_to_video", return_value=initial)
    mocker.patch.object(
        mock_client,
        "get_video_generation",
        side_effect=ApiTemporaryError("temporary"),
    )
    mocker.patch("grok_images.application.usecases.generate_i2v.time.sleep")
    use_case = GenerateI2VUseCase(
        client=mock_client,
        poll_interval_seconds=0.01,
        poll_max_attempts=4,
        poll_error_retry_limit=2,
    )

    result = use_case.run(
        source_image_url="https://example.com/input.png",
        prompt="pan camera slowly",
        duration_seconds=5,
        resolution="480p",
        output_format="mp4",
    )

    assert result.status == "polling_failed"
    assert result.video_url is None
    assert result.raw_response["poll_error_count"] == 2


def test_run_logs_success_only_when_video_url_exists(mocker: MockerFixture) -> None:
    """動画 URL があるときのみ成功ログを出力すること."""
    expected = VideoGenerationResult(
        video_url="https://example.com/result.mp4",
        request_id="req-log-success",
        job_id=None,
        status="succeeded",
        raw_response={"ok": True},
    )
    mock_client = MagicMock()
    mocker.patch.object(mock_client, "generate_image_to_video", return_value=expected)
    mock_info = mocker.patch(
        "grok_images.application.usecases.generate_i2v.logger.info"
    )
    mock_warning = mocker.patch(
        "grok_images.application.usecases.generate_i2v.logger.warning"
    )
    use_case = GenerateI2VUseCase(client=mock_client)

    use_case.run(
        source_image_url="https://example.com/input.png",
        prompt="pan camera slowly",
        duration_seconds=5,
        resolution="480p",
        output_format="mp4",
    )

    assert any(
        call.args[0] == "i2v 生成が成功した" for call in mock_info.call_args_list
    )
    assert not any(
        call.args[0] == "i2v 生成が未完了または失敗で終了した"
        for call in mock_warning.call_args_list
    )


def test_run_logs_warning_when_polling_failed(mocker: MockerFixture) -> None:
    """polling_failed 時に成功ログではなく警告ログを出すこと."""
    initial = VideoGenerationResult(
        video_url=None,
        request_id="req-log-failed",
        job_id="job-log-failed",
        status="queued",
        raw_response={"status": "queued"},
    )
    mock_client = MagicMock()
    mocker.patch.object(mock_client, "generate_image_to_video", return_value=initial)
    mocker.patch.object(
        mock_client,
        "get_video_generation",
        side_effect=ApiTemporaryError("temporary"),
    )
    mocker.patch("grok_images.application.usecases.generate_i2v.time.sleep")
    mock_info = mocker.patch(
        "grok_images.application.usecases.generate_i2v.logger.info"
    )
    mock_warning = mocker.patch(
        "grok_images.application.usecases.generate_i2v.logger.warning"
    )
    use_case = GenerateI2VUseCase(
        client=mock_client,
        poll_interval_seconds=0.01,
        poll_max_attempts=4,
        poll_error_retry_limit=2,
    )

    result = use_case.run(
        source_image_url="https://example.com/input.png",
        prompt="pan camera slowly",
        duration_seconds=5,
        resolution="480p",
        output_format="mp4",
    )

    assert result.status == "polling_failed"
    assert not any(
        call.args[0] == "i2v 生成が成功した" for call in mock_info.call_args_list
    )
    assert any(
        call.args[0] == "i2v 生成が未完了または失敗で終了した"
        for call in mock_warning.call_args_list
    )


def test_run_retries_with_job_id_when_request_id_poll_fails(
    mocker: MockerFixture,
) -> None:
    """request_id ポーリング失敗時に job_id で再試行できること."""
    initial = VideoGenerationResult(
        video_url=None,
        request_id="req-400",
        job_id="job-400",
        status="queued",
        raw_response={"status": "queued"},
    )
    finished = VideoGenerationResult(
        video_url="https://example.com/final.mp4",
        request_id="req-400",
        job_id="job-400",
        status="succeeded",
        raw_response={"status": "succeeded"},
    )
    mock_client = MagicMock()
    mocker.patch.object(mock_client, "generate_image_to_video", return_value=initial)

    def _poll_side_effect(target_id: str) -> VideoGenerationResult:
        if target_id == "req-400":
            raise ApiTemporaryError("request_id not found")
        return finished

    mock_get = mocker.patch.object(
        mock_client,
        "get_video_generation",
        side_effect=_poll_side_effect,
    )
    mocker.patch("grok_images.application.usecases.generate_i2v.time.sleep")
    use_case = GenerateI2VUseCase(
        client=mock_client, poll_interval_seconds=0.01, poll_max_attempts=2
    )

    result = use_case.run(
        source_image_url="https://example.com/input.png",
        prompt="pan camera slowly",
        duration_seconds=5,
        resolution="480p",
        output_format="mp4",
    )

    assert result == finished
    assert mock_get.call_count == 2
    assert mock_get.call_args_list[0].args[0] == "req-400"
    assert mock_get.call_args_list[1].args[0] == "job-400"


def test_run_returns_blocked_when_polling_gets_moderation_error(
    mocker: MockerFixture,
) -> None:
    """ポーリング中にモデレーション拒否された場合 blocked を返すこと."""
    initial = VideoGenerationResult(
        video_url=None,
        request_id="req-500",
        job_id="job-500",
        status="queued",
        raw_response={"status": "queued"},
    )
    mock_client = MagicMock()
    mocker.patch.object(mock_client, "generate_image_to_video", return_value=initial)
    mocker.patch.object(
        mock_client,
        "get_video_generation",
        side_effect=ApiInputError("Generated video rejected by content moderation."),
    )
    mocker.patch("grok_images.application.usecases.generate_i2v.time.sleep")
    use_case = GenerateI2VUseCase(
        client=mock_client, poll_interval_seconds=0.01, poll_max_attempts=2
    )

    result = use_case.run(
        source_image_url="https://example.com/input.png",
        prompt="pan camera slowly",
        duration_seconds=5,
        resolution="480p",
        output_format="mp4",
    )

    assert result.status == "blocked"
    assert result.video_url is None
    assert "moderation" in str(result.raw_response["error"]).lower()
