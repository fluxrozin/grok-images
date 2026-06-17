from pathlib import Path
from unittest.mock import MagicMock

import gradio as gr
import pytest
import requests
from pytest_mock import MockerFixture

from grok_images.domain.models import GenerationResult, VideoGenerationResult
from grok_images.errors import (
    ApiAuthenticationError,
    ApiInputError,
    ApiTemporaryError,
    ApiTimeoutError,
    GrokImagesError,
    InputValidationError,
)
from grok_images.ui.handlers import (
    _build_image_data_url,
    _build_video_data_url,
    _download_file_to_temp_path,
    _download_image_to_temp_file,
    _infer_suffix_from_url_or_type,
    _resolve_audit_event,
    _select_result_url,
    apply_i2i_result_to_i2v_source,
    apply_prompt_history_selection,
    build_i2i_download_value,
    build_i2v_download_value,
    build_v2v_download_value,
    download_i2i_result_file,
    download_i2v_result_file,
    download_v2v_result_file,
    load_i2i_source_image_from_i2i_result,
    load_i2i_source_image_from_url,
    load_i2v_source_image_from_url,
    load_i2v_source_image_from_i2i_result,
    load_v2v_source_video_from_i2v_result,
    load_v2v_source_video_from_url,
    load_v2v_source_video_from_v2v_result,
    prepare_i2i_download_file,
    prepare_i2v_download_file,
    prepare_v2v_download_file,
    run_i2i_generation,
    run_i2v_generation,
    run_v2v_generation,
    select_i2i_result_url,
    _coerce_v2v_extension_duration_seconds,
    update_v2v_extend_duration_visibility,
)


def _history_store_disabled() -> MagicMock:
    """履歴無効相当（Dropdown 更新は skip）."""
    store = MagicMock()
    store.enabled = False
    return store


def _gallery_select_evt(
    *,
    index: object | None = None,
    value: object | None = None,
    selected: bool = True,
) -> gr.SelectData:
    """テスト用の Gallery 選択イベント."""
    return gr.SelectData(None, {"index": index, "value": value, "selected": selected})


def test_infer_suffix_detects_mp4_from_url() -> None:
    """URL 拡張子から mp4 を推定できること."""
    suffix = _infer_suffix_from_url_or_type(
        "https://example.com/videos/result.mp4?token=abc", "application/octet-stream"
    )
    assert suffix == ".mp4"


def test_infer_suffix_detects_webm_from_content_type() -> None:
    """Content-Type から webm を推定できること."""
    suffix = _infer_suffix_from_url_or_type(
        "https://example.com/download?id=1", "video/webm"
    )
    assert suffix == ".webm"


def test_infer_suffix_detects_mp4_from_content_type() -> None:
    """Content-Type から mp4 を推定できること."""
    suffix = _infer_suffix_from_url_or_type(
        "https://example.com/download?id=2", "video/mp4"
    )
    assert suffix == ".mp4"


def test_resolve_audit_event_pre_moderation_path() -> None:
    """API未送信時は pre_moderation 系イベントになること."""
    event, phase = _resolve_audit_event(
        api_moderation_result="not_sent",
        status="review",
    )
    assert event == "pre_moderation_decided"
    assert phase == "pre_moderation"


def test_resolve_audit_event_api_failure_path() -> None:
    """API 失敗系は api_request_failed へ正規化されること."""
    event, phase = _resolve_audit_event(
        api_moderation_result="temporary_error",
        status="failed",
    )
    assert event == "api_request_failed"
    assert phase == "api"


def test_resolve_audit_event_polling_failed_path() -> None:
    """ポーリング失敗は post_process 完了イベントへ正規化すること."""
    event, phase = _resolve_audit_event(
        api_moderation_result="polling_failed",
        status="failed",
    )
    assert event == "api_request_completed"
    assert phase == "post_process"


@pytest.mark.parametrize(
    ("url", "content_type", "expected"),
    [
        ("https://example.com/a", "image/jpeg", ".jpg"),
        ("https://example.com/a", "image/png", ".png"),
        ("https://example.com/a", "image/webp", ".webp"),
        ("https://example.com/a", "image/gif", ".gif"),
        ("https://example.com/a", "video/mp4", ".mp4"),
        ("https://example.com/a", "video/webm", ".webm"),
        ("https://example.com/a", "unknown/type", ".png"),
    ],
)
def test_infer_suffix_covers_all_content_type_branches(
    url: str, content_type: str, expected: str
) -> None:
    """content-type 判定の全分岐を網羅すること."""
    assert _infer_suffix_from_url_or_type(url, content_type) == expected


def test_load_i2i_source_image_from_url_handles_empty_input() -> None:
    """i2i URL ロードで URL 未入力時は失敗状態を返すこと."""
    loaded_path, status = load_i2i_source_image_from_url(" ")
    assert loaded_path is None
    assert "[failed]" in status


def test_load_i2i_source_image_from_url_handles_download_error(
    mocker: MockerFixture,
) -> None:
    """i2i URL ロードで取得失敗時は失敗状態を返すこと."""
    mocker.patch(
        "grok_images.ui.handlers._download_image_to_temp_file",
        side_effect=requests.RequestException("down failed"),
    )
    loaded_path, status = load_i2i_source_image_from_url(
        "https://example.com/input.png"
    )
    assert loaded_path is None
    assert "[failed]" in status


def test_load_i2v_source_image_from_i2i_result_success(mocker: MockerFixture) -> None:
    """i2v の i2i 結果ロードが成功したとき保存先を返すこと."""
    mocker.patch(
        "grok_images.ui.handlers._download_image_to_temp_file",
        return_value="/tmp/loaded.png",
    )
    loaded_path, status = load_i2v_source_image_from_i2i_result(
        "https://example.com/result.png"
    )
    assert loaded_path == "/tmp/loaded.png"
    assert "[succeeded]" in status


def test_load_i2i_source_image_from_url_success(mocker: MockerFixture) -> None:
    """i2i URL ロード成功時に成功状態を返すこと."""
    mocker.patch(
        "grok_images.ui.handlers._download_image_to_temp_file",
        return_value="/tmp/i2i_input.png",
    )
    loaded_path, status = load_i2i_source_image_from_url(
        "https://example.com/input.png"
    )
    assert loaded_path == "/tmp/i2i_input.png"
    assert "[succeeded]" in status


def test_load_i2i_source_image_from_i2i_result_success(mocker: MockerFixture) -> None:
    """i2i 結果 URL ロード成功時に成功状態を返すこと."""
    mocker.patch(
        "grok_images.ui.handlers._download_image_to_temp_file",
        return_value="/tmp/i2i_result.png",
    )
    loaded_path, status = load_i2i_source_image_from_i2i_result(
        "https://example.com/result.png"
    )
    assert loaded_path == "/tmp/i2i_result.png"
    assert "[succeeded]" in status


def test_load_i2v_source_image_from_url_success(mocker: MockerFixture) -> None:
    """i2v URL ロード成功時に成功状態を返すこと."""
    mocker.patch(
        "grok_images.ui.handlers._download_image_to_temp_file",
        return_value="/tmp/i2v_input.png",
    )
    loaded_path, status = load_i2v_source_image_from_url(
        "https://example.com/input.png"
    )
    assert loaded_path == "/tmp/i2v_input.png"
    assert "[succeeded]" in status


def test_download_result_files_handle_empty_inputs() -> None:
    """結果ダウンロードで URL 未入力時は失敗状態を返すこと."""
    i2i_path, i2i_status = download_i2i_result_file(" ")
    i2v_path, i2v_status = download_i2v_result_file(" ")
    assert i2i_path is None
    assert i2v_path is None
    assert "[failed]" in i2i_status
    assert "[failed]" in i2v_status


def test_download_result_files_cover_error_and_success(mocker: MockerFixture) -> None:
    """結果ダウンロードの失敗系と成功系を網羅すること."""
    mocker.patch(
        "grok_images.ui.handlers._download_file_to_temp_path",
        side_effect=requests.RequestException("download failed"),
    )
    i2i_path, i2i_status = download_i2i_result_file("https://example.com/a.png")
    i2v_path, i2v_status = download_i2v_result_file("https://example.com/a.mp4")
    assert i2i_path is None
    assert i2v_path is None
    assert "[failed]" in i2i_status
    assert "[failed]" in i2v_status

    mocker.patch(
        "grok_images.ui.handlers._download_file_to_temp_path",
        return_value="/tmp/downloaded.bin",
    )
    ok_i2i_path, ok_i2i_status = download_i2i_result_file("https://example.com/a.png")
    ok_i2v_path, ok_i2v_status = download_i2v_result_file("https://example.com/a.mp4")
    assert ok_i2i_path == "/tmp/downloaded.bin"
    assert ok_i2v_path == "/tmp/downloaded.bin"
    assert "[succeeded]" in ok_i2i_status
    assert "[succeeded]" in ok_i2v_status


def test_prepare_download_file_delegates(mocker: MockerFixture) -> None:
    """ダウンロード準備が各ダウンロード関数へ委譲されること."""
    mock_i2i = mocker.patch(
        "grok_images.ui.handlers.download_i2i_result_file",
        return_value=("/tmp/a.png", "ok"),
    )
    mock_i2v = mocker.patch(
        "grok_images.ui.handlers.download_i2v_result_file",
        return_value=("/tmp/b.mp4", "ok"),
    )
    assert prepare_i2i_download_file("https://example.com/a.png", "current") == (
        "/tmp/a.png",
        "ok",
    )
    assert prepare_i2v_download_file("https://example.com/b.mp4", "current") == (
        "/tmp/b.mp4",
        "ok",
    )
    assert mock_i2i.call_count == 1
    assert mock_i2v.call_count == 1


def test_prepare_download_file_keeps_status_when_result_url_is_empty() -> None:
    """結果 URL が空のとき既存ステータスを上書きしないこと."""
    assert prepare_i2i_download_file(" ", "[failed] mode=i2i old status") == (
        None,
        "[failed] mode=i2i old status",
    )
    assert prepare_i2v_download_file(" ", "[failed] mode=i2v old status") == (
        None,
        "[failed] mode=i2v old status",
    )


def test_build_download_value_returns_input_as_is() -> None:
    """ダウンロード value ビルダーが入力値をそのまま返すこと."""
    assert build_i2i_download_value("/tmp/a.png") == "/tmp/a.png"
    assert build_i2v_download_value("/tmp/b.mp4") == "/tmp/b.mp4"


def test_select_i2i_result_url_handles_edge_cases() -> None:
    """選択 URL 反映で入力不正時に失敗状態を返すこと."""

    empty_url, empty_status = select_i2i_result_url(None, _gallery_select_evt(index=0))
    invalid_url, invalid_status = select_i2i_result_url(
        ["https://example.com/a.png"], _gallery_select_evt(index="0")
    )
    range_url, range_status = select_i2i_result_url(
        ["https://example.com/a.png"], _gallery_select_evt(index=2)
    )
    assert empty_url == ""
    assert invalid_url == "https://example.com/a.png"
    assert range_url == ""
    assert "[failed]" in empty_status
    assert "[succeeded]" in invalid_status
    assert "[failed]" in range_status


def test_select_i2i_result_url_returns_selected_url() -> None:
    """選択 URL 反映でインデックスに対応する URL を返すこと."""

    selected_url, status = select_i2i_result_url(
        ["https://example.com/a.png", "https://example.com/b.png"],
        _gallery_select_evt(index=1),
    )
    assert selected_url == "https://example.com/b.png"
    assert "[succeeded]" in status


def test_select_i2i_result_url_supports_dict_event_without_value() -> None:
    """value を持たない辞書イベントデータでも選択 URL を返せること."""
    selected_url, status = select_i2i_result_url(
        ["https://example.com/a.png", "https://example.com/b.png"],
        _gallery_select_evt(index=1, value=None),
    )
    assert selected_url == "https://example.com/b.png"
    assert "[succeeded]" in status


def test_select_i2i_result_url_fails_when_dict_event_lacks_valid_index() -> None:
    """辞書イベントデータに有効 index がない場合は最新 URL を維持すること."""
    selected_url, status = select_i2i_result_url(
        ["https://example.com/a.png"],
        _gallery_select_evt(index=None, value=None),
    )
    assert selected_url == "https://example.com/a.png"
    assert "[succeeded]" in status


def test_select_i2i_result_url_keeps_latest_when_event_data_is_none() -> None:
    """イベント情報が無い場合は最新 URL を維持すること."""
    selected_url, status = _select_result_url(
        mode="i2i",
        generated_urls=[
            "https://example.com/a.png",
            "https://example.com/b.png",
        ],
        event_data=None,
    )
    assert selected_url == "https://example.com/b.png"
    assert "[succeeded]" in status


def test_select_i2i_result_url_supports_tuple_index_event_data() -> None:
    """tuple index 形式の選択イベントでも URL を反映できること."""
    selected_url, status = select_i2i_result_url(
        [
            "https://example.com/a.png",
            "https://example.com/b.png",
            "https://example.com/c.png",
        ],
        _gallery_select_evt(index=(1, 0), value=None),
    )
    assert selected_url == "https://example.com/c.png"
    assert "[succeeded]" in status


def test_select_i2i_result_url_falls_back_to_value_when_index_missing() -> None:
    """index が無い選択イベントでも value から URL を復元できること."""
    selected_url, status = select_i2i_result_url(
        ["https://example.com/a.png", "https://example.com/b.png"],
        _gallery_select_evt(index=None, value="https://example.com/a.png"),
    )
    assert selected_url == "https://example.com/a.png"
    assert "[succeeded]" in status


def test_apply_prompt_history_selection_skips_when_empty() -> None:
    """履歴未選択時は Textbox を更新しないこと."""
    assert apply_prompt_history_selection(None) == gr.skip()
    assert apply_prompt_history_selection("") == gr.skip()
    assert apply_prompt_history_selection("   ") == gr.skip()


def test_apply_prompt_history_selection_returns_stripped_text() -> None:
    """選択値の前後空白を除去して返すこと."""
    assert apply_prompt_history_selection("  abc  ") == "abc"


def test_run_i2i_generation_records_prompt_when_history_enabled() -> None:
    """i2i 成功時に履歴ストアへプロンプトを記録すること."""
    mock_use_case = MagicMock()
    mock_use_case.run.return_value = GenerationResult(
        image_url="https://example.com/x.png",
        image_urls=["https://example.com/x.png"],
        request_id="req-hist",
        raw_response={"ok": True},
    )
    store = MagicMock()
    store.enabled = True
    store.record_successful_prompt.return_value = ["trimmed"]
    run_i2i_generation(
        "/tmp/input.png",
        "  trimmed  ",
        "grok-imagine-image",
        1,
        "既定",
        [],
        mock_use_case,
        store,
    )
    store.record_successful_prompt.assert_called_once_with("i2i", "trimmed")


def test_apply_i2i_result_to_i2v_source_handles_empty_and_success() -> None:
    """i2i 結果 URL の i2v 反映で空入力と成功を判定できること."""
    empty_url, empty_status = apply_i2i_result_to_i2v_source(" ")
    valid_url, valid_status = apply_i2i_result_to_i2v_source(
        "https://example.com/i2i.png"
    )
    assert empty_url == ""
    assert "[failed]" in empty_status
    assert valid_url == "https://example.com/i2i.png"
    assert "[succeeded]" in valid_status


def test_run_i2i_generation_maps_exceptions_to_failed_status() -> None:
    """i2i 実行で主要例外を失敗状態へ変換すること."""
    exceptions = [
        ApiAuthenticationError("auth"),
        ApiInputError("input"),
        InputValidationError("invalid"),
        ApiTimeoutError("timeout"),
        ApiTemporaryError("temporary"),
        GrokImagesError("generic"),
    ]
    for error in exceptions:
        mock_use_case = MagicMock()
        mock_use_case.run.side_effect = error
        result = run_i2i_generation(
            "/tmp/input.png",
            "prompt",
            "grok-imagine-image",
            1,
            "既定",
            [],
            mock_use_case,
            _history_store_disabled(),
        )
        assert result[0] == []
        assert result[1] == ""
        assert "[failed]" in result[3]


def test_run_i2v_generation_maps_exceptions_to_failed_status() -> None:
    """i2v 実行で主要例外を失敗状態へ変換すること."""
    exceptions = [
        ApiAuthenticationError("auth"),
        ApiInputError("input"),
        InputValidationError("invalid"),
        ApiTimeoutError("timeout"),
        ApiTemporaryError("temporary"),
        GrokImagesError("generic"),
    ]
    for error in exceptions:
        mock_use_case = MagicMock()
        mock_use_case.run.side_effect = error
        result = run_i2v_generation(
            None,
            "https://example.com/input.png",
            "prompt",
            "grok-imagine-video",
            5,
            "480p",
            "mp4",
            [],
            [],
            mock_use_case,
            _history_store_disabled(),
        )
        assert result[0] == []
        assert result[1] == ""
        assert "[failed]" in result[5]


def test_run_i2v_generation_maps_status_branches() -> None:
    """i2v 実行で各ステータス分岐を返せること."""
    queued_result = VideoGenerationResult(
        video_url=None,
        request_id="req-queued",
        job_id="job-1",
        status="queued",
        raw_response={},
    )
    timed_out_result = VideoGenerationResult(
        video_url=None,
        request_id="req-timeout",
        job_id="job-2",
        status="timed_out",
        raw_response={},
    )
    polling_failed_result = VideoGenerationResult(
        video_url=None,
        request_id="req-poll",
        job_id="job-3",
        status="polling_failed",
        raw_response={},
    )
    unknown_result = VideoGenerationResult(
        video_url=None,
        request_id="req-unknown",
        job_id=None,
        status="weird",
        raw_response={},
    )
    blocked_result = VideoGenerationResult(
        video_url=None,
        request_id="req-blocked",
        job_id="job-blocked",
        status="blocked",
        raw_response={"error": "Generated video rejected by content moderation."},
    )
    for current in [
        queued_result,
        timed_out_result,
        polling_failed_result,
        unknown_result,
        blocked_result,
    ]:
        mock_use_case = MagicMock()
        mock_use_case.run.return_value = current
        result = run_i2v_generation(
            None,
            "https://example.com/input.png",
            "prompt",
            "grok-imagine-video",
            5,
            "480p",
            "mp4",
            [],
            [],
            mock_use_case,
            _history_store_disabled(),
        )
        assert result[0] == []
        assert result[1] == ""

    blocked_use_case = MagicMock()
    blocked_use_case.run.return_value = blocked_result
    blocked_result_view = run_i2v_generation(
        None,
        "https://example.com/input.png",
        "prompt",
        "grok-imagine-video",
        5,
        "480p",
        "mp4",
        [],
        [],
        blocked_use_case,
        _history_store_disabled(),
    )
    assert "[failed]" in blocked_result_view[5]
    assert "モデレーションにより動画生成が拒否された" in blocked_result_view[5]


def test_run_i2i_generation_returns_failed_when_source_image_missing() -> None:
    """i2i 入力画像がない場合に即時失敗すること."""
    result = run_i2i_generation(
        None,
        "prompt",
        "grok-imagine-image",
        1,
        "既定",
        [],
        MagicMock(),
        _history_store_disabled(),
    )
    assert result[0] == []
    assert "[failed]" in result[3]


def test_run_i2i_generation_appends_new_images_to_existing_gallery() -> None:
    """i2i 成功時に既存ギャラリーへ新規画像を追記すること."""
    mock_use_case = MagicMock()
    mock_use_case.run.return_value = GenerationResult(
        image_url="https://example.com/new.png",
        image_urls=["https://example.com/new.png", "https://example.com/new2.png"],
        request_id="req-append",
        raw_response={"ok": True},
    )

    result = run_i2i_generation(
        "/tmp/input.png",
        "prompt",
        "grok-imagine-image",
        2,
        "既定",
        ["https://example.com/old.png"],
        mock_use_case,
        _history_store_disabled(),
    )

    gallery_update = result[0]
    assert isinstance(gallery_update, gr.Gallery)
    assert gallery_update.selected_index == 2
    assert result[1] == "https://example.com/new2.png"
    assert result[2] == [
        "https://example.com/old.png",
        "https://example.com/new.png",
        "https://example.com/new2.png",
    ]


def test_run_i2v_generation_appends_new_videos_to_existing_gallery(
    mocker: MockerFixture,
) -> None:
    """i2v 成功時に既存ギャラリーへ新規動画を追記すること."""
    mock_use_case = MagicMock()
    mock_use_case.run.return_value = VideoGenerationResult(
        video_url="https://example.com/new.mp4",
        request_id="req-i2v-append",
        job_id=None,
        status="succeeded",
        raw_response={"ok": True},
    )
    mocker.patch(
        "grok_images.ui.handlers._build_video_gallery_item",
        return_value="/tmp/new_gallery.mp4",
    )
    mocker.patch(
        "grok_images.ui.handlers.prepare_i2v_download_file",
        return_value=(
            "/tmp/new_download.mp4",
            "[succeeded] mode=i2v download prepared",
        ),
    )

    result = run_i2v_generation(
        None,
        "https://example.com/input.png",
        "prompt",
        "grok-imagine-video",
        5,
        "480p",
        "mp4",
        ["https://example.com/old.mp4"],
        ["/tmp/old_gallery.mp4"],
        mock_use_case,
        _history_store_disabled(),
    )

    gallery_update = result[0]
    assert isinstance(gallery_update, gr.Gallery)
    assert gallery_update.selected_index == 1
    assert result[2] == ["https://example.com/old.mp4", "https://example.com/new.mp4"]
    assert result[1] == "https://example.com/new.mp4"
    assert result[4] == "/tmp/new_download.mp4"


def test_run_i2v_generation_uses_local_image_when_source_path_given(
    mocker: MockerFixture,
) -> None:
    """i2v でローカル画像パス指定時に data URL を使うこと."""
    mocker.patch(
        "grok_images.ui.handlers._build_image_data_url",
        return_value="data:image/png;base64,abc",
    )
    mock_use_case = MagicMock()
    mock_use_case.run.return_value = VideoGenerationResult(
        video_url=None,
        request_id="req-queued-nojob",
        job_id=None,
        status="queued",
        raw_response={},
    )

    result = run_i2v_generation(
        "/tmp/local.png",
        "https://example.com/ignored.png",
        "prompt",
        "grok-imagine-video",
        5,
        "480p",
        "mp4",
        [],
        [],
        mock_use_case,
        _history_store_disabled(),
    )

    assert result[0] == []
    assert result[4] is None
    assert "[queued]" in result[5]
    assert "job_id=" not in result[5]
    run_kwargs = mock_use_case.run.call_args.kwargs
    assert run_kwargs["source_image_url"] == "data:image/png;base64,abc"


def test_download_image_to_temp_file_writes_content(mocker: MockerFixture) -> None:
    """画像ダウンロードが一時ファイルを書き出すこと."""

    class _Response:
        headers = {"content-type": "image/png"}
        content = b"img-bytes"

        def raise_for_status(self) -> None:
            return None

    mocker.patch("grok_images.ui.handlers.requests.get", return_value=_Response())
    loaded_path = _download_image_to_temp_file(" https://example.com/a.png ")
    assert Path(loaded_path).suffix == ".png"
    assert Path(loaded_path).read_bytes() == b"img-bytes"
    Path(loaded_path).unlink(missing_ok=True)


def test_download_file_to_temp_path_writes_content(mocker: MockerFixture) -> None:
    """ファイルダウンロードが prefix 指定で一時保存されること."""

    class _Response:
        headers = {"content-type": "video/mp4"}
        content = b"video-bytes"

        def raise_for_status(self) -> None:
            return None

    mocker.patch("grok_images.ui.handlers.requests.get", return_value=_Response())
    loaded_path = _download_file_to_temp_path(
        " https://example.com/a.mp4 ", prefix="grok_test_"
    )
    assert Path(loaded_path).name.startswith("grok_test_")
    assert Path(loaded_path).suffix == ".mp4"
    assert Path(loaded_path).read_bytes() == b"video-bytes"
    Path(loaded_path).unlink(missing_ok=True)


def test_build_image_data_url_uses_expected_content_type(tmp_path: Path) -> None:
    """ローカル画像を data URL に変換できること."""
    jpg_path = tmp_path / "a.jpg"
    jpg_path.write_bytes(b"abc")
    webp_path = tmp_path / "b.webp"
    webp_path.write_bytes(b"abc")
    bin_path = tmp_path / "c.bin"
    bin_path.write_bytes(b"abc")

    jpg_data_url = _build_image_data_url(str(jpg_path))
    webp_data_url = _build_image_data_url(str(webp_path))
    bin_data_url = _build_image_data_url(str(bin_path))

    assert jpg_data_url.startswith("data:image/jpeg;base64,")
    assert webp_data_url.startswith("data:image/webp;base64,")
    assert bin_data_url.startswith("data:application/octet-stream;base64,")


def test_build_image_data_url_supports_png_and_gif(tmp_path: Path) -> None:
    """data URL 変換で png/gif も判定できること."""
    png_path = tmp_path / "a.png"
    png_path.write_bytes(b"abc")
    gif_path = tmp_path / "a.gif"
    gif_path.write_bytes(b"abc")

    png_data_url = _build_image_data_url(str(png_path))
    gif_data_url = _build_image_data_url(str(gif_path))

    assert png_data_url.startswith("data:image/png;base64,")
    assert gif_data_url.startswith("data:image/gif;base64,")


def test_load_i2i_source_image_from_i2i_result_covers_empty_and_error(
    mocker: MockerFixture,
) -> None:
    """i2i 結果 URL ロードの空入力と失敗分岐を通すこと."""
    empty_path, empty_status = load_i2i_source_image_from_i2i_result(" ")
    assert empty_path is None
    assert "[failed]" in empty_status

    mocker.patch(
        "grok_images.ui.handlers._download_image_to_temp_file",
        side_effect=requests.RequestException("failed"),
    )
    err_path, err_status = load_i2i_source_image_from_i2i_result(
        "https://example.com/result.png"
    )
    assert err_path is None
    assert "[failed]" in err_status


def test_load_i2v_source_image_from_url_covers_empty_and_error(
    mocker: MockerFixture,
) -> None:
    """i2v URL ロードの空入力と失敗分岐を通すこと."""
    empty_path, empty_status = load_i2v_source_image_from_url(" ")
    assert empty_path is None
    assert "[failed]" in empty_status

    mocker.patch(
        "grok_images.ui.handlers._download_image_to_temp_file",
        side_effect=requests.RequestException("failed"),
    )
    err_path, err_status = load_i2v_source_image_from_url(
        "https://example.com/input.png"
    )
    assert err_path is None
    assert "[failed]" in err_status


def test_load_i2v_source_image_from_i2i_result_covers_empty_and_error(
    mocker: MockerFixture,
) -> None:
    """i2v の i2i 結果ロードで空入力と失敗分岐を通すこと."""
    empty_path, empty_status = load_i2v_source_image_from_i2i_result(" ")
    assert empty_path is None
    assert "[failed]" in empty_status

    mocker.patch(
        "grok_images.ui.handlers._download_image_to_temp_file",
        side_effect=requests.RequestException("failed"),
    )
    err_path, err_status = load_i2v_source_image_from_i2i_result(
        "https://example.com/result.png"
    )
    assert err_path is None
    assert "[failed]" in err_status


def test_load_v2v_source_video_from_url_covers_empty_and_error(
    mocker: MockerFixture,
) -> None:
    """v2v URL ロードの空入力と失敗分岐を通すこと."""
    empty_path, empty_status = load_v2v_source_video_from_url(" ")
    assert empty_path is None
    assert "[failed]" in empty_status

    mocker.patch(
        "grok_images.ui.handlers._download_file_to_temp_path",
        side_effect=requests.RequestException("failed"),
    )
    err_path, err_status = load_v2v_source_video_from_url(
        "https://example.com/input.mp4"
    )
    assert err_path is None
    assert "[failed]" in err_status


def test_load_v2v_source_video_from_i2v_result_covers_empty_and_error(
    mocker: MockerFixture,
) -> None:
    """v2v の i2v 結果ロードで空入力と失敗分岐を通すこと."""
    empty_path, empty_status = load_v2v_source_video_from_i2v_result(" ")
    assert empty_path is None
    assert "[failed]" in empty_status

    mocker.patch(
        "grok_images.ui.handlers._download_file_to_temp_path",
        side_effect=requests.RequestException("failed"),
    )
    err_path, err_status = load_v2v_source_video_from_i2v_result(
        "https://example.com/result.mp4"
    )
    assert err_path is None
    assert "[failed]" in err_status


def test_load_v2v_source_video_from_v2v_result_covers_empty_and_error(
    mocker: MockerFixture,
) -> None:
    """v2v の v2v 結果ロードで空入力と失敗分岐を通すこと."""
    empty_path, empty_status = load_v2v_source_video_from_v2v_result(" ")
    assert empty_path is None
    assert "[failed]" in empty_status

    mocker.patch(
        "grok_images.ui.handlers._download_file_to_temp_path",
        side_effect=requests.RequestException("failed"),
    )
    err_path, err_status = load_v2v_source_video_from_v2v_result(
        "https://example.com/result.mp4"
    )
    assert err_path is None
    assert "[failed]" in err_status


def test_download_v2v_result_file_covers_error_and_success(
    mocker: MockerFixture,
) -> None:
    """v2v 結果ダウンロードの失敗系と成功系を網羅すること."""
    mocker.patch(
        "grok_images.ui.handlers._download_file_to_temp_path",
        side_effect=requests.RequestException("download failed"),
    )
    ng_path, ng_status = download_v2v_result_file("https://example.com/a.mp4")
    assert ng_path is None
    assert "[failed]" in ng_status

    mocker.patch(
        "grok_images.ui.handlers._download_file_to_temp_path",
        return_value="/tmp/downloaded-v2v.mp4",
    )
    ok_path, ok_status = download_v2v_result_file("https://example.com/a.mp4")
    assert ok_path == "/tmp/downloaded-v2v.mp4"
    assert "[succeeded]" in ok_status


def test_prepare_v2v_download_file_delegates(mocker: MockerFixture) -> None:
    """v2v ダウンロード準備が委譲されること."""
    mock_v2v = mocker.patch(
        "grok_images.ui.handlers.download_v2v_result_file",
        return_value=("/tmp/c.mp4", "ok"),
    )
    assert prepare_v2v_download_file("https://example.com/c.mp4", "current") == (
        "/tmp/c.mp4",
        "ok",
    )
    assert mock_v2v.call_count == 1


def test_prepare_v2v_download_file_keeps_status_when_result_url_is_empty() -> None:
    """v2v 結果 URL が空のとき既存ステータスを上書きしないこと."""
    assert prepare_v2v_download_file(" ", "[failed] mode=v2v old status") == (
        None,
        "[failed] mode=v2v old status",
    )


def test_build_v2v_download_value_returns_input_as_is() -> None:
    """v2v ダウンロード value ビルダーが入力値を返すこと."""
    assert build_v2v_download_value("/tmp/c.mp4") == "/tmp/c.mp4"


def test_update_v2v_extend_duration_visibility_matches_mode() -> None:
    """延長モード時のみ延長秒数 UI を表示する更新値とすること."""
    assert update_v2v_extend_duration_visibility("edit")["visible"] is False
    assert update_v2v_extend_duration_visibility("extend")["visible"] is True
    assert update_v2v_extend_duration_visibility(None)["visible"] is False


def test_coerce_v2v_extension_duration_seconds_accepts_none_and_invalid() -> None:
    """延長秒数が欠損・不正でも既定 5 に落とすこと."""
    assert _coerce_v2v_extension_duration_seconds(None) == 5
    assert _coerce_v2v_extension_duration_seconds(8) == 8
    assert _coerce_v2v_extension_duration_seconds("6") == 6
    assert _coerce_v2v_extension_duration_seconds("bad") == 5


def test_run_v2v_generation_maps_status_branches() -> None:
    """v2v 実行で各ステータス分岐を返せること."""
    queued_result = VideoGenerationResult(
        video_url=None,
        request_id="req-v2v-queued",
        job_id="job-v2v-1",
        status="queued",
        raw_response={},
    )
    timed_out_result = VideoGenerationResult(
        video_url=None,
        request_id="req-v2v-timeout",
        job_id="job-v2v-2",
        status="timed_out",
        raw_response={},
    )
    polling_failed_result = VideoGenerationResult(
        video_url=None,
        request_id="req-v2v-poll",
        job_id="job-v2v-3",
        status="polling_failed",
        raw_response={},
    )
    unknown_result = VideoGenerationResult(
        video_url=None,
        request_id="req-v2v-unknown",
        job_id=None,
        status="weird",
        raw_response={},
    )
    for current in [
        queued_result,
        timed_out_result,
        polling_failed_result,
        unknown_result,
    ]:
        mock_use_case = MagicMock()
        mock_use_case.run.return_value = current
        result = run_v2v_generation(
            None,
            "https://example.com/input.mp4",
            "edit",
            5,
            "prompt",
            "grok-imagine-video",
            [],
            [],
            mock_use_case,
            _history_store_disabled(),
        )
        assert result[0] == []
        assert result[1] == ""


def test_run_v2v_generation_includes_polling_failed_error_detail() -> None:
    """polling_failed 時に詳細エラーをステータス文言へ含めること."""
    mock_use_case = MagicMock()
    mock_use_case.run.return_value = VideoGenerationResult(
        video_url=None,
        request_id="req-v2v-poll-detail",
        job_id="job-v2v-detail",
        status="polling_failed",
        raw_response={"error": "API 一時障害が発生した: 404 Not Found"},
    )

    result = run_v2v_generation(
        None,
        "https://example.com/input.mp4",
        "edit",
        5,
        "prompt",
        "grok-imagine-video",
        [],
        [],
        mock_use_case,
        _history_store_disabled(),
    )

    assert result[0] == []
    assert result[1] == ""
    assert "detail=API 一時障害が発生した: 404 Not Found" in result[4]


def test_run_v2v_generation_uses_local_video_when_source_path_given(
    mocker: MockerFixture,
) -> None:
    """v2v でローカル動画パス指定時に data URL を使うこと."""
    mocker.patch(
        "grok_images.ui.handlers._convert_video_to_mp4_if_needed",
        return_value="/tmp/converted.mp4",
    )
    mocker.patch(
        "grok_images.ui.handlers._build_video_data_url",
        return_value="data:video/mp4;base64,abc",
    )
    mock_use_case = MagicMock()
    mock_use_case.run.return_value = VideoGenerationResult(
        video_url=None,
        request_id="req-v2v-queued-nojob",
        job_id=None,
        status="queued",
        raw_response={},
    )

    result = run_v2v_generation(
        "/tmp/local.mp4",
        "https://example.com/ignored.mp4",
        "edit",
        5,
        "prompt",
        "grok-imagine-video",
        [],
        [],
        mock_use_case,
        _history_store_disabled(),
    )

    assert result[0] == []
    assert "[queued]" in result[4]
    run_kwargs = mock_use_case.run.call_args.kwargs
    assert run_kwargs["source_video_url"] == "data:video/mp4;base64,abc"


def test_run_v2v_generation_fails_when_mp4_conversion_fails(
    mocker: MockerFixture,
) -> None:
    """v2v の mp4 変換失敗時は入力不備として扱うこと."""
    mocker.patch(
        "grok_images.ui.handlers._convert_video_to_mp4_if_needed",
        side_effect=InputValidationError("動画を mp4 に変換できない"),
    )
    mock_use_case = MagicMock()

    result = run_v2v_generation(
        "/tmp/local.mov",
        "",
        "edit",
        5,
        "prompt",
        "grok-imagine-video",
        [],
        [],
        mock_use_case,
        _history_store_disabled(),
    )

    assert result[0] == []
    assert result[1] == ""
    assert "[failed]" in result[4]
    assert "動画を mp4 に変換できない" in result[4]
    assert mock_use_case.run.call_count == 0


def test_run_v2v_generation_appends_new_videos_to_existing_gallery(
    mocker: MockerFixture,
) -> None:
    """v2v 成功時に既存ギャラリーへ新規動画を追記すること."""
    mock_use_case = MagicMock()
    mock_use_case.run.return_value = VideoGenerationResult(
        video_url="https://example.com/new-v2v.mp4",
        request_id="req-v2v-append",
        job_id=None,
        status="succeeded",
        raw_response={"ok": True},
    )
    mocker.patch(
        "grok_images.ui.handlers._build_video_gallery_item",
        return_value="/tmp/new_v2v_gallery.mp4",
    )

    result = run_v2v_generation(
        None,
        "https://example.com/input.mp4",
        "edit",
        5,
        "prompt",
        "grok-imagine-video",
        ["https://example.com/old-v2v.mp4"],
        ["/tmp/old_v2v_gallery.mp4"],
        mock_use_case,
        _history_store_disabled(),
    )

    gallery_update = result[0]
    assert isinstance(gallery_update, gr.Gallery)
    assert gallery_update.selected_index == 1
    assert result[2] == [
        "https://example.com/old-v2v.mp4",
        "https://example.com/new-v2v.mp4",
    ]
    assert result[1] == "https://example.com/new-v2v.mp4"


def test_run_v2v_generation_extend_mode_reports_extend_completion(
    mocker: MockerFixture,
) -> None:
    """延長モード成功時に延長完了のステータス文言とする."""
    mock_use_case = MagicMock()
    mock_use_case.run.return_value = VideoGenerationResult(
        video_url="https://example.com/out.mp4",
        request_id="req-ext-ui",
        job_id=None,
        status="succeeded",
        raw_response={},
    )
    mocker.patch(
        "grok_images.ui.handlers._build_video_gallery_item",
        return_value="/tmp/ext_gallery.mp4",
    )
    result = run_v2v_generation(
        None,
        "https://example.com/in.mp4",
        "extend",
        4,
        "続き",
        "grok-imagine-video",
        [],
        [],
        mock_use_case,
        _history_store_disabled(),
    )
    assert "動画延長が完了した" in result[4]
    assert mock_use_case.run.call_args.kwargs["operation"] == "extend"
    assert mock_use_case.run.call_args.kwargs["extension_duration_seconds"] == 4


def test_build_video_data_url_uses_expected_content_type(tmp_path: Path) -> None:
    """ローカル動画を data URL に変換できること."""
    mp4_path = tmp_path / "a.mp4"
    mp4_path.write_bytes(b"abc")
    webm_path = tmp_path / "b.webm"
    webm_path.write_bytes(b"abc")
    no_suffix_mp4_path = tmp_path / "video_upload_tmp"
    no_suffix_mp4_path.write_bytes(b"\x00\x00\x00\x18ftypisom\x00\x00\x00\x01")
    bin_path = tmp_path / "c.bin"
    bin_path.write_bytes(b"abc")

    mp4_data_url = _build_video_data_url(str(mp4_path))
    webm_data_url = _build_video_data_url(str(webm_path))
    no_suffix_mp4_data_url = _build_video_data_url(str(no_suffix_mp4_path))
    bin_data_url = _build_video_data_url(str(bin_path))

    assert mp4_data_url.startswith("data:video/mp4;base64,")
    assert webm_data_url.startswith("data:video/webm;base64,")
    assert no_suffix_mp4_data_url.startswith("data:video/mp4;base64,")
    assert bin_data_url.startswith("data:application/octet-stream;base64,")
