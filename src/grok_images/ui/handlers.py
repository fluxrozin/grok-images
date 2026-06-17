from __future__ import annotations

import base64
import logging
import subprocess
import tempfile
import uuid
from pathlib import Path
from typing import Callable, ParamSpec, TypeVar, cast
from urllib.parse import urlparse

import gradio as gr
import requests
import structlog
from grok_images.application.services.audit import (
    ApiModerationResult,
    AuditEvent,
    AuditPhase,
    PreModerationDecision,
    emit_audit_log,
)
from grok_images.application.usecases.generate_i2i import GenerateI2IUseCase
from grok_images.application.usecases.generate_i2v import GenerateI2VUseCase
from grok_images.application.usecases.generate_v2v import GenerateV2VUseCase
from grok_images.errors import (
    ApiAuthenticationError,
    ApiInputError,
    ApiTemporaryError,
    ApiTimeoutError,
    GrokImagesError,
    InputValidationError,
)
from grok_images.infrastructure.prompt_history import (
    PromptHistoryStore,
    PromptHistoryTab,
)
from grok_images.structlog_context_types import StructlogContextTokens

logger = logging.getLogger(__name__)
P = ParamSpec("P")
R = TypeVar("R")


def _bind_ui_context(*, mode: str, ui_event: str) -> StructlogContextTokens:
    """UI イベント単位のログ文脈を束縛する."""
    current_context = structlog.contextvars.get_contextvars()
    trace_id = current_context.get("trace_id")
    if not isinstance(trace_id, str) or not trace_id:
        trace_id = uuid.uuid4().hex
    return structlog.contextvars.bind_contextvars(
        mode=mode,
        ui_event=ui_event,
        trace_id=trace_id,
    )


def _reset_ui_context(tokens: StructlogContextTokens) -> None:
    """束縛した UI イベント文脈を解除する."""
    structlog.contextvars.reset_contextvars(**tokens)


def _with_ui_context(
    mode: str, ui_event: str
) -> Callable[[Callable[P, R]], Callable[P, R]]:
    """UI ハンドラへ文脈付与を行うデコレータ."""

    def _decorator(func: Callable[P, R]) -> Callable[P, R]:
        def _wrapper(*args: P.args, **kwargs: P.kwargs) -> R:
            tokens = _bind_ui_context(mode=mode, ui_event=ui_event)
            try:
                return func(*args, **kwargs)
            finally:
                _reset_ui_context(tokens)

        return _wrapper

    return _decorator


def _resolve_audit_event(
    *, api_moderation_result: ApiModerationResult, status: str
) -> tuple[AuditEvent, AuditPhase]:
    if api_moderation_result == "not_sent":
        return "pre_moderation_decided", "pre_moderation"
    if api_moderation_result in {
        "auth_error",
        "input_error",
        "timeout",
        "temporary_error",
    }:
        return "api_request_failed", "api"
    if api_moderation_result in {"succeeded", "accepted"}:
        return "api_request_completed", "api"
    if api_moderation_result in {"timed_out", "polling_failed"}:
        return "api_request_completed", "post_process"
    if status in {"review", "blocked"}:
        return "pre_moderation_decided", "pre_moderation"
    if status in {"timed_out", "polling_failed"}:
        return "api_request_completed", "post_process"
    return "generation_completed", "post_process"


def _audit_i2i(
    *,
    pre_moderation_decision: PreModerationDecision,
    api_moderation_result: ApiModerationResult,
    status: str,
    request_id: str | None = None,
    message: str | None = None,
) -> None:
    event, phase = _resolve_audit_event(
        api_moderation_result=api_moderation_result,
        status=status,
    )
    emit_audit_log(
        logger=logger,
        event=event,
        phase=phase,
        mode="i2i",
        pre_moderation_decision=pre_moderation_decision,
        api_moderation_result=api_moderation_result,
        request_id=request_id,
        job_id=None,
        billing_item="image_generation_request",
        estimated_cost=None,
        status=status,
        message=message,
    )


def _audit_i2v(
    *,
    pre_moderation_decision: PreModerationDecision,
    api_moderation_result: ApiModerationResult,
    status: str,
    request_id: str | None = None,
    job_id: str | None = None,
    message: str | None = None,
) -> None:
    event, phase = _resolve_audit_event(
        api_moderation_result=api_moderation_result,
        status=status,
    )
    emit_audit_log(
        logger=logger,
        event=event,
        phase=phase,
        mode="i2v",
        pre_moderation_decision=pre_moderation_decision,
        api_moderation_result=api_moderation_result,
        request_id=request_id,
        job_id=job_id,
        billing_item="video_generation_request",
        estimated_cost=None,
        status=status,
        message=message,
    )


def _audit_v2v(
    *,
    pre_moderation_decision: PreModerationDecision,
    api_moderation_result: ApiModerationResult,
    status: str,
    request_id: str | None = None,
    job_id: str | None = None,
    message: str | None = None,
) -> None:
    event, phase = _resolve_audit_event(
        api_moderation_result=api_moderation_result,
        status=status,
    )
    emit_audit_log(
        logger=logger,
        event=event,
        phase=phase,
        mode="v2v",
        pre_moderation_decision=pre_moderation_decision,
        api_moderation_result=api_moderation_result,
        request_id=request_id,
        job_id=job_id,
        billing_item="video_edit_request",
        estimated_cost=None,
        status=status,
        message=message,
    )


def _format_job_status(
    *, mode: str, status: str, message: str, request_id: str | None = None
) -> str:
    request_id_text = request_id or "N/A"
    return f"[{status}] mode={mode} request_id={request_id_text} {message}"


def _infer_suffix_from_url_or_type(url: str, content_type: str) -> str:
    parsed_path = Path(urlparse(url).path)
    suffix = parsed_path.suffix.lower()
    if suffix in {".jpg", ".jpeg", ".png", ".webp", ".gif", ".mp4", ".webm"}:
        return suffix

    normalized_type = content_type.lower()
    if "jpeg" in normalized_type or "jpg" in normalized_type:
        return ".jpg"
    if "png" in normalized_type:
        return ".png"
    if "webp" in normalized_type:
        return ".webp"
    if "gif" in normalized_type:
        return ".gif"
    if "mp4" in normalized_type:
        return ".mp4"
    if "webm" in normalized_type:
        return ".webm"
    return ".png"


def _download_image_to_temp_file(image_url: str) -> str:
    """URL 画像を一時ファイルへ保存しファイルパスを返す."""
    normalized_url = image_url.strip()
    response = requests.get(normalized_url, timeout=20)
    response.raise_for_status()

    suffix = _infer_suffix_from_url_or_type(
        normalized_url, response.headers.get("content-type", "")
    )
    with tempfile.NamedTemporaryFile(
        delete=False, prefix="grok_i2i_", suffix=suffix
    ) as file_obj:
        file_obj.write(response.content)
        return file_obj.name


def _download_file_to_temp_path(file_url: str, *, prefix: str) -> str:
    """URL ファイルを一時保存しファイルパスを返す."""
    normalized_url = file_url.strip()
    response = requests.get(normalized_url, timeout=30)
    response.raise_for_status()
    suffix = _infer_suffix_from_url_or_type(
        normalized_url, response.headers.get("content-type", "")
    )
    with tempfile.NamedTemporaryFile(
        delete=False, prefix=prefix, suffix=suffix
    ) as file_obj:
        file_obj.write(response.content)
        return file_obj.name


def _build_video_gallery_item(video_url: str, *, prefix: str) -> str:
    """動画 URL をギャラリー表示向けのローカル一時ファイルへ変換する."""
    try:
        return _download_file_to_temp_path(video_url, prefix=prefix)
    except requests.RequestException:
        logger.warning("動画ギャラリー表示用のダウンロードに失敗した", exc_info=True)
        return video_url


def _build_image_data_url(source_image_path: str) -> str:
    """ローカル画像ファイルを data URL に変換する."""
    path = Path(source_image_path)
    image_bytes = path.read_bytes()
    suffix = path.suffix.lower()
    if suffix in {".jpg", ".jpeg"}:
        content_type = "image/jpeg"
    elif suffix == ".png":
        content_type = "image/png"
    elif suffix == ".webp":
        content_type = "image/webp"
    elif suffix == ".gif":
        content_type = "image/gif"
    else:
        content_type = "application/octet-stream"
    encoded = base64.b64encode(image_bytes).decode("ascii")
    return f"data:{content_type};base64,{encoded}"


def _build_video_data_url(source_video_path: str) -> str:
    """ローカル動画ファイルを data URL に変換する."""
    path = Path(source_video_path)
    video_bytes = path.read_bytes()
    content_type = _infer_video_content_type(path=path, video_bytes=video_bytes)
    encoded = base64.b64encode(video_bytes).decode("ascii")
    return f"data:{content_type};base64,{encoded}"


def _convert_video_to_mp4_if_needed(source_video_path: str) -> str:
    """必要時のみローカル動画を一時 mp4 へ変換して返す."""
    source_path = Path(source_video_path)
    logger.info(
        "v2v 入力動画の mp4 変換判定を開始する",
        extra={
            "source_video_path": source_video_path,
            "source_suffix": source_path.suffix.lower(),
        },
    )
    if source_path.suffix.lower() == ".mp4":
        logger.info(
            "v2v 入力動画は mp4 のため変換をスキップする",
            extra={"source_video_path": source_video_path},
        )
        return source_video_path

    with tempfile.NamedTemporaryFile(
        delete=False, prefix="grok_v2v_input_converted_", suffix=".mp4"
    ) as file_obj:
        output_path = file_obj.name

    command = [
        "ffmpeg",
        "-y",
        "-i",
        source_video_path,
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        "-movflags",
        "+faststart",
        output_path,
    ]
    try:
        subprocess.run(command, check=True, capture_output=True, text=True)
    except FileNotFoundError as error:
        logger.error(
            "ffmpeg が存在しないため v2v 入力動画を mp4 へ変換できない",
            extra={"source_video_path": source_video_path},
            exc_info=True,
        )
        raise InputValidationError(
            "ffmpeg が見つからないため動画を mp4 に変換できない"
        ) from error
    except subprocess.CalledProcessError as error:
        detail = (error.stderr or error.stdout or str(error)).strip()
        logger.warning(
            "v2v 入力動画の mp4 変換に失敗した",
            extra={
                "source_video_path": source_video_path,
                "output_path": output_path,
                "error": detail,
            },
        )
        raise InputValidationError(
            f"動画を mp4 に変換できない。入力形式を確認すること: {detail}"
        ) from error
    logger.info(
        "v2v 入力動画を mp4 へ変換した",
        extra={
            "source_video_path": source_video_path,
            "converted_video_path": output_path,
        },
    )
    return output_path


def _infer_video_content_type(*, path: Path, video_bytes: bytes) -> str:
    """拡張子とヘッダから動画 Content-Type を推定する."""
    suffix = path.suffix.lower()
    if suffix == ".mp4":
        return "video/mp4"
    if suffix == ".webm":
        return "video/webm"

    # 拡張子が欠落した一時ファイルでも MP4 判定できるようにする。
    if len(video_bytes) >= 12 and video_bytes[4:8] == b"ftyp":
        return "video/mp4"
    if video_bytes.startswith(b"\x1a\x45\xdf\xa3"):
        return "video/webm"
    return "application/octet-stream"


def load_i2i_source_image_from_url(image_url: str) -> tuple[str | None, str]:
    """URL から画像を取得し i2i 入力画像として読み込む."""
    normalized_url = image_url.strip()
    if not normalized_url:
        return None, _format_job_status(
            mode="i2i", status="failed", message="画像 URL を入力すること"
        )

    try:
        loaded_path = _download_image_to_temp_file(normalized_url)
    except requests.RequestException as error:
        logger.warning("i2i 画像 URL ロード失敗", exc_info=True)
        return None, _format_job_status(
            mode="i2i", status="failed", message=f"画像 URL の取得に失敗した: {error}"
        )

    return loaded_path, _format_job_status(
        mode="i2i", status="succeeded", message="URL 画像を入力画像へ読み込んだ"
    )


def load_i2i_source_image_from_i2i_result(i2i_image_url: str) -> tuple[str | None, str]:
    """i2i 結果 URL から画像を取得し i2i 入力画像として読み込む."""
    normalized_url = i2i_image_url.strip()
    if not normalized_url:
        return None, _format_job_status(
            mode="i2i", status="failed", message="i2i 結果 URL が存在しない"
        )

    try:
        loaded_path = _download_image_to_temp_file(normalized_url)
    except requests.RequestException as error:
        logger.warning("i2i 結果 URL ロード失敗", exc_info=True)
        return None, _format_job_status(
            mode="i2i",
            status="failed",
            message=f"i2i 結果 URL の取得に失敗した: {error}",
        )

    return loaded_path, _format_job_status(
        mode="i2i", status="succeeded", message="i2i 結果画像を入力画像へ読み込んだ"
    )


def load_i2v_source_image_from_url(image_url: str) -> tuple[str | None, str]:
    """URL から画像を取得し i2v 入力画像として読み込む."""
    normalized_url = image_url.strip()
    if not normalized_url:
        return None, _format_job_status(
            mode="i2v", status="failed", message="画像 URL を入力すること"
        )

    try:
        loaded_path = _download_image_to_temp_file(normalized_url)
    except requests.RequestException as error:
        logger.warning("i2v 画像 URL ロード失敗", exc_info=True)
        return None, _format_job_status(
            mode="i2v", status="failed", message=f"画像 URL の取得に失敗した: {error}"
        )

    return loaded_path, _format_job_status(
        mode="i2v", status="succeeded", message="URL 画像を i2v 入力画像へ読み込んだ"
    )


def load_i2v_source_image_from_i2i_result(i2i_image_url: str) -> tuple[str | None, str]:
    """i2i 結果 URL から画像を取得し i2v 入力画像として読み込む."""
    normalized_url = i2i_image_url.strip()
    if not normalized_url:
        return None, _format_job_status(
            mode="i2v", status="failed", message="i2i 結果 URL が存在しない"
        )

    try:
        loaded_path = _download_image_to_temp_file(normalized_url)
    except requests.RequestException as error:
        logger.warning("i2i 結果 URL ロード失敗", exc_info=True)
        return None, _format_job_status(
            mode="i2v",
            status="failed",
            message=f"i2i 結果 URL の取得に失敗した: {error}",
        )

    return loaded_path, _format_job_status(
        mode="i2v",
        status="succeeded",
        message="i2i 結果画像を i2v 入力画像へ読み込んだ",
    )


def load_v2v_source_video_from_url(video_url: str) -> tuple[str | None, str]:
    """URL から動画を取得し v2v 入力動画として読み込む."""
    normalized_url = video_url.strip()
    if not normalized_url:
        return None, _format_job_status(
            mode="v2v", status="failed", message="動画 URL を入力すること"
        )

    try:
        loaded_path = _download_file_to_temp_path(
            normalized_url, prefix="grok_v2v_input_"
        )
    except requests.RequestException as error:
        logger.warning("v2v 動画 URL ロード失敗", exc_info=True)
        return None, _format_job_status(
            mode="v2v", status="failed", message=f"動画 URL の取得に失敗した: {error}"
        )

    return loaded_path, _format_job_status(
        mode="v2v", status="succeeded", message="URL 動画を v2v 入力動画へ読み込んだ"
    )


def load_v2v_source_video_from_i2v_result(i2v_video_url: str) -> tuple[str | None, str]:
    """i2v 結果 URL から動画を取得し v2v 入力動画として読み込む."""
    normalized_url = i2v_video_url.strip()
    if not normalized_url:
        return None, _format_job_status(
            mode="v2v", status="failed", message="i2v 結果 URL が存在しない"
        )

    try:
        loaded_path = _download_file_to_temp_path(
            normalized_url, prefix="grok_v2v_input_"
        )
    except requests.RequestException as error:
        logger.warning("i2v 結果 URL ロード失敗", exc_info=True)
        return None, _format_job_status(
            mode="v2v",
            status="failed",
            message=f"i2v 結果 URL の取得に失敗した: {error}",
        )

    return loaded_path, _format_job_status(
        mode="v2v",
        status="succeeded",
        message="i2v 結果動画を v2v 入力動画へ読み込んだ",
    )


def load_v2v_source_video_from_v2v_result(v2v_video_url: str) -> tuple[str | None, str]:
    """v2v 結果 URL から動画を取得し v2v 入力動画として読み込む."""
    normalized_url = v2v_video_url.strip()
    if not normalized_url:
        return None, _format_job_status(
            mode="v2v", status="failed", message="v2v 結果 URL が存在しない"
        )

    try:
        loaded_path = _download_file_to_temp_path(
            normalized_url, prefix="grok_v2v_input_"
        )
    except requests.RequestException as error:
        logger.warning("v2v 結果 URL ロード失敗", exc_info=True)
        return None, _format_job_status(
            mode="v2v",
            status="failed",
            message=f"v2v 結果 URL の取得に失敗した: {error}",
        )

    return loaded_path, _format_job_status(
        mode="v2v",
        status="succeeded",
        message="v2v 結果動画を v2v 入力動画へ読み込んだ",
    )


def download_i2i_result_file(i2i_image_url: str) -> tuple[str | None, str]:
    """i2i 結果 URL からファイルをダウンロードする."""
    normalized_url = i2i_image_url.strip()
    if not normalized_url:
        return None, _format_job_status(
            mode="i2i", status="failed", message="i2i 結果 URL が存在しない"
        )

    try:
        downloaded_path = _download_file_to_temp_path(
            normalized_url, prefix="grok_i2i_result_"
        )
    except requests.RequestException as error:
        logger.warning("i2i 結果ダウンロード失敗", exc_info=True)
        return None, _format_job_status(
            mode="i2i",
            status="failed",
            message=f"i2i 結果のダウンロードに失敗した: {error}",
        )
    return downloaded_path, _format_job_status(
        mode="i2i",
        status="succeeded",
        message="i2i 結果のダウンロードファイルを準備した",
    )


def download_i2v_result_file(i2v_video_url: str) -> tuple[str | None, str]:
    """i2v 結果 URL からファイルをダウンロードする."""
    normalized_url = i2v_video_url.strip()
    if not normalized_url:
        return None, _format_job_status(
            mode="i2v", status="failed", message="i2v 結果 URL が存在しない"
        )

    try:
        downloaded_path = _download_file_to_temp_path(
            normalized_url, prefix="grok_i2v_result_"
        )
    except requests.RequestException as error:
        logger.warning("i2v 結果ダウンロード失敗", exc_info=True)
        return None, _format_job_status(
            mode="i2v",
            status="failed",
            message=f"i2v 結果のダウンロードに失敗した: {error}",
        )
    return downloaded_path, _format_job_status(
        mode="i2v",
        status="succeeded",
        message="i2v 結果のダウンロードファイルを準備した",
    )


def download_v2v_result_file(v2v_video_url: str) -> tuple[str | None, str]:
    """v2v 結果 URL からファイルをダウンロードする."""
    normalized_url = v2v_video_url.strip()
    if not normalized_url:
        return None, _format_job_status(
            mode="v2v", status="failed", message="v2v 結果 URL が存在しない"
        )

    try:
        downloaded_path = _download_file_to_temp_path(
            normalized_url, prefix="grok_v2v_result_"
        )
    except requests.RequestException as error:
        logger.warning("v2v 結果ダウンロード失敗", exc_info=True)
        return None, _format_job_status(
            mode="v2v",
            status="failed",
            message=f"v2v 結果のダウンロードに失敗した: {error}",
        )
    return downloaded_path, _format_job_status(
        mode="v2v",
        status="succeeded",
        message="v2v 結果のダウンロードファイルを準備した",
    )


def build_i2i_download_value(downloaded_path: str | None) -> str | None:
    """準備済み i2i ダウンロードパスを DownloadButton の value として返す."""
    return downloaded_path


def build_i2v_download_value(downloaded_path: str | None) -> str | None:
    """準備済み i2v ダウンロードパスを DownloadButton の value として返す."""
    return downloaded_path


def build_v2v_download_value(downloaded_path: str | None) -> str | None:
    """準備済み v2v ダウンロードパスを DownloadButton の value として返す."""
    return downloaded_path


def prepare_i2i_download_file(
    i2i_image_url: str, current_status: str
) -> tuple[str | None, str]:
    """i2i 結果 URL から事前ダウンロードファイルを準備する."""
    tokens = _bind_ui_context(mode="i2i", ui_event="prepare_download")
    try:
        if not i2i_image_url.strip():
            logger.info("i2i ダウンロード準備をスキップした（結果 URL なし）")
            return None, current_status
        logger.info(
            "i2i ダウンロード準備を開始する", extra={"result_url": i2i_image_url}
        )
        return download_i2i_result_file(i2i_image_url)
    finally:
        _reset_ui_context(tokens)


def prepare_i2v_download_file(
    i2v_video_url: str, current_status: str
) -> tuple[str | None, str]:
    """i2v 結果 URL から事前ダウンロードファイルを準備する."""
    tokens = _bind_ui_context(mode="i2v", ui_event="prepare_download")
    try:
        if not i2v_video_url.strip():
            logger.info("i2v ダウンロード準備をスキップした（結果 URL なし）")
            return None, current_status
        logger.info(
            "i2v ダウンロード準備を開始する", extra={"result_url": i2v_video_url}
        )
        return download_i2v_result_file(i2v_video_url)
    finally:
        _reset_ui_context(tokens)


def prepare_v2v_download_file(
    v2v_video_url: str, current_status: str
) -> tuple[str | None, str]:
    """v2v 結果 URL から事前ダウンロードファイルを準備する."""
    tokens = _bind_ui_context(mode="v2v", ui_event="prepare_download")
    try:
        if not v2v_video_url.strip():
            logger.info("v2v ダウンロード準備をスキップした（結果 URL なし）")
            return None, current_status
        logger.info(
            "v2v ダウンロード準備を開始する", extra={"result_url": v2v_video_url}
        )
        return download_v2v_result_file(v2v_video_url)
    finally:
        _reset_ui_context(tokens)


def _build_gallery_update(items: list[str], *, select_latest: bool) -> gr.Gallery:
    """ギャラリー更新値を構築する."""
    selected_index = len(items) - 1 if select_latest and items else None
    return gr.Gallery(value=items, selected_index=selected_index)


def _history_dropdown_updates(
    history_store: PromptHistoryStore,
    tab: PromptHistoryTab,
    *,
    prompt_to_record: str | None = None,
) -> tuple[object, object, object]:
    """履歴 Dropdown 3 個分の更新値を返す（当該タブのみ更新、無効時・記録なしは skip）."""
    if not history_store.enabled or prompt_to_record is None:
        return gr.skip(), gr.skip(), gr.skip()
    choices = history_store.record_successful_prompt(tab, prompt_to_record)
    update = gr.update(choices=choices, value=choices[0] if choices else None)
    if tab == "i2i":
        return update, gr.skip(), gr.skip()
    if tab == "i2v":
        return gr.skip(), update, gr.skip()
    return gr.skip(), gr.skip(), update


def remove_prompt_history_entry(
    history_store: PromptHistoryStore,
    tab: PromptHistoryTab,
    selected: str | None,
) -> tuple[object, object, object]:
    """Dropdown で選択した 1 件を当該タブの履歴から削除する."""
    if not history_store.enabled:
        return gr.skip(), gr.skip(), gr.skip()
    normalized = str(selected or "").strip()
    if not normalized:
        return gr.skip(), gr.skip(), gr.skip()
    choices = history_store.remove_prompt(tab, normalized)
    update = gr.update(choices=choices, value=choices[0] if choices else None)
    if tab == "i2i":
        return update, gr.skip(), gr.skip()
    if tab == "i2v":
        return gr.skip(), update, gr.skip()
    return gr.skip(), gr.skip(), update


def apply_prompt_history_selection(selected: str | None) -> str | object:
    """履歴 Dropdown の選択をプロンプト入力へ反映する."""
    if selected is None or not str(selected).strip():
        return gr.skip()
    return str(selected).strip()


def update_v2v_extend_duration_visibility(
    v2v_operation: str | None,
) -> dict[str, object]:
    """延長モード選択時のみ延長秒数ドロップダウンを表示する."""
    op = (v2v_operation or "edit").strip().lower()
    return cast(dict[str, object], gr.update(visible=op == "extend"))


def run_i2i_generation(
    source_image_path: str | None,
    prompt: str,
    model: str,
    number_of_images: int | str,
    resolution: str,
    current_gallery_urls: list[str] | None,
    use_case: GenerateI2IUseCase,
    history_store: PromptHistoryStore,
) -> tuple[gr.Gallery | list[str], str, list[str], str, object, object, object]:
    """i2i 実行ハンドラ."""
    tokens = _bind_ui_context(mode="i2i", ui_event="run_generation")
    try:
        existing_gallery_urls = list(current_gallery_urls or [])
        logger.info(
            "i2i ハンドラを開始する",
            extra={
                "has_source_image": source_image_path is not None,
                "prompt_length": len(prompt.strip()),
                "model": model,
                "number_of_images": number_of_images,
                "resolution": resolution,
                "current_gallery_count": len(existing_gallery_urls),
            },
        )
        pre_decision: PreModerationDecision = "disabled"
        if source_image_path is None:
            _audit_i2i(
                pre_moderation_decision=pre_decision,
                api_moderation_result="not_sent",
                status="failed",
                message="入力画像未指定",
            )
            status = _format_job_status(
                mode="i2i", status="failed", message="入力画像を選択すること"
            )
            return (
                existing_gallery_urls,
                "",
                existing_gallery_urls,
                status,
                *_history_dropdown_updates(history_store, "i2i"),
            )
        try:
            resolved_number_of_images = (
                int(number_of_images)
                if isinstance(number_of_images, str)
                else number_of_images
            )
            resolved_resolution = None if resolution == "既定" else resolution
            result = use_case.run(
                source_image_path=source_image_path,
                prompt=prompt,
                model=model,
                number_of_images=resolved_number_of_images,
                resolution=resolved_resolution,
            )
            image_url = result.image_url or ""
            latest_image_urls = result.image_urls or ([image_url] if image_url else [])
            merged_gallery_urls = [*existing_gallery_urls, *latest_image_urls]
            selected_url = merged_gallery_urls[-1] if merged_gallery_urls else ""
            logger.info(
                "i2i ハンドラが結果 URL を更新した",
                extra={
                    "latest_count": len(latest_image_urls),
                    "merged_gallery_count": len(merged_gallery_urls),
                    "selected_url": selected_url,
                    "request_id": result.request_id,
                },
            )
            status = _format_job_status(
                mode="i2i",
                status="succeeded",
                message="画像生成が完了した",
                request_id=result.request_id,
            )
            _audit_i2i(
                pre_moderation_decision=pre_decision,
                api_moderation_result="succeeded",
                status="succeeded",
                request_id=result.request_id,
                message="i2i 生成成功",
            )
            return (
                _build_gallery_update(merged_gallery_urls, select_latest=True),
                selected_url,
                merged_gallery_urls,
                status,
                *_history_dropdown_updates(
                    history_store, "i2i", prompt_to_record=prompt.strip()
                ),
            )
        except ApiAuthenticationError as error:
            _audit_i2i(
                pre_moderation_decision=pre_decision,
                api_moderation_result="auth_error",
                status="failed",
                message=str(error),
            )
            logger.error("認証エラー: %s", error)
            return (
                existing_gallery_urls,
                "",
                existing_gallery_urls,
                _format_job_status(
                    mode="i2i", status="failed", message=f"認証エラー: {error}"
                ),
                *_history_dropdown_updates(history_store, "i2i"),
            )
        except ApiInputError as error:
            _audit_i2i(
                pre_moderation_decision=pre_decision,
                api_moderation_result="input_error",
                status="failed",
                message=str(error),
            )
            logger.warning("入力不備エラー: %s", error)
            return (
                existing_gallery_urls,
                "",
                existing_gallery_urls,
                _format_job_status(
                    mode="i2i", status="failed", message=f"入力不備: {error}"
                ),
                *_history_dropdown_updates(history_store, "i2i"),
            )
        except InputValidationError as error:
            _audit_i2i(
                pre_moderation_decision=pre_decision,
                api_moderation_result="failed",
                status="failed",
                message=str(error),
            )
            logger.warning("入力検証エラー: %s", error)
            return (
                existing_gallery_urls,
                "",
                existing_gallery_urls,
                _format_job_status(
                    mode="i2i", status="failed", message=f"入力不備: {error}"
                ),
                *_history_dropdown_updates(history_store, "i2i"),
            )
        except ApiTimeoutError as error:
            _audit_i2i(
                pre_moderation_decision=pre_decision,
                api_moderation_result="timeout",
                status="failed",
                message=str(error),
            )
            logger.error("タイムアウトエラー: %s", error)
            return (
                existing_gallery_urls,
                "",
                existing_gallery_urls,
                _format_job_status(
                    mode="i2i", status="failed", message=f"タイムアウト: {error}"
                ),
                *_history_dropdown_updates(history_store, "i2i"),
            )
        except ApiTemporaryError as error:
            _audit_i2i(
                pre_moderation_decision=pre_decision,
                api_moderation_result="temporary_error",
                status="failed",
                message=str(error),
            )
            logger.error("一時障害エラー: %s", error)
            return (
                existing_gallery_urls,
                "",
                existing_gallery_urls,
                _format_job_status(
                    mode="i2i", status="failed", message=f"API 一時障害: {error}"
                ),
                *_history_dropdown_updates(history_store, "i2i"),
            )
        except GrokImagesError as error:
            _audit_i2i(
                pre_moderation_decision=pre_decision,
                api_moderation_result="failed",
                status="failed",
                message=str(error),
            )
            logger.error("処理エラー: %s", error)
            return (
                existing_gallery_urls,
                "",
                existing_gallery_urls,
                _format_job_status(
                    mode="i2i", status="failed", message=f"処理エラー: {error}"
                ),
                *_history_dropdown_updates(history_store, "i2i"),
            )
    finally:
        _reset_ui_context(tokens)


def _resolve_selected_index(event_data: object) -> int | None:
    """Select イベントデータから選択インデックスを安全に取り出す."""

    def _normalize_index_value(raw_index: object) -> int | None:
        if isinstance(raw_index, int):
            return raw_index
        if isinstance(raw_index, (list, tuple)) and raw_index:
            if len(raw_index) == 1 and isinstance(raw_index[0], int):
                return raw_index[0]
            if (
                len(raw_index) == 2
                and isinstance(raw_index[0], int)
                and isinstance(raw_index[1], int)
            ):
                # Gallery は columns=2 で固定のため 2 列前提でフラット化する。
                return raw_index[0] * 2 + raw_index[1]
        return None

    if isinstance(event_data, dict):
        ed = cast(dict[str, object], event_data)
        return _normalize_index_value(ed.get("index"))
    raw_data = getattr(event_data, "_data", None)
    if isinstance(raw_data, dict):
        rd = cast(dict[str, object], raw_data)
        normalized_index = _normalize_index_value(rd.get("index"))
        if normalized_index is not None:
            return normalized_index
    return _normalize_index_value(getattr(event_data, "index", None))


def _select_result_url(
    *, mode: str, generated_urls: list[str] | None, event_data: object | None
) -> tuple[str, str]:
    if not generated_urls:
        return "", _format_job_status(
            mode=mode, status="failed", message="選択可能な生成結果が存在しない"
        )

    if event_data is None:
        selected_url = generated_urls[-1]
        logger.info(
            "%s 選択イベント情報なしのため最新 URL を維持する",
            mode,
            extra={
                "selected_url": selected_url,
                "candidate_count": len(generated_urls),
            },
        )
        return selected_url, _format_job_status(
            mode=mode,
            status="succeeded",
            message="選択イベント情報が無いため最新結果 URL を維持した",
        )

    selected_index = _resolve_selected_index(event_data)
    if selected_index is None:
        selected_value: object | None = None
        if isinstance(event_data, dict):
            ed = cast(dict[str, object], event_data)
            selected_value = ed.get("value")
        if selected_value is None:
            raw_data = getattr(event_data, "_data", None)
            if isinstance(raw_data, dict):
                rd = cast(dict[str, object], raw_data)
                selected_value = rd.get("value")
        if selected_value is None:
            selected_value = getattr(event_data, "value", None)
        if isinstance(selected_value, str) and selected_value in generated_urls:
            selected_index = generated_urls.index(selected_value)
        else:
            selected_url = generated_urls[-1]
            logger.warning(
                "%s 選択イベント解析に失敗したため最新 URL を維持する",
                mode,
                extra={
                    "selected_url": selected_url,
                    "candidate_count": len(generated_urls),
                    "event_data_type": type(event_data).__name__,
                },
            )
            return selected_url, _format_job_status(
                mode=mode,
                status="succeeded",
                message="選択イベント解析に失敗したため最新結果 URL を維持した",
            )
    if selected_index < 0 or selected_index >= len(generated_urls):
        return "", _format_job_status(
            mode=mode, status="failed", message="画像選択インデックスが範囲外である"
        )

    selected_url = generated_urls[selected_index]
    logger.info(
        "%s 選択結果 URL を更新した",
        mode,
        extra={
            "selected_index": selected_index,
            "selected_url": selected_url,
            "candidate_count": len(generated_urls),
        },
    )
    return selected_url, _format_job_status(
        mode=mode,
        status="succeeded",
        message=f"選択結果を URL へ反映した (index={selected_index})",
    )


def select_i2i_result_url(
    generated_image_urls: list[str] | None, evt: gr.SelectData
) -> tuple[str, str]:
    """選択した i2i 画像 URL を結果 URL に反映する."""
    tokens = _bind_ui_context(mode="i2i", ui_event="select_result")
    try:
        return _select_result_url(
            mode="i2i", generated_urls=generated_image_urls, event_data=evt
        )
    finally:
        _reset_ui_context(tokens)


def select_i2v_result_url(
    generated_video_urls: list[str] | None, evt: gr.SelectData
) -> tuple[str, str]:
    """選択した i2v 動画 URL を結果 URL に反映する."""
    tokens = _bind_ui_context(mode="i2v", ui_event="select_result")
    try:
        return _select_result_url(
            mode="i2v", generated_urls=generated_video_urls, event_data=evt
        )
    finally:
        _reset_ui_context(tokens)


def select_v2v_result_url(
    generated_video_urls: list[str] | None, evt: gr.SelectData
) -> tuple[str, str]:
    """選択した v2v 動画 URL を結果 URL に反映する."""
    tokens = _bind_ui_context(mode="v2v", ui_event="select_result")
    try:
        return _select_result_url(
            mode="v2v", generated_urls=generated_video_urls, event_data=evt
        )
    finally:
        _reset_ui_context(tokens)


def apply_i2i_result_to_i2v_source(i2i_image_url: str) -> tuple[str, str]:
    """i2i 結果 URL を i2v 入力へ反映する."""
    normalized_url = i2i_image_url.strip()
    if not normalized_url:
        return "", _format_job_status(
            mode="i2v", status="failed", message="i2i 結果 URL が存在しない"
        )
    return normalized_url, _format_job_status(
        mode="i2v", status="succeeded", message="i2i 結果 URL を i2v 入力へ反映した"
    )


@_with_ui_context("i2v", "run_generation")
def run_i2v_generation(
    source_image_path: str | None,
    source_image_url: str,
    prompt: str,
    model: str,
    duration_seconds: int | str,
    resolution: str,
    output_format: str,
    current_result_urls: list[str] | None,
    current_gallery_items: list[str] | None,
    use_case: GenerateI2VUseCase,
    history_store: PromptHistoryStore,
) -> tuple[
    gr.Gallery | list[str],
    str,
    list[str],
    list[str],
    str | None,
    str,
    object,
    object,
    object,
]:
    """i2v 実行ハンドラ."""
    existing_result_urls = list(current_result_urls or [])
    existing_gallery_items = list(current_gallery_items or [])
    logger.info(
        "i2v ハンドラを開始する",
        extra={
            "has_source_image_path": source_image_path is not None,
            "has_source_image_url": bool(source_image_url.strip()),
            "prompt_length": len(prompt.strip()),
            "model": model,
            "duration_seconds": duration_seconds,
            "resolution": resolution,
            "output_format": output_format,
            "current_result_count": len(existing_result_urls),
        },
    )
    pre_decision: PreModerationDecision = "disabled"
    try:
        resolved_source = source_image_url.strip()
        if source_image_path:
            resolved_source = _build_image_data_url(source_image_path)

        resolved_duration = (
            int(duration_seconds)
            if isinstance(duration_seconds, str)
            else duration_seconds
        )
        result = use_case.run(
            source_image_url=resolved_source,
            prompt=prompt,
            model=model,
            duration_seconds=resolved_duration,
            resolution=resolution,
            output_format=output_format,
        )
        status = (result.status or ("queued" if result.job_id else "succeeded")).lower()
        if result.video_url:
            _audit_i2v(
                pre_moderation_decision=pre_decision,
                api_moderation_result="succeeded",
                status="succeeded",
                request_id=result.request_id,
                job_id=result.job_id,
                message="i2v 生成成功",
            )
            merged_result_urls = [*existing_result_urls, result.video_url]
            gallery_item = _build_video_gallery_item(
                result.video_url, prefix="grok_i2v_gallery_"
            )
            merged_gallery_items = [*existing_gallery_items, gallery_item]
            selected_url = merged_result_urls[-1]
            prepared_download_path, _ = prepare_i2v_download_file(
                selected_url,
                "",
            )
            logger.info(
                "i2v ハンドラが結果 URL を更新した",
                extra={
                    "merged_result_count": len(merged_result_urls),
                    "selected_url": selected_url,
                    "request_id": result.request_id,
                    "prepared_download_path": prepared_download_path,
                },
            )
            return (
                _build_gallery_update(merged_gallery_items, select_latest=True),
                selected_url,
                merged_result_urls,
                merged_gallery_items,
                prepared_download_path,
                _format_job_status(
                    mode="i2v",
                    status="succeeded",
                    message="動画生成が完了した",
                    request_id=result.request_id,
                ),
                *_history_dropdown_updates(
                    history_store, "i2v", prompt_to_record=prompt.strip()
                ),
            )

        if status in {"queued", "running", "processing"}:
            message = "動画生成ジョブを受け付けた"
            if result.job_id:
                message = f"{message} (job_id={result.job_id})"
            _audit_i2v(
                pre_moderation_decision=pre_decision,
                api_moderation_result="accepted",
                status=status,
                request_id=result.request_id,
                job_id=result.job_id,
                message=message,
            )
            return (
                existing_gallery_items,
                "",
                existing_result_urls,
                existing_gallery_items,
                None,
                _format_job_status(
                    mode="i2v",
                    status=status,
                    message=message,
                    request_id=result.request_id,
                ),
                *_history_dropdown_updates(history_store, "i2v"),
            )

        if status == "timed_out":
            _audit_i2v(
                pre_moderation_decision=pre_decision,
                api_moderation_result="timed_out",
                status="failed",
                request_id=result.request_id,
                job_id=result.job_id,
                message="ポーリングタイムアウト",
            )
            return (
                existing_gallery_items,
                "",
                existing_result_urls,
                existing_gallery_items,
                None,
                _format_job_status(
                    mode="i2v",
                    status="failed",
                    message="動画生成の待機がタイムアウトした。時間を置いて再試行すること",
                    request_id=result.request_id,
                ),
                *_history_dropdown_updates(history_store, "i2v"),
            )

        if status == "polling_failed":
            _audit_i2v(
                pre_moderation_decision=pre_decision,
                api_moderation_result="polling_failed",
                status="failed",
                request_id=result.request_id,
                job_id=result.job_id,
                message="ポーリング失敗上限到達",
            )
            return (
                existing_gallery_items,
                "",
                existing_result_urls,
                existing_gallery_items,
                None,
                _format_job_status(
                    mode="i2v",
                    status="failed",
                    message="動画状態の取得失敗が継続したため中断した。時間を置いて再試行すること",
                    request_id=result.request_id,
                ),
                *_history_dropdown_updates(history_store, "i2v"),
            )

        if status in {"blocked", "rejected", "moderated"}:
            _audit_i2v(
                pre_moderation_decision=pre_decision,
                api_moderation_result="input_error",
                status="failed",
                request_id=result.request_id,
                job_id=result.job_id,
                message="モデレーションにより動画生成が拒否された",
            )
            return (
                existing_gallery_items,
                "",
                existing_result_urls,
                existing_gallery_items,
                None,
                _format_job_status(
                    mode="i2v",
                    status="failed",
                    message="モデレーションにより動画生成が拒否された。内容を調整して再試行すること",
                    request_id=result.request_id,
                ),
                *_history_dropdown_updates(history_store, "i2v"),
            )

        _audit_i2v(
            pre_moderation_decision=pre_decision,
            api_moderation_result="unknown",
            status="failed",
            request_id=result.request_id,
            job_id=result.job_id,
            message="動画 URL 未返却",
        )
        return (
            existing_gallery_items,
            "",
            existing_result_urls,
            existing_gallery_items,
            None,
            _format_job_status(
                mode="i2v",
                status="failed",
                message="動画 URL が未返却である",
                request_id=result.request_id,
            ),
            *_history_dropdown_updates(history_store, "i2v"),
        )
    except ApiAuthenticationError as error:
        _audit_i2v(
            pre_moderation_decision=pre_decision,
            api_moderation_result="auth_error",
            status="failed",
            message=str(error),
        )
        logger.error("認証エラー: %s", error)
        return (
            existing_gallery_items,
            "",
            existing_result_urls,
            existing_gallery_items,
            None,
            _format_job_status(
                mode="i2v", status="failed", message=f"認証エラー: {error}"
            ),
            *_history_dropdown_updates(history_store, "i2v"),
        )
    except ApiInputError as error:
        _audit_i2v(
            pre_moderation_decision=pre_decision,
            api_moderation_result="input_error",
            status="failed",
            message=str(error),
        )
        logger.warning("入力不備エラー: %s", error)
        return (
            existing_gallery_items,
            "",
            existing_result_urls,
            existing_gallery_items,
            None,
            _format_job_status(
                mode="i2v", status="failed", message=f"入力不備: {error}"
            ),
            *_history_dropdown_updates(history_store, "i2v"),
        )
    except InputValidationError as error:
        _audit_i2v(
            pre_moderation_decision=pre_decision,
            api_moderation_result="failed",
            status="failed",
            message=str(error),
        )
        logger.warning("入力検証エラー: %s", error)
        return (
            existing_gallery_items,
            "",
            existing_result_urls,
            existing_gallery_items,
            None,
            _format_job_status(
                mode="i2v", status="failed", message=f"入力不備: {error}"
            ),
            *_history_dropdown_updates(history_store, "i2v"),
        )
    except ApiTimeoutError as error:
        _audit_i2v(
            pre_moderation_decision=pre_decision,
            api_moderation_result="timeout",
            status="failed",
            message=str(error),
        )
        logger.error("タイムアウトエラー: %s", error)
        return (
            existing_gallery_items,
            "",
            existing_result_urls,
            existing_gallery_items,
            None,
            _format_job_status(
                mode="i2v", status="failed", message=f"タイムアウト: {error}"
            ),
            *_history_dropdown_updates(history_store, "i2v"),
        )
    except ApiTemporaryError as error:
        _audit_i2v(
            pre_moderation_decision=pre_decision,
            api_moderation_result="temporary_error",
            status="failed",
            message=str(error),
        )
        logger.error("一時障害エラー: %s", error)
        return (
            existing_gallery_items,
            "",
            existing_result_urls,
            existing_gallery_items,
            None,
            _format_job_status(
                mode="i2v", status="failed", message=f"API 一時障害: {error}"
            ),
            *_history_dropdown_updates(history_store, "i2v"),
        )
    except GrokImagesError as error:
        _audit_i2v(
            pre_moderation_decision=pre_decision,
            api_moderation_result="failed",
            status="failed",
            message=str(error),
        )
        logger.error("処理エラー: %s", error)
        return (
            existing_gallery_items,
            "",
            existing_result_urls,
            existing_gallery_items,
            None,
            _format_job_status(
                mode="i2v", status="failed", message=f"処理エラー: {error}"
            ),
            *_history_dropdown_updates(history_store, "i2v"),
        )


@_with_ui_context("v2v", "run_generation")
def _coerce_v2v_extension_duration_seconds(raw: object) -> int:
    """Gradio からの延長秒数を整数化する（非表示時は None になり得る）."""
    if raw is None:
        return 5
    try:
        return int(cast(int | float | str, raw))
    except TypeError, ValueError:
        return 5


def run_v2v_generation(
    source_video_path: str | None,
    source_video_url: str,
    v2v_operation: str,
    extension_duration_seconds: int | float | None,
    prompt: str,
    model: str,
    current_result_urls: list[str] | None,
    current_gallery_items: list[str] | None,
    use_case: GenerateV2VUseCase,
    history_store: PromptHistoryStore,
) -> tuple[
    gr.Gallery | list[str], str, list[str], list[str], str, object, object, object
]:
    """v2v 実行ハンドラ."""
    existing_result_urls = list(current_result_urls or [])
    existing_gallery_items = list(current_gallery_items or [])
    op_key = (v2v_operation or "edit").strip().lower()
    logger.info(
        "v2v ハンドラを開始する",
        extra={
            "has_source_video_path": source_video_path is not None,
            "has_source_video_url": bool(source_video_url.strip()),
            "prompt_length": len(prompt.strip()),
            "model": model,
            "v2v_operation": op_key,
            "current_result_count": len(existing_result_urls),
        },
    )
    pre_decision: PreModerationDecision = "disabled"
    try:
        resolved_source = source_video_url.strip()
        if source_video_path:
            converted_video_path = _convert_video_to_mp4_if_needed(source_video_path)
            resolved_source = _build_video_data_url(converted_video_path)
        result = use_case.run(
            source_video_url=resolved_source,
            prompt=prompt,
            model=model,
            operation=op_key,
            extension_duration_seconds=_coerce_v2v_extension_duration_seconds(
                extension_duration_seconds
            ),
        )
        status = (result.status or ("queued" if result.job_id else "succeeded")).lower()
        is_extend = op_key == "extend"
        success_audit_message = "v2v 延長成功" if is_extend else "v2v 編集成功"
        complete_status_message = (
            "動画延長が完了した" if is_extend else "動画編集が完了した"
        )
        queued_status_message = (
            "動画延長ジョブを受け付けた" if is_extend else "動画編集ジョブを受け付けた"
        )
        timeout_wait_message = (
            "動画延長の待機がタイムアウトした。時間を置いて再試行すること"
            if is_extend
            else "動画編集の待機がタイムアウトした。時間を置いて再試行すること"
        )
        if result.video_url:
            _audit_v2v(
                pre_moderation_decision=pre_decision,
                api_moderation_result="succeeded",
                status="succeeded",
                request_id=result.request_id,
                job_id=result.job_id,
                message=success_audit_message,
            )
            merged_result_urls = [*existing_result_urls, result.video_url]
            gallery_item = _build_video_gallery_item(
                result.video_url, prefix="grok_v2v_gallery_"
            )
            merged_gallery_items = [*existing_gallery_items, gallery_item]
            selected_url = merged_result_urls[-1]
            logger.info(
                "v2v ハンドラが結果 URL を更新した",
                extra={
                    "merged_result_count": len(merged_result_urls),
                    "selected_url": selected_url,
                    "request_id": result.request_id,
                },
            )
            return (
                _build_gallery_update(merged_gallery_items, select_latest=True),
                selected_url,
                merged_result_urls,
                merged_gallery_items,
                _format_job_status(
                    mode="v2v",
                    status="succeeded",
                    message=complete_status_message,
                    request_id=result.request_id,
                ),
                *_history_dropdown_updates(
                    history_store, "v2v", prompt_to_record=prompt.strip()
                ),
            )

        if status in {"queued", "running", "processing"}:
            message = queued_status_message
            if result.job_id:
                message = f"{message} (job_id={result.job_id})"
            _audit_v2v(
                pre_moderation_decision=pre_decision,
                api_moderation_result="accepted",
                status=status,
                request_id=result.request_id,
                job_id=result.job_id,
                message=message,
            )
            return (
                existing_gallery_items,
                "",
                existing_result_urls,
                existing_gallery_items,
                _format_job_status(
                    mode="v2v",
                    status=status,
                    message=message,
                    request_id=result.request_id,
                ),
                *_history_dropdown_updates(history_store, "v2v"),
            )

        if status == "timed_out":
            _audit_v2v(
                pre_moderation_decision=pre_decision,
                api_moderation_result="timed_out",
                status="failed",
                request_id=result.request_id,
                job_id=result.job_id,
                message="ポーリングタイムアウト",
            )
            return (
                existing_gallery_items,
                "",
                existing_result_urls,
                existing_gallery_items,
                _format_job_status(
                    mode="v2v",
                    status="failed",
                    message=timeout_wait_message,
                    request_id=result.request_id,
                ),
                *_history_dropdown_updates(history_store, "v2v"),
            )

        if status == "polling_failed":
            error_detail = ""
            raw_error = result.raw_response.get("error")
            if isinstance(raw_error, str) and raw_error.strip():
                error_detail = raw_error.strip()
            detail_suffix = f" (detail={error_detail})" if error_detail else ""
            logger.warning(
                "v2v ポーリング失敗詳細",
                extra={
                    "request_id": result.request_id,
                    "job_id": result.job_id,
                    "error": error_detail or None,
                    "raw_response": result.raw_response,
                },
            )
            _audit_v2v(
                pre_moderation_decision=pre_decision,
                api_moderation_result="polling_failed",
                status="failed",
                request_id=result.request_id,
                job_id=result.job_id,
                message=f"ポーリング失敗上限到達{detail_suffix}",
            )
            return (
                existing_gallery_items,
                "",
                existing_result_urls,
                existing_gallery_items,
                _format_job_status(
                    mode="v2v",
                    status="failed",
                    message=(
                        "動画状態の取得失敗が継続したため中断した。"
                        f"時間を置いて再試行すること{detail_suffix}"
                    ),
                    request_id=result.request_id,
                ),
                *_history_dropdown_updates(history_store, "v2v"),
            )

        _audit_v2v(
            pre_moderation_decision=pre_decision,
            api_moderation_result="unknown",
            status="failed",
            request_id=result.request_id,
            job_id=result.job_id,
            message="動画 URL 未返却",
        )
        return (
            existing_gallery_items,
            "",
            existing_result_urls,
            existing_gallery_items,
            _format_job_status(
                mode="v2v",
                status="failed",
                message="動画 URL が未返却である",
                request_id=result.request_id,
            ),
            *_history_dropdown_updates(history_store, "v2v"),
        )
    except ApiAuthenticationError as error:
        _audit_v2v(
            pre_moderation_decision=pre_decision,
            api_moderation_result="auth_error",
            status="failed",
            message=str(error),
        )
        logger.error("認証エラー: %s", error)
        return (
            existing_gallery_items,
            "",
            existing_result_urls,
            existing_gallery_items,
            _format_job_status(
                mode="v2v", status="failed", message=f"認証エラー: {error}"
            ),
            *_history_dropdown_updates(history_store, "v2v"),
        )
    except ApiInputError as error:
        _audit_v2v(
            pre_moderation_decision=pre_decision,
            api_moderation_result="input_error",
            status="failed",
            message=str(error),
        )
        logger.warning("入力不備エラー: %s", error)
        return (
            existing_gallery_items,
            "",
            existing_result_urls,
            existing_gallery_items,
            _format_job_status(
                mode="v2v", status="failed", message=f"入力不備: {error}"
            ),
            *_history_dropdown_updates(history_store, "v2v"),
        )
    except InputValidationError as error:
        _audit_v2v(
            pre_moderation_decision=pre_decision,
            api_moderation_result="failed",
            status="failed",
            message=str(error),
        )
        logger.warning("入力検証エラー: %s", error)
        return (
            existing_gallery_items,
            "",
            existing_result_urls,
            existing_gallery_items,
            _format_job_status(
                mode="v2v", status="failed", message=f"入力不備: {error}"
            ),
            *_history_dropdown_updates(history_store, "v2v"),
        )
    except ApiTimeoutError as error:
        _audit_v2v(
            pre_moderation_decision=pre_decision,
            api_moderation_result="timeout",
            status="failed",
            message=str(error),
        )
        logger.error("タイムアウトエラー: %s", error)
        return (
            existing_gallery_items,
            "",
            existing_result_urls,
            existing_gallery_items,
            _format_job_status(
                mode="v2v", status="failed", message=f"タイムアウト: {error}"
            ),
            *_history_dropdown_updates(history_store, "v2v"),
        )
    except ApiTemporaryError as error:
        _audit_v2v(
            pre_moderation_decision=pre_decision,
            api_moderation_result="temporary_error",
            status="failed",
            message=str(error),
        )
        logger.error("一時障害エラー: %s", error)
        return (
            existing_gallery_items,
            "",
            existing_result_urls,
            existing_gallery_items,
            _format_job_status(
                mode="v2v", status="failed", message=f"API 一時障害: {error}"
            ),
            *_history_dropdown_updates(history_store, "v2v"),
        )
    except GrokImagesError as error:
        _audit_v2v(
            pre_moderation_decision=pre_decision,
            api_moderation_result="failed",
            status="failed",
            message=str(error),
        )
        logger.error("処理エラー: %s", error)
        return (
            existing_gallery_items,
            "",
            existing_result_urls,
            existing_gallery_items,
            _format_job_status(
                mode="v2v", status="failed", message=f"処理エラー: {error}"
            ),
            *_history_dropdown_updates(history_store, "v2v"),
        )
