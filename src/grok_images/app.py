from __future__ import annotations

import logging

import gradio as gr
import structlog

from grok_images.application.usecases.generate_i2i import GenerateI2IUseCase
from grok_images.application.usecases.generate_i2v import GenerateI2VUseCase
from grok_images.application.usecases.generate_v2v import GenerateV2VUseCase
from grok_images.config import settings
from grok_images.infrastructure.clients.grok_client import GrokApiClient
from grok_images.infrastructure.prompt_history import FilePromptHistoryStore
from grok_images.ui.pages import SQUARE_IMAGE_CSS, build_main_page


def _configure_structured_logging() -> None:
    log_level = getattr(logging, settings.log_level.upper(), logging.INFO)
    shared_processors: list[structlog.typing.Processor] = [
        structlog.contextvars.merge_contextvars,
        structlog.stdlib.add_logger_name,
        structlog.stdlib.add_log_level,
        structlog.processors.TimeStamper(fmt="iso"),
        structlog.processors.StackInfoRenderer(),
        structlog.processors.format_exc_info,
    ]
    structlog.configure(
        processors=[
            *shared_processors,
            structlog.stdlib.ProcessorFormatter.wrap_for_formatter,
        ],
        logger_factory=structlog.stdlib.LoggerFactory(),
        cache_logger_on_first_use=True,
    )
    formatter = structlog.stdlib.ProcessorFormatter(
        processor=structlog.processors.JSONRenderer(ensure_ascii=False),
        foreign_pre_chain=shared_processors,
    )
    handler = logging.StreamHandler()
    handler.setFormatter(formatter)
    root_logger = logging.getLogger()
    root_logger.handlers.clear()
    root_logger.setLevel(log_level)
    root_logger.addHandler(handler)
    # Gradio / httpx が起動時に出す HTTP 詳細ログを INFO では抑える（DEBUG 時はそのまま）
    if settings.log_level.upper() != "DEBUG":
        logging.getLogger("httpx").setLevel(logging.WARNING)
        logging.getLogger("httpcore").setLevel(logging.WARNING)


_configure_structured_logging()


def create_app() -> gr.Blocks:
    """アプリケーションを構築する."""
    client = GrokApiClient(settings=settings)
    i2i_use_case = GenerateI2IUseCase(client=client)
    i2v_use_case = GenerateI2VUseCase(
        client=client,
        poll_interval_seconds=settings.xai_i2v_poll_interval_seconds,
        poll_max_attempts=settings.xai_i2v_poll_max_attempts,
        poll_error_retry_limit=settings.xai_i2v_poll_error_retry_limit,
    )
    v2v_use_case = GenerateV2VUseCase(
        client=client,
        poll_interval_seconds=settings.xai_i2v_poll_interval_seconds,
        poll_max_attempts=settings.xai_i2v_poll_max_attempts,
        poll_error_retry_limit=settings.xai_i2v_poll_error_retry_limit,
    )
    history_store = FilePromptHistoryStore(
        path=settings.prompt_history_path,
        max_entries=settings.prompt_history_max_entries,
        enabled=settings.prompt_history_enabled,
    )
    return build_main_page(
        i2i_use_case=i2i_use_case,
        i2v_use_case=i2v_use_case,
        v2v_use_case=v2v_use_case,
        history_store=history_store,
    )


def main() -> None:
    """ローカルサーバーを起動する."""
    app = create_app()
    app.launch(
        server_name=settings.gradio_server_name,
        server_port=settings.gradio_server_port,
        share=settings.gradio_share,
        css=SQUARE_IMAGE_CSS,
    )


if __name__ == "__main__":
    main()
