from __future__ import annotations

import json
import logging

import structlog
from pytest import LogCaptureFixture

from grok_images.application.services.audit import emit_audit_log


def test_emit_audit_log_outputs_standardized_json(caplog: LogCaptureFixture) -> None:
    """監査ログが標準項目を含む JSON 形式で出力されること."""
    logger = logging.getLogger("tests.audit")
    with caplog.at_level(logging.INFO, logger="tests.audit"):
        emit_audit_log(
            logger=logger,
            event="generation_completed",
            phase="post_process",
            mode="i2i",
            pre_moderation_decision="safe",
            api_moderation_result="succeeded",
            status="succeeded",
            request_id="req-123",
            job_id=None,
            billing_item="image_generation_request",
            estimated_cost=None,
            message="ok",
        )

    message_text = caplog.records[-1].getMessage()
    assert message_text.startswith("audit_log ")
    payload = json.loads(message_text.removeprefix("audit_log "))
    assert payload["mode"] == "i2i"
    assert payload["phase"] == "post_process"
    assert payload["event_version"] == 1
    assert payload["request_id"] == "req-123"
    assert payload["pre_moderation_decision"] == "safe"
    assert payload["api_moderation_result"] == "succeeded"
    assert payload["billing_item"] == "image_generation_request"
    assert payload["estimated_cost"] is None
    assert payload["trace_id"] is None
    assert "timestamp" in payload


def test_emit_audit_log_includes_trace_id_from_contextvars(
    caplog: LogCaptureFixture,
) -> None:
    """監査ログが contextvars の trace_id を含むこと."""
    logger = logging.getLogger("tests.audit")
    tokens = structlog.contextvars.bind_contextvars(trace_id="trace-001")
    try:
        with caplog.at_level(logging.INFO, logger="tests.audit"):
            emit_audit_log(
                logger=logger,
                event="generation_completed",
                phase="post_process",
                mode="i2v",
                pre_moderation_decision="safe",
                api_moderation_result="succeeded",
                status="succeeded",
                request_id="req-456",
                message="ok",
            )
    finally:
        structlog.contextvars.reset_contextvars(**tokens)

    message_text = caplog.records[-1].getMessage()
    payload = json.loads(message_text.removeprefix("audit_log "))
    assert payload["trace_id"] == "trace-001"
