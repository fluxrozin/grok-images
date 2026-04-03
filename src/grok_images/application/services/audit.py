from __future__ import annotations

import json
import logging
from datetime import UTC, datetime
from typing import Literal, TypedDict

import structlog

AuditMode = Literal["i2i", "i2v", "v2v"]
AuditEvent = Literal[
    "pre_moderation_decided",
    "api_request_completed",
    "api_request_failed",
    "generation_completed",
]
AuditPhase = Literal["pre_moderation", "api", "post_process"]
PreModerationDecision = Literal["safe", "review", "block", "disabled", "unknown"]
ApiModerationResult = Literal[
    "succeeded",
    "accepted",
    "not_sent",
    "auth_error",
    "input_error",
    "timeout",
    "temporary_error",
    "failed",
    "timed_out",
    "polling_failed",
    "unknown",
]


class AuditRecord(TypedDict, total=False):
    """監査ログ標準レコード."""

    timestamp: str
    event: AuditEvent
    event_version: int
    phase: AuditPhase
    mode: AuditMode
    job_id: str | None
    pre_moderation_decision: PreModerationDecision
    api_moderation_result: ApiModerationResult
    request_id: str | None
    billing_item: str | None
    estimated_cost: float | None
    status: str
    message: str | None
    trace_id: str | None


def emit_audit_log(
    *,
    logger: logging.Logger,
    event: AuditEvent,
    phase: AuditPhase,
    mode: AuditMode,
    pre_moderation_decision: PreModerationDecision,
    api_moderation_result: ApiModerationResult,
    status: str,
    request_id: str | None = None,
    job_id: str | None = None,
    billing_item: str | None = None,
    estimated_cost: float | None = None,
    message: str | None = None,
) -> None:
    """標準化した監査ログを 1 行 JSON で出力する."""
    context = structlog.contextvars.get_contextvars()
    trace_id = context.get("trace_id")
    resolved_trace_id = trace_id if isinstance(trace_id, str) else None
    record: AuditRecord = {
        "timestamp": datetime.now(tz=UTC).isoformat(),
        "event": event,
        "event_version": 1,
        "phase": phase,
        "mode": mode,
        "job_id": job_id,
        "pre_moderation_decision": pre_moderation_decision,
        "api_moderation_result": api_moderation_result,
        "request_id": request_id,
        "billing_item": billing_item,
        "estimated_cost": estimated_cost,
        "status": status,
        "message": message,
        "trace_id": resolved_trace_id,
    }
    logger.info("audit_log %s", json.dumps(record, ensure_ascii=False, sort_keys=True))
