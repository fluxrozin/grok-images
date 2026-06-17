"""structlog.contextvars の束縛・解除で共有する型."""

from __future__ import annotations

from collections.abc import Mapping
from contextvars import Token
from typing import Any

# bind_contextvars の戻り値および reset_contextvars に展開するマッピング
StructlogContextTokens = Mapping[str, Token[Any]]
