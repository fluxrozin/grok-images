"""プロンプト履歴のファイル永続化."""

from __future__ import annotations

import json
import logging
import tempfile
from pathlib import Path
from typing import Literal, Protocol

logger = logging.getLogger(__name__)

PromptHistoryTab = Literal["i2i", "i2v", "v2v"]

PROMPT_HISTORY_TAB_KEYS: tuple[PromptHistoryTab, ...] = ("i2i", "i2v", "v2v")


class PromptHistoryStore(Protocol):
    """プロンプト履歴の読み書きインターフェース."""

    @property
    def enabled(self) -> bool:
        """履歴機能が有効であるか."""
        ...

    def list_prompts(self, tab: PromptHistoryTab) -> list[str]:
        """新しい順のプロンプト一覧を返す."""
        ...

    def record_successful_prompt(self, tab: PromptHistoryTab, prompt: str) -> list[str]:
        """成功した生成のプロンプトを記録し、更新後の当該タブの一覧を返す."""
        ...

    def remove_prompt(self, tab: PromptHistoryTab, prompt: str) -> list[str]:
        """指定プロンプトを当該タブの履歴から除き、更新後の一覧を返す."""
        ...


def _normalize_string_list(raw: object) -> list[str]:
    """JSON 配列を正規化する."""
    if not isinstance(raw, list):
        return []
    result: list[str] = []
    for item in raw:
        if isinstance(item, str) and item.strip():
            result.append(item.strip())
    return result


class FilePromptHistoryStore:
    """JSON ファイルにプロンプト履歴を保存する（タブ別）."""

    def __init__(
        self,
        *,
        path: Path,
        max_entries: int,
        enabled: bool,
    ) -> None:
        self._path = path
        self._max_entries = max_entries
        self._enabled = enabled

    @property
    def enabled(self) -> bool:
        return self._enabled

    def list_prompts(self, tab: PromptHistoryTab) -> list[str]:
        if not self._enabled:
            return []
        return list(self._read_full_state().get(tab, []))

    def record_successful_prompt(self, tab: PromptHistoryTab, prompt: str) -> list[str]:
        if not self._enabled:
            return []
        normalized = prompt.strip()
        if not normalized:
            return self.list_prompts(tab)
        state = self._read_full_state()
        prompts = list(state[tab])
        if prompts and prompts[0] == normalized:
            return prompts
        merged = [normalized, *[p for p in prompts if p != normalized]]
        trimmed = merged[: self._max_entries]
        state[tab] = trimmed
        self._write_full_state(state)
        return trimmed

    def remove_prompt(self, tab: PromptHistoryTab, prompt: str) -> list[str]:
        if not self._enabled:
            return []
        normalized = prompt.strip()
        if not normalized:
            return self.list_prompts(tab)
        state = self._read_full_state()
        current = list(state[tab])
        new_list = [p for p in current if p != normalized]
        if new_list == current:
            return current
        state[tab] = new_list
        self._write_full_state(state)
        return new_list

    def _read_full_state(self) -> dict[PromptHistoryTab, list[str]]:
        if not self._path.is_file():
            return {t: [] for t in PROMPT_HISTORY_TAB_KEYS}
        try:
            raw = self._path.read_text(encoding="utf-8")
            data = json.loads(raw)
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            logger.warning(
                "プロンプト履歴ファイルの読み込みに失敗したため空として扱う",
                extra={"path": str(self._path), "error": str(exc)},
            )
            return {t: [] for t in PROMPT_HISTORY_TAB_KEYS}
        if not isinstance(data, dict):
            return {t: [] for t in PROMPT_HISTORY_TAB_KEYS}

        legacy = _normalize_string_list(data.get("prompts"))
        result: dict[PromptHistoryTab, list[str]] = {}
        for tab in PROMPT_HISTORY_TAB_KEYS:
            if tab in data:
                tab_raw = data[tab]
                if isinstance(tab_raw, list):
                    result[tab] = _normalize_string_list(tab_raw)
                else:
                    result[tab] = list(legacy) if legacy else []
            elif legacy:
                result[tab] = list(legacy)
            else:
                result[tab] = []
        return result

    def _write_full_state(self, state: dict[PromptHistoryTab, list[str]]) -> None:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        payload_obj: dict[str, list[str]] = {
            tab: list(state.get(tab, [])) for tab in PROMPT_HISTORY_TAB_KEYS
        }
        payload = json.dumps(
            payload_obj,
            ensure_ascii=False,
            indent=2,
        )
        try:
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                delete=False,
                dir=self._path.parent,
                prefix=".prompt_history_",
                suffix=".tmp",
            ) as tmp:
                tmp.write(payload)
                tmp_path = Path(tmp.name)
            tmp_path.replace(self._path)
        except OSError as exc:
            logger.error(
                "プロンプト履歴ファイルの書き込みに失敗した",
                extra={"path": str(self._path), "error": str(exc)},
                exc_info=True,
            )
