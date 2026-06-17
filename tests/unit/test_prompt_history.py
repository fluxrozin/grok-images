"""FilePromptHistoryStore のユニットテスト."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from grok_images.infrastructure.prompt_history import FilePromptHistoryStore


def test_list_prompts_returns_empty_when_file_missing(tmp_path: Path) -> None:
    """ファイルが無いとき空リストを返すこと."""
    path = tmp_path / "h.json"
    store = FilePromptHistoryStore(path=path, max_entries=10, enabled=True)
    assert store.list_prompts("i2i") == []


def test_record_moves_new_prompt_to_front_and_trims(tmp_path: Path) -> None:
    """新規プロンプトが先頭に入り件数上限で切り詰められること."""
    path = tmp_path / "h.json"
    store = FilePromptHistoryStore(path=path, max_entries=2, enabled=True)
    assert store.record_successful_prompt("i2i", "a") == ["a"]
    assert store.record_successful_prompt("i2i", "b") == ["b", "a"]
    assert store.record_successful_prompt("i2i", "c") == ["c", "b"]
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["i2i"] == ["c", "b"]
    assert data["i2v"] == []
    assert data["v2v"] == []


def test_tabs_are_independent(tmp_path: Path) -> None:
    """タブごとの履歴が独立していること."""
    path = tmp_path / "h.json"
    store = FilePromptHistoryStore(path=path, max_entries=10, enabled=True)
    assert store.record_successful_prompt("i2i", "img") == ["img"]
    assert store.record_successful_prompt("i2v", "vid") == ["vid"]
    assert store.list_prompts("i2i") == ["img"]
    assert store.list_prompts("i2v") == ["vid"]
    assert store.list_prompts("v2v") == []


def test_remove_prompt_removes_matching_entry(tmp_path: Path) -> None:
    """remove_prompt が該当文面のみ除去すること."""
    path = tmp_path / "h.json"
    store = FilePromptHistoryStore(path=path, max_entries=10, enabled=True)
    store.record_successful_prompt("i2i", "a")
    store.record_successful_prompt("i2i", "b")
    assert store.remove_prompt("i2i", "a") == ["b"]
    assert store.list_prompts("i2i") == ["b"]


def test_remove_prompt_no_op_when_not_found(tmp_path: Path) -> None:
    """存在しない文面を削除しても一覧が変わらないこと."""
    path = tmp_path / "h.json"
    store = FilePromptHistoryStore(path=path, max_entries=10, enabled=True)
    store.record_successful_prompt("i2i", "only")
    assert store.remove_prompt("i2i", "missing") == ["only"]


def test_legacy_prompts_key_copied_to_each_tab(tmp_path: Path) -> None:
    """旧形式 prompts のみのファイルは各タブの初期表示に複製されること."""
    path = tmp_path / "h.json"
    path.write_text(
        '{"prompts": ["legacy1", "legacy2"]}',
        encoding="utf-8",
    )
    store = FilePromptHistoryStore(path=path, max_entries=10, enabled=True)
    assert store.list_prompts("i2i") == ["legacy1", "legacy2"]
    assert store.list_prompts("i2v") == ["legacy1", "legacy2"]
    store.record_successful_prompt("i2i", "new")
    data = json.loads(path.read_text(encoding="utf-8"))
    assert "prompts" not in data
    assert data["i2i"] == ["new", "legacy1", "legacy2"]
    assert data["i2v"] == ["legacy1", "legacy2"]


def test_record_skips_when_same_as_latest(tmp_path: Path) -> None:
    """直前と同一文面ならファイルを書き換えないこと."""
    path = tmp_path / "h.json"
    store = FilePromptHistoryStore(path=path, max_entries=10, enabled=True)
    store.record_successful_prompt("i2i", "x")
    content_after_first = path.read_text(encoding="utf-8")
    again = store.record_successful_prompt("i2i", "x")
    assert again == ["x"]
    assert path.read_text(encoding="utf-8") == content_after_first


def test_record_deduplicates_when_reappearing_later(tmp_path: Path) -> None:
    """過去にあった同一文面を再投入すると先頭へ移動し重複が除かれること."""
    path = tmp_path / "h.json"
    store = FilePromptHistoryStore(path=path, max_entries=10, enabled=True)
    store.record_successful_prompt("i2i", "a")
    store.record_successful_prompt("i2i", "b")
    assert store.record_successful_prompt("i2i", "a") == ["a", "b"]


def test_disabled_store_does_not_read_or_write(tmp_path: Path) -> None:
    """無効時は読み書きしないこと."""
    path = tmp_path / "h.json"
    path.write_text('{"prompts":["should_not_read"]}', encoding="utf-8")
    store = FilePromptHistoryStore(path=path, max_entries=10, enabled=False)
    assert store.enabled is False
    assert store.list_prompts("i2i") == []
    assert store.record_successful_prompt("i2i", "nope") == []
    assert json.loads(path.read_text(encoding="utf-8")) == {
        "prompts": ["should_not_read"]
    }


def test_list_prompts_recovers_from_corrupt_json(tmp_path: Path) -> None:
    """壊れた JSON は空として扱うこと."""
    path = tmp_path / "h.json"
    path.write_text("not json", encoding="utf-8")
    store = FilePromptHistoryStore(path=path, max_entries=10, enabled=True)
    assert store.list_prompts("i2i") == []


@pytest.mark.parametrize("payload", ["[]", '{"prompts": "bad"}', "{}"])
def test_list_prompts_recovers_from_invalid_shape(tmp_path: Path, payload: str) -> None:
    """スキーマ不正の JSON は空として扱うこと."""
    path = tmp_path / "h.json"
    path.write_text(payload, encoding="utf-8")
    store = FilePromptHistoryStore(path=path, max_entries=10, enabled=True)
    assert store.list_prompts("i2i") == []
