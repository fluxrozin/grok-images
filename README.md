# grok-images

Grok API を利用した `i2i`（image-to-image）/ `i2v`（image-to-video）/ `v2v`（video-to-video）WebUI アプリである。  
Gradio UI・ユースケース・API クライアントを分離し、運用性と拡張性を両立する構成である。

## 主な機能（2026-03 時点）

- i2i 生成（画像アップロード、URL ロード、i2i 結果再ロード）
- i2v 生成（画像アップロード、URL ロード、i2i 結果ロード）
- v2v 編集（動画アップロード、URL ロード、i2v/v2v 結果ロード）
- i2v / v2v 非同期ポーリング（`request_id` ベースで完了まで追跡）
- i2i / i2v / v2v の結果 URL 表示とダウンロード
- i2v 設定（秒数 1-15、解像度、出力形式）
- 実行単位の監査ログ出力（JSON 1 行ログ）
- 認証/入力不備/一時障害/タイムアウトの分類表示

## 技術スタック

- Python 3.14+
- Gradio
- requests
- pydantic-settings
- uv（依存管理・実行）
- ruff / ty / pytest / taskipy（品質管理）
- Docker Compose

## ディレクトリ構成

```text
src/grok_images/
  app.py                              # アプリ起動エントリーポイント
  config.py                           # 環境変数設定（BaseSettings）
  application/usecases/               # i2i / i2v / v2v ユースケース
  application/services/               # 監査ログ
  domain/                             # ドメインモデル
  infrastructure/clients/             # Grok API クライアント
  ui/                                 # Gradio UI
tests/
  unit/                               # ユニットテスト
  integration/                        # 結合テスト
docs/                                 # 設計書
```

## クイックスタート（Docker Compose）

本リポジトリの正式な実行形態は Docker Compose である。

1. 依存関係を同期する（品質チェック用途）。

```bash
uv sync --dev
```

1. `.env.sample` をコピーして `.env` を作成する。

```bash
cp .env.sample .env
```

1. `.env` を編集し、最低限 `XAI_API_KEY` を設定する。

```bash
XAI_API_KEY=YOUR_API_KEY
```

1. `docker compose` で起動する。

```bash
docker compose up --build
```

起動後のアクセス先は以下である。

- Gradio UI: `http://localhost:7860`

## 運用上の注意

- v2v で `.mp4` 以外の入力時は内部で mp4 変換を試行するため、`ffmpeg` が必要である

## テスト・品質チェック

- 全体品質チェック（Lint/Format/Type/Test + Docs）

```bash
uv run task quality
```

- テストのみ

```bash
uv run task test
```

- Lint 自動修正

```bash
uv run task lint:fix
```

## 設計ドキュメント

- `docs/README.md`
- `docs/00_設計書概要.md`
- `docs/10_要件定義.md`
- `docs/20_アーキテクチャ設計.md`
- `docs/30_運用リスクと課金設計.md`
- `docs/40_実装計画とテスト計画.md`
