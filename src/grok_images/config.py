from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """アプリケーション設定."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        populate_by_name=True,
    )

    xai_api_key: str = Field(default="", alias="XAI_API_KEY")
    xai_base_url: str = Field(default="https://api.x.ai", alias="XAI_BASE_URL")
    xai_i2i_path: str = Field(default="/v1/images/edits", alias="XAI_I2I_PATH")
    xai_i2i_timeout_seconds: float = Field(
        default=120.0, alias="XAI_I2I_TIMEOUT_SECONDS"
    )
    xai_i2v_path: str = Field(default="/v1/videos/generations", alias="XAI_I2V_PATH")
    xai_v2v_path: str = Field(default="/v1/videos/edits", alias="XAI_V2V_PATH")
    xai_v2v_extend_path: str = Field(
        default="/v1/videos/extensions", alias="XAI_V2V_EXTEND_PATH"
    )
    xai_i2v_status_path_template: str = Field(
        default="/v1/videos/{request_id}",
        alias="XAI_I2V_STATUS_PATH_TEMPLATE",
    )
    xai_i2v_poll_interval_seconds: float = Field(
        default=5.0,
        alias="XAI_I2V_POLL_INTERVAL_SECONDS",
        description="動画ジョブの状態取得間隔（秒）。公式例は数秒間隔が推奨される",
    )
    xai_i2v_poll_max_attempts: int = Field(
        default=180,
        alias="XAI_I2V_POLL_MAX_ATTEMPTS",
        description="動画ポーリングの最大試行回数。既定は間隔5秒×180回で約15分",
    )
    xai_i2v_poll_error_retry_limit: int = Field(
        default=8, alias="XAI_I2V_POLL_ERROR_RETRY_LIMIT"
    )
    request_timeout_seconds: float = Field(
        default=30.0, alias="REQUEST_TIMEOUT_SECONDS"
    )
    gradio_server_name: str = Field(default="0.0.0.0", alias="GRADIO_SERVER_NAME")
    gradio_server_port: int = Field(default=7860, alias="GRADIO_SERVER_PORT")
    gradio_share: bool = Field(default=False, alias="GRADIO_SHARE")
    log_level: str = Field(default="INFO", alias="LOG_LEVEL")
    prompt_history_enabled: bool = Field(
        default=True,
        alias="PROMPT_HISTORY_ENABLED",
        description="生成成功時にプロンプト履歴をファイルへ保存するか（i2i / i2v / v2v で別リスト）",
    )
    prompt_history_path: Path = Field(
        default=Path("data/prompt_history.json"),
        alias="PROMPT_HISTORY_PATH",
    )
    prompt_history_max_entries: int = Field(
        default=200,
        ge=1,
        alias="PROMPT_HISTORY_MAX_ENTRIES",
    )


settings = Settings()
