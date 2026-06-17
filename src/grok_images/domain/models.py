from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class GenerationRequest:
    """i2i 生成リクエスト."""

    prompt: str
    source_image_path: Path
    model: str = "grok-imagine-image"
    n: int = 1
    resolution: str | None = None


@dataclass(frozen=True)
class GenerationResult:
    """i2i 生成結果."""

    image_url: str | None
    image_urls: list[str]
    request_id: str | None
    raw_response: dict[str, object]


@dataclass(frozen=True)
class VideoGenerationRequest:
    """i2v 生成リクエスト."""

    prompt: str
    source_image_url: str
    model: str = "grok-imagine-video"
    duration_seconds: int = 5
    resolution: str = "720p"
    output_format: str = "mp4"


@dataclass(frozen=True)
class VideoEditRequest:
    """v2v 編集リクエスト."""

    prompt: str
    source_video_url: str
    model: str = "grok-imagine-video"


@dataclass(frozen=True)
class VideoExtendRequest:
    """v2v 延長リクエスト（入力動画の末尾に生成を追記する）."""

    prompt: str
    source_video_url: str
    extension_duration_seconds: int
    model: str = "grok-imagine-video"


@dataclass(frozen=True)
class VideoGenerationResult:
    """i2v 生成結果."""

    video_url: str | None
    request_id: str | None
    job_id: str | None
    status: str | None
    raw_response: dict[str, object]
