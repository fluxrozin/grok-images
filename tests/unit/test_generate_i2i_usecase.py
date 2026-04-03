from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import pytest
from pytest_mock import MockerFixture

from grok_images.application.usecases.generate_i2i import GenerateI2IUseCase
from grok_images.domain.models import GenerationResult
from grok_images.errors import InputValidationError


def test_run_calls_client_and_returns_result(
    tmp_path: Path, mocker: MockerFixture
) -> None:
    """正常系でクライアント呼び出し結果を返すこと."""
    image_path = tmp_path / "input.png"
    image_path.write_bytes(b"dummy-image")
    expected = GenerationResult(
        image_url="https://example.com/result.png",
        image_urls=["https://example.com/result.png"],
        request_id="req-123",
        raw_response={"ok": True},
    )
    mock_client = MagicMock()
    mocker.patch.object(mock_client, "generate_image_to_image", return_value=expected)
    use_case = GenerateI2IUseCase(client=mock_client)

    result = use_case.run(
        source_image_path=str(image_path),
        prompt="sunset city",
    )

    assert result == expected
    assert mock_client.generate_image_to_image.call_count == 1


def test_run_raises_error_when_prompt_is_empty(tmp_path: Path) -> None:
    """プロンプト空文字時に入力検証エラーとなること."""
    image_path = tmp_path / "input.png"
    image_path.write_bytes(b"dummy-image")
    mock_client = MagicMock()
    use_case = GenerateI2IUseCase(client=mock_client)

    with pytest.raises(InputValidationError):
        use_case.run(source_image_path=str(image_path), prompt="   ")


def test_run_raises_error_when_image_not_found() -> None:
    """画像パス不存在時に入力検証エラーとなること."""
    mock_client = MagicMock()
    use_case = GenerateI2IUseCase(client=mock_client)

    with pytest.raises(InputValidationError):
        use_case.run(source_image_path=str(Path("missing.png")), prompt="ok")


def test_run_raises_error_when_model_is_invalid(tmp_path: Path) -> None:
    """未知モデル指定時に入力検証エラーとなること."""
    image_path = tmp_path / "input.png"
    image_path.write_bytes(b"dummy-image")
    mock_client = MagicMock()
    use_case = GenerateI2IUseCase(client=mock_client)

    with pytest.raises(InputValidationError):
        use_case.run(
            source_image_path=str(image_path),
            prompt="ok",
            model="grok-imagine-image-ultra",
        )


def test_run_raises_error_when_number_of_images_exceeds_limit(tmp_path: Path) -> None:
    """生成枚数が上限超過時に入力検証エラーとなること."""
    image_path = tmp_path / "input.png"
    image_path.write_bytes(b"dummy-image")
    mock_client = MagicMock()
    use_case = GenerateI2IUseCase(client=mock_client)

    with pytest.raises(InputValidationError):
        use_case.run(
            source_image_path=str(image_path),
            prompt="ok",
            number_of_images=5,
        )


def test_run_raises_error_when_resolution_is_invalid(tmp_path: Path) -> None:
    """未知解像度指定時に入力検証エラーとなること."""
    image_path = tmp_path / "input.png"
    image_path.write_bytes(b"dummy-image")
    mock_client = MagicMock()
    use_case = GenerateI2IUseCase(client=mock_client)

    with pytest.raises(InputValidationError):
        use_case.run(
            source_image_path=str(image_path),
            prompt="ok",
            resolution="4k",
        )


def test_run_passes_number_of_images_as_batch_size_to_client(
    tmp_path: Path, mocker: MockerFixture
) -> None:
    """生成枚数指定時に n へ反映して単発リクエストすること."""
    image_path = tmp_path / "input.png"
    image_path.write_bytes(b"dummy-image")
    mock_client = MagicMock()
    mocker.patch.object(
        mock_client,
        "generate_image_to_image",
        return_value=GenerationResult(
            image_url="https://example.com/result-1.png",
            image_urls=[
                "https://example.com/result-1.png",
                "https://example.com/result-2.png",
                "https://example.com/result-3.png",
            ],
            request_id="req-1",
            raw_response={"index": 3},
        ),
    )
    use_case = GenerateI2IUseCase(client=mock_client)

    result = use_case.run(
        source_image_path=str(image_path),
        prompt="sunset city",
        number_of_images=3,
    )

    assert result.image_url == "https://example.com/result-1.png"
    assert result.image_urls == [
        "https://example.com/result-1.png",
        "https://example.com/result-2.png",
        "https://example.com/result-3.png",
    ]
    assert result.request_id == "req-1"
    assert result.raw_response == {"index": 3}
    assert mock_client.generate_image_to_image.call_count == 1
    sent_request = mock_client.generate_image_to_image.call_args.args[0]
    assert sent_request.n == 3
