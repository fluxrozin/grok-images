from __future__ import annotations

from unittest.mock import MagicMock

from pytest_mock import MockerFixture

from grok_images import app
from grok_images.ui import pages


def test_build_main_page_builds_components_without_real_gradio(
    mocker: MockerFixture,
) -> None:
    """画面ビルダーが主要コンポーネントとイベントを構築できること."""

    class _FakeComponent:
        def click(
            self, *, fn: object, inputs: list[object], outputs: list[object]
        ) -> None:
            _ = (fn, inputs, outputs)

        def select(
            self, *, fn: object, inputs: list[object], outputs: list[object]
        ) -> None:
            _ = (fn, inputs, outputs)

        def change(
            self,
            *,
            fn: object,
            inputs: list[object],
            outputs: list[object],
            **kwargs: object,
        ) -> None:
            _ = (fn, inputs, outputs, kwargs)

    class _FakeContainer(_FakeComponent):
        def __enter__(self) -> "_FakeContainer":
            return self

        def __exit__(
            self,
            exc_type: type[BaseException] | None,
            exc: BaseException | None,
            tb: object,
        ) -> bool:
            _ = (exc_type, exc, tb)
            return False

    def _component_factory(*args: object, **kwargs: object) -> _FakeComponent:
        _ = (args, kwargs)
        return _FakeComponent()

    def _container_factory(*args: object, **kwargs: object) -> _FakeContainer:
        _ = (args, kwargs)
        return _FakeContainer()

    mocker.patch.object(pages.gr, "Blocks", side_effect=_container_factory)
    mocker.patch.object(pages.gr, "Tabs", side_effect=_container_factory)
    mocker.patch.object(pages.gr, "Tab", side_effect=_container_factory)
    mocker.patch.object(pages.gr, "Row", side_effect=_container_factory)
    mocker.patch.object(pages.gr, "Column", side_effect=_container_factory)
    mocker.patch.object(pages.gr, "Markdown", side_effect=_component_factory)
    mocker.patch.object(pages.gr, "Textbox", side_effect=_component_factory)
    mocker.patch.object(pages.gr, "Image", side_effect=_component_factory)
    mocker.patch.object(pages.gr, "Button", side_effect=_component_factory)
    mocker.patch.object(pages.gr, "Gallery", side_effect=_component_factory)
    mocker.patch.object(pages.gr, "DownloadButton", side_effect=_component_factory)
    mocker.patch.object(pages.gr, "Dropdown", side_effect=_component_factory)
    mocker.patch.object(pages.gr, "Radio", side_effect=_component_factory)
    mocker.patch.object(pages.gr, "Checkbox", side_effect=_component_factory)
    mocker.patch.object(pages.gr, "Video", side_effect=_component_factory)
    mocker.patch.object(pages.gr, "State", side_effect=_component_factory)

    page = pages.build_main_page(
        i2i_use_case=MagicMock(),
        i2v_use_case=MagicMock(),
        v2v_use_case=MagicMock(),
        history_store=MagicMock(),
    )

    assert isinstance(page, _FakeContainer)


def test_create_app_wires_dependencies(mocker: MockerFixture) -> None:
    """create_app がクライアント・ユースケース・ページを接続すること."""
    client = MagicMock()
    i2i_use_case = MagicMock()
    i2v_use_case = MagicMock()
    v2v_use_case = MagicMock()
    built_page = MagicMock()

    mocker.patch.object(app, "GrokApiClient", return_value=client)
    mock_i2i_ctor = mocker.patch.object(
        app, "GenerateI2IUseCase", return_value=i2i_use_case
    )
    mock_i2v_ctor = mocker.patch.object(
        app, "GenerateI2VUseCase", return_value=i2v_use_case
    )
    mock_v2v_ctor = mocker.patch.object(
        app, "GenerateV2VUseCase", return_value=v2v_use_case
    )
    mock_build_page = mocker.patch.object(
        app, "build_main_page", return_value=built_page
    )
    mocker.patch.object(app.settings, "xai_i2v_poll_interval_seconds", 5.0)
    mocker.patch.object(app.settings, "xai_i2v_poll_max_attempts", 180)

    result = app.create_app()

    assert result is built_page
    assert mock_i2i_ctor.call_count == 1
    assert mock_i2v_ctor.call_count == 1
    assert mock_v2v_ctor.call_count == 1
    assert mock_build_page.call_count == 1
    build_kw = mock_build_page.call_args.kwargs
    assert "history_store" in build_kw


def test_main_launches_app_with_gradio_settings(mocker: MockerFixture) -> None:
    """main が Gradio 起動設定を使って launch を呼ぶこと."""
    app_instance = MagicMock()
    mocker.patch.object(app, "create_app", return_value=app_instance)
    mocker.patch.object(app.settings, "gradio_server_name", "0.0.0.0")
    mocker.patch.object(app.settings, "gradio_server_port", 7860)
    mocker.patch.object(app.settings, "gradio_share", False)

    app.main()

    assert app_instance.launch.call_count == 1
    launch_kw = app_instance.launch.call_args.kwargs
    assert launch_kw["server_name"] == "0.0.0.0"
    assert launch_kw["server_port"] == 7860
    assert launch_kw["share"] is False
    assert launch_kw["css"] == pages.SQUARE_IMAGE_CSS
