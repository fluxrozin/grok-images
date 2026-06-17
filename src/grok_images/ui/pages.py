from __future__ import annotations

from functools import partial

import gradio as gr

from grok_images.application.usecases.generate_i2i import GenerateI2IUseCase
from grok_images.application.usecases.generate_i2v import GenerateI2VUseCase
from grok_images.application.usecases.generate_v2v import GenerateV2VUseCase
from grok_images.infrastructure.prompt_history import PromptHistoryStore
from grok_images.ui.handlers import (
    apply_prompt_history_selection,
    remove_prompt_history_entry,
    build_i2i_download_value,
    build_i2v_download_value,
    build_v2v_download_value,
    load_i2i_source_image_from_i2i_result,
    load_i2i_source_image_from_url,
    load_i2v_source_image_from_i2i_result,
    load_i2v_source_image_from_url,
    load_v2v_source_video_from_i2v_result,
    load_v2v_source_video_from_v2v_result,
    load_v2v_source_video_from_url,
    prepare_i2i_download_file,
    update_v2v_extend_duration_visibility,
    prepare_i2v_download_file,
    prepare_v2v_download_file,
    run_i2i_generation,
    run_i2v_generation,
    run_v2v_generation,
    select_i2i_result_url,
    select_i2v_result_url,
    select_v2v_result_url,
)

SQUARE_IMAGE_CSS = """
.square-image {
  width: min(44vw, 560px) !important;
  aspect-ratio: 1 / 1;
}

.square-image img,
.square-image canvas,
.square-image .image-container,
.square-image .wrap {
  width: 100% !important;
  height: 100% !important;
  object-fit: contain !important;
}

.square-video {
  width: min(44vw, 560px) !important;
  aspect-ratio: 1 / 1;
}

.square-video video,
.square-video .wrap,
.square-video .video-container {
  width: 100% !important;
  height: 100% !important;
  object-fit: contain !important;
}

.square-gallery {
  width: min(44vw, 560px) !important;
  aspect-ratio: 1 / 1;
}

.square-gallery > .wrap,
.square-gallery .wrap,
.square-gallery .grid-wrap,
.square-gallery .grid-container,
.square-gallery .empty {
  width: 100% !important;
  height: 100% !important;
  min-height: 0 !important;
}

:fullscreen {
  background: #000000 !important;
}

:fullscreen img,
:fullscreen canvas,
:-webkit-full-screen img,
:-webkit-full-screen canvas {
  display: block;
  width: auto !important;
  height: auto !important;
  max-width: 100vw !important;
  max-height: 100vh !important;
  margin: auto !important;
  object-fit: contain !important;
}

@media (max-width: 900px) {
  .square-image {
    width: min(92vw, 560px) !important;
  }
  .square-video {
    width: min(92vw, 560px) !important;
  }
  .square-gallery {
    width: min(92vw, 560px) !important;
  }
}
"""


def build_main_page(
    i2i_use_case: GenerateI2IUseCase,
    i2v_use_case: GenerateI2VUseCase,
    v2v_use_case: GenerateV2VUseCase,
    history_store: PromptHistoryStore,
) -> gr.Blocks:
    """i2i / i2v 画面を構築する."""
    initial_i2i_prompt_history = history_store.list_prompts("i2i")
    initial_i2v_prompt_history = history_store.list_prompts("i2v")
    initial_v2v_prompt_history = history_store.list_prompts("v2v")
    with gr.Blocks(title="Grok Imagine") as app:
        gr.Markdown("# Grok Imagine")
        status = gr.Textbox(label="ジョブ状態", interactive=False)

        with gr.Tabs():
            with gr.Tab("i2i"):
                with gr.Row():
                    with gr.Column():
                        source_image = gr.Image(
                            label="入力画像",
                            type="filepath",
                            sources=["upload"],
                            buttons=[],
                            elem_classes=["square-image"],
                        )
                        i2i_source_url = gr.Textbox(
                            label="入力画像 URL",
                            placeholder="https://example.com/input.png",
                        )
                        with gr.Row():
                            i2i_load_url_button = gr.Button("URL ロード")
                            i2i_load_result_button = gr.Button("i2i 結果ロード")
                        i2i_gallery_urls_state = gr.State(value=[])
                    with gr.Column():
                        generated_images = gr.Gallery(
                            label="生成結果一覧",
                            columns=2,
                            height="auto",
                            object_fit="contain",
                            elem_classes=["square-gallery"],
                            buttons=["download", "fullscreen"],
                        )
                        i2i_result_url = gr.Textbox(
                            label="i2i 結果 URL",
                            interactive=False,
                        )
                        i2i_download_path_state = gr.State(value=None)
                        gr.DownloadButton(
                            "i2i 結果をダウンロード",
                            value=build_i2i_download_value,
                            inputs=[i2i_download_path_state],
                        )
                with gr.Row():
                    i2i_prompt_history = gr.Dropdown(
                        label="プロンプト履歴（i2i のみ）",
                        choices=initial_i2i_prompt_history,
                        allow_custom_value=False,
                        scale=4,
                    )
                    i2i_apply_history_button = gr.Button("履歴を反映")
                    i2i_delete_history_button = gr.Button("選択を削除")
                i2i_prompt = gr.Textbox(
                    label="プロンプト", lines=3, placeholder="画像生成指示を入力する"
                )
                with gr.Row():
                    i2i_model = gr.Dropdown(
                        label="i2i モデル",
                        choices=["grok-imagine-image", "grok-imagine-image-pro"],
                        value="grok-imagine-image",
                    )
                    i2i_number_of_images = gr.Dropdown(
                        label="生成枚数",
                        choices=list(range(1, 5)),
                        value=1,
                    )
                    i2i_resolution = gr.Dropdown(
                        label="解像度",
                        choices=["既定", "1k", "2k"],
                        value="既定",
                    )
                with gr.Row():
                    i2i_run_button = gr.Button("i2i 生成する", variant="primary")

            with gr.Tab("i2v"):
                with gr.Row():
                    with gr.Column():
                        i2v_source_image = gr.Image(
                            label="入力画像",
                            type="filepath",
                            sources=["upload"],
                            buttons=[],
                            elem_classes=["square-image"],
                        )
                        i2v_source_image_url = gr.Textbox(
                            label="入力画像 URL",
                            placeholder="https://example.com/input.png",
                        )
                        with gr.Row():
                            i2v_load_url_button = gr.Button("URL ロード")
                            i2v_load_i2i_button = gr.Button("i2i 結果ロード")
                    with gr.Column():
                        i2v_generated_videos = gr.Gallery(
                            label="生成結果一覧",
                            columns=2,
                            height="auto",
                            object_fit="contain",
                            elem_classes=["square-gallery"],
                            buttons=["download", "fullscreen"],
                        )
                        i2v_result_url = gr.Textbox(
                            label="i2v 結果 URL",
                            interactive=False,
                        )
                        i2v_result_urls_state = gr.State(value=[])
                        i2v_gallery_items_state = gr.State(value=[])
                        i2v_download_path_state = gr.State(value=None)
                        gr.DownloadButton(
                            "i2v 結果をダウンロード",
                            value=build_i2v_download_value,
                            inputs=[i2v_download_path_state],
                        )
                with gr.Row():
                    i2v_prompt_history = gr.Dropdown(
                        label="プロンプト履歴（i2v のみ）",
                        choices=initial_i2v_prompt_history,
                        allow_custom_value=False,
                        scale=4,
                    )
                    i2v_apply_history_button = gr.Button("履歴を反映")
                    i2v_delete_history_button = gr.Button("選択を削除")
                i2v_prompt = gr.Textbox(
                    label="動画化プロンプト",
                    lines=3,
                    placeholder="動画生成指示を入力する",
                )
                with gr.Row():
                    i2v_model = gr.Dropdown(
                        label="i2v モデル",
                        choices=["grok-imagine-video"],
                        value="grok-imagine-video",
                        allow_custom_value=True,
                    )
                    i2v_duration_seconds = gr.Dropdown(
                        label="生成秒数",
                        choices=list(range(1, 16)),
                        value=5,
                    )
                    i2v_resolution = gr.Dropdown(
                        label="解像度",
                        choices=["480p", "720p"],
                        value="480p",
                    )
                    i2v_output_format = gr.Dropdown(
                        label="出力形式",
                        choices=["mp4", "webm"],
                        value="mp4",
                    )
                with gr.Row():
                    i2v_run_button = gr.Button("i2v 生成する", variant="primary")

            with gr.Tab("v2v"):
                with gr.Row():
                    with gr.Column():
                        v2v_source_video = gr.Video(
                            label="入力動画",
                            sources=["upload"],
                            buttons=[],
                            elem_classes=["square-video"],
                        )
                        v2v_source_video_url = gr.Textbox(
                            label="入力動画 URL",
                            placeholder="https://example.com/input.mp4",
                        )
                        with gr.Row():
                            v2v_load_url_button = gr.Button("URL ロード")
                            v2v_load_i2v_button = gr.Button("i2v 結果ロード")
                            v2v_load_v2v_button = gr.Button("v2v 結果ロード")
                    with gr.Column():
                        v2v_generated_videos = gr.Gallery(
                            label="v2v 結果一覧",
                            columns=2,
                            height="auto",
                            object_fit="contain",
                            elem_classes=["square-gallery"],
                            buttons=["download", "fullscreen"],
                        )
                        v2v_result_url = gr.Textbox(
                            label="v2v 結果 URL",
                            interactive=False,
                        )
                        v2v_result_urls_state = gr.State(value=[])
                        v2v_gallery_items_state = gr.State(value=[])
                        v2v_download_path_state = gr.State(value=None)
                        gr.DownloadButton(
                            "v2v 結果をダウンロード",
                            value=build_v2v_download_value,
                            inputs=[v2v_download_path_state],
                        )
                with gr.Row():
                    v2v_prompt_history = gr.Dropdown(
                        label="プロンプト履歴（v2v のみ）",
                        choices=initial_v2v_prompt_history,
                        allow_custom_value=False,
                        scale=4,
                    )
                    v2v_apply_history_button = gr.Button("履歴を反映")
                    v2v_delete_history_button = gr.Button("選択を削除")
                v2v_operation = gr.Radio(
                    label="モード",
                    choices=[
                        ("編集（既存動画をプロンプトで変更）", "edit"),
                        ("延長（末尾に続きを生成）", "extend"),
                    ],
                    value="edit",
                )
                v2v_extend_duration_seconds = gr.Dropdown(
                    label="延長する秒数（入力動画の後に付く長さ、2〜10）",
                    choices=list(range(2, 11)),
                    value=5,
                    visible=False,
                )
                v2v_prompt = gr.Textbox(
                    label="プロンプト",
                    lines=3,
                    placeholder="編集内容、または延長で続けたい展開を入力する",
                )
                with gr.Row():
                    v2v_model = gr.Dropdown(
                        label="v2v モデル",
                        choices=["grok-imagine-video"],
                        value="grok-imagine-video",
                        allow_custom_value=True,
                    )
                with gr.Row():
                    v2v_run_button = gr.Button("v2v 実行する", variant="primary")

        i2i_run_button.click(
            fn=partial(
                run_i2i_generation,
                use_case=i2i_use_case,
                history_store=history_store,
            ),
            inputs=[
                source_image,
                i2i_prompt,
                i2i_model,
                i2i_number_of_images,
                i2i_resolution,
                i2i_gallery_urls_state,
            ],
            outputs=[
                generated_images,
                i2i_result_url,
                i2i_gallery_urls_state,
                status,
                i2i_prompt_history,
                i2v_prompt_history,
                v2v_prompt_history,
            ],
        )
        i2i_apply_history_button.click(
            fn=apply_prompt_history_selection,
            inputs=[i2i_prompt_history],
            outputs=[i2i_prompt],
        )
        i2i_delete_history_button.click(
            fn=partial(
                remove_prompt_history_entry,
                history_store=history_store,
                tab="i2i",
            ),
            inputs=[i2i_prompt_history],
            outputs=[
                i2i_prompt_history,
                i2v_prompt_history,
                v2v_prompt_history,
            ],
        )
        generated_images.select(
            fn=select_i2i_result_url,
            inputs=[i2i_gallery_urls_state],
            outputs=[i2i_result_url, status],
        )
        i2i_load_url_button.click(
            fn=load_i2i_source_image_from_url,
            inputs=[i2i_source_url],
            outputs=[source_image, status],
        )
        i2i_load_result_button.click(
            fn=load_i2i_source_image_from_i2i_result,
            inputs=[i2i_result_url],
            outputs=[source_image, status],
        )
        i2v_load_url_button.click(
            fn=load_i2v_source_image_from_url,
            inputs=[i2v_source_image_url],
            outputs=[i2v_source_image, status],
        )
        i2v_load_i2i_button.click(
            fn=load_i2v_source_image_from_i2i_result,
            inputs=[i2i_result_url],
            outputs=[i2v_source_image, status],
        )
        i2v_run_button.click(
            fn=partial(
                run_i2v_generation,
                use_case=i2v_use_case,
                history_store=history_store,
            ),
            inputs=[
                i2v_source_image,
                i2v_source_image_url,
                i2v_prompt,
                i2v_model,
                i2v_duration_seconds,
                i2v_resolution,
                i2v_output_format,
                i2v_result_urls_state,
                i2v_gallery_items_state,
            ],
            outputs=[
                i2v_generated_videos,
                i2v_result_url,
                i2v_result_urls_state,
                i2v_gallery_items_state,
                i2v_download_path_state,
                status,
                i2i_prompt_history,
                i2v_prompt_history,
                v2v_prompt_history,
            ],
        )
        i2v_apply_history_button.click(
            fn=apply_prompt_history_selection,
            inputs=[i2v_prompt_history],
            outputs=[i2v_prompt],
        )
        i2v_delete_history_button.click(
            fn=partial(
                remove_prompt_history_entry,
                history_store=history_store,
                tab="i2v",
            ),
            inputs=[i2v_prompt_history],
            outputs=[
                i2i_prompt_history,
                i2v_prompt_history,
                v2v_prompt_history,
            ],
        )
        i2v_generated_videos.select(
            fn=select_i2v_result_url,
            inputs=[i2v_result_urls_state],
            outputs=[i2v_result_url, status],
        )
        v2v_load_url_button.click(
            fn=load_v2v_source_video_from_url,
            inputs=[v2v_source_video_url],
            outputs=[v2v_source_video, status],
        )
        v2v_load_i2v_button.click(
            fn=load_v2v_source_video_from_i2v_result,
            inputs=[i2v_result_url],
            outputs=[v2v_source_video, status],
        )
        v2v_load_v2v_button.click(
            fn=load_v2v_source_video_from_v2v_result,
            inputs=[v2v_result_url],
            outputs=[v2v_source_video, status],
        )
        v2v_operation.change(
            fn=update_v2v_extend_duration_visibility,
            inputs=[v2v_operation],
            outputs=[v2v_extend_duration_seconds],
            show_progress="hidden",
            queue=False,
        )
        v2v_run_button.click(
            fn=partial(
                run_v2v_generation,
                use_case=v2v_use_case,
                history_store=history_store,
            ),
            inputs=[
                v2v_source_video,
                v2v_source_video_url,
                v2v_operation,
                v2v_extend_duration_seconds,
                v2v_prompt,
                v2v_model,
                v2v_result_urls_state,
                v2v_gallery_items_state,
            ],
            outputs=[
                v2v_generated_videos,
                v2v_result_url,
                v2v_result_urls_state,
                v2v_gallery_items_state,
                status,
                i2i_prompt_history,
                i2v_prompt_history,
                v2v_prompt_history,
            ],
        )
        v2v_apply_history_button.click(
            fn=apply_prompt_history_selection,
            inputs=[v2v_prompt_history],
            outputs=[v2v_prompt],
        )
        v2v_delete_history_button.click(
            fn=partial(
                remove_prompt_history_entry,
                history_store=history_store,
                tab="v2v",
            ),
            inputs=[v2v_prompt_history],
            outputs=[
                i2i_prompt_history,
                i2v_prompt_history,
                v2v_prompt_history,
            ],
        )
        v2v_generated_videos.select(
            fn=select_v2v_result_url,
            inputs=[v2v_result_urls_state],
            outputs=[v2v_result_url, status],
        )
        i2i_result_url.change(
            fn=prepare_i2i_download_file,
            inputs=[i2i_result_url, status],
            outputs=[i2i_download_path_state, status],
        )
        i2v_result_url.change(
            fn=prepare_i2v_download_file,
            inputs=[i2v_result_url, status],
            outputs=[i2v_download_path_state, status],
        )
        v2v_result_url.change(
            fn=prepare_v2v_download_file,
            inputs=[v2v_result_url, status],
            outputs=[v2v_download_path_state, status],
        )
    return app
