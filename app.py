"""ZPix Gradio app."""

# Based on https://huggingface.co/spaces/Tongyi-MAI/Z-Image-Turbo
from argparse import ArgumentParser
from functools import partial
from os import environ
from pathlib import Path
from shutil import rmtree

import gradio as gr
import torch
from gradio_canvas import Canvas
from gradio_cleaning import Cleaning
from gradio_palette import Palette
from gradio_prompt import CompositionEvent, InstructionEvent, Prompt
from gradio_select_tools import (
    EllipseSelectTool,
    FreehandLassoTool,
    PolygonalLassoTool,
    RectangleSelectTool,
)

# Force tensorwise FP8 matmul kernels as a fallback on hardware that lacks
# native row-wise FP8 support, such as consumer NVIDIA Blackwell cards.
# This must run before importing SDNQ, which reads the variable at import time.
if torch.cuda.is_available() and torch.cuda.get_device_capability() >= (12, 0):
    environ.setdefault("SDNQ_USE_TENSORWISE_FP8_MM", "1")

# Skip the Triton matmul kernels SDNQ enables by default since 0.2.2:
# they autotune for every new matrix shape, which makes the first
# generations extremely slow.
environ.setdefault("SDNQ_USE_TRITON_MM", "0")

# Also skip the SDNQ OpenVINO matmul kernels as ZPix requires a GPU.
environ.setdefault("SDNQ_USE_OPENVINO_MM", "0")

from sdnq import SDNQConfig  # noqa: F401

from source.py.blocking_task import BlockingTask
from source.py.custom_errors import BusyPortError
from source.py.custom_theme import get_theme
from source.py.disclaimer import TermsOfUse
from source.py.ex_prompts import get_example_prompts, show_example_prompts
from source.py.files_cleaning import (
    clean_selected,
    measure_cleanables,
    open_cleaning_modal,
    validate_cleaning,
)
from source.py.high_res_fix import HIGH_RES_FIX_FACTORS
from source.py.ideogram.prompt.generation import (
    assemble_prompt,
    validate_raw_prompt,
    validate_raw_prompt_kind,
)
from source.py.ideogram.prompt.representations import (
    check_prompt_input,
    clear_prompt,
    last_accepted_prompt,
    reuse_prompt,
    show_prompt_repr,
    toggle_prompt_repr,
)
from source.py.ideogram.prompt.schema import MAX_COLORS
from source.py.ideogram.prompt.style_fields import (
    MEDIUMS,
    show_rand_example,
    style_from_fields,
)
from source.py.image_discard import discard_image
from source.py.image_gen import generate
from source.py.image_models import fetch_model, find_model, get_models
from source.py.image_pipe import ImagePipeline
from source.py.image_segmentation import download_model as download_segmentation_model
from source.py.image_segmentation import find_subject
from source.py.lora_models import (
    extract_lora_name,
    select_lora_file,
    set_lora_strength,
    swap_lora,
    unload_lora,
    validate_lora_swap,
)
from source.py.os_abstract import (
    get_key_name,
    get_size_base,
    open_with_default_app,
)
from source.py.output_dir import change_output_dir, get_output_dir
from source.py.prompt_modes import (
    EMPTY_PROMPT_STATE,
    IDEOGRAM_I2I,
    IDEOGRAM_T2I,
    PromptState,
    get_prompt_slot,
    store_prompt,
)
from source.py.ref_images import (
    fit_aspect_to_first_ref,
    get_ref_images_file_count,
    get_ref_images_label,
    show_ref_image_strength,
    update_ref_images,
)
from source.py.regional_edits import (
    get_inpaint_steps,
    get_inpaint_strength_ratio,
    sync_inpaint_steps,
    sync_ui_to_inpainting_mode,
)
from source.py.resolutions import get_aspects_and_resolutions, parse_resolution
from source.py.server_close import close_server
from source.py.translations import get_translate_func
from source.py.trigger_word import remove_trigger_word, update_trigger_word
from source.py.update_check import check_for_updates
from source.py.used_prompt import sync_used_prompt
from source.py.user_data_dir import (
    get_triton_user_cache_dir,
    get_user_cache_dir,
    get_user_preferences_dir,
    migrate_user_preferences,
)
from source.py.user_temp_dir import get_user_temp_dir

if __name__ == "__main__":
    # Parse args.
    arg_parser = ArgumentParser()
    arg_parser.add_argument("--in-browser", action="store_true", default=False)
    arg_parser.add_argument("--locale", type=str, required=False, default="en-US")
    args, _ = arg_parser.parse_known_args()

    # Check GPU.
    if not (
        torch.cuda.is_available()
        or torch.xpu.is_available()
        or torch.backends.mps.is_available()
    ):
        raise RuntimeError(
            "PyTorch couldn't find an accelerator; try updating your GPU drivers."
        )

    # Set paths.

    # Triton and PyTorch Inductor caches directories.
    environ["TRITON_CACHE_DIR"] = str(get_triton_user_cache_dir())
    environ["TORCHINDUCTOR_CACHE_DIR"] = str(get_user_cache_dir() / "Inductor")

    app_dir = Path(__file__).parent
    """App directory."""

    # As we store temp files created by Gradio in a ZPix folder
    # we can remove them without worry about impacting other Gradio apps.
    gradio_temp_dir = get_user_temp_dir() / "Gradio"
    environ["GRADIO_TEMP_DIR"] = str(gradio_temp_dir)

    # This temp directory may hold files existing also in output directory
    # so we clear it on each app run to save space.
    rmtree(gradio_temp_dir, ignore_errors=True)

    assets_dir = app_dir / "assets"
    """Assets directory."""

    # Let's serve assets directly.
    gr.set_static_paths(paths=[assets_dir])

    migrate_user_preferences()

    output_dir = get_output_dir()
    """The folder where ZPix saves generated images."""

    # Add helpers.

    t = get_translate_func(app_dir / "translations", args.locale)
    """Translation function."""

    metadata: dict[str, str] = {}
    """App metadata."""

    def get_metadata(filename: str) -> str:
        """Get metadata."""
        if filename not in metadata:
            file = app_dir / "metadata" / filename
            metadata[filename] = file.read_text()

        return metadata[filename]

    # Build UI.
    with gr.Blocks(
        title=f"{get_metadata('NAME')} {get_metadata('VERSION')}",
        fill_width=True,
        analytics_enabled=False,
    ) as app:
        models = get_models(app_dir / "data" / "curated_models.json")
        """Available image models."""

        image_pipe = ImagePipeline()
        """Current image pipeline."""

        initial_model = image_pipe.load(
            next(m for m in models if m.name == "FLUX.2 [klein] 4B HQ")
        )

        model = gr.State(value=initial_model)
        """Loaded image model."""

        (
            resolutions_by_aspect,
            default_resolution_choices,
            aspect_ratio_choices,
            default_aspect_ratio,
        ) = get_aspects_and_resolutions()

        tou = TermsOfUse(get_user_preferences_dir() / "tou_accepted")

        curated_models_list = app_dir / "data" / "complete" / "curated_models.list"
        """All models ZPix has curated since its beginning."""

        cleaning = Cleaning(
            title=t("Select files to clean"),
            clean_label=t("Clean"),
            cancel_label=t("Cancel"),
            size_base=get_size_base(),
        )

        with gr.Row(elem_classes=[] if tou.accepted() else ["blurred"]) as ui_row:
            with gr.Column(min_width=48, elem_classes=["sidebar"]):
                swap_lora_btn = gr.Button(
                    "",
                    icon=assets_dir / "lora_grad.svg",
                    elem_id="swap-lora-btn",
                )
                gr.HTML(
                    js_on_load=f"""
                        const btn = document.getElementById("swap-lora-btn")
                        btn.title = "{t("Load a LoRA file to apply a new style")}"
                    """
                )

                lora_path = gr.State(value=None)
                """Path of LoRA to load or loaded."""

                lora_name = gr.State(value=None)
                """Name of loaded LoRA."""

                show_adv_params_btn = gr.Button(
                    "",
                    icon=assets_dir / "ian-anandara" / "control.svg",
                    elem_id="show-adv-params-btn",
                )
                gr.HTML(
                    js_on_load=f"""
                        const btn = document.getElementById("show-adv-params-btn")
                        btn.title = "{t("Control more params (CFG, Steps...)")}"
                    """
                )

                show_seed_btn = gr.Button(
                    "",
                    icon=assets_dir / "juicy-fish" / "dice.svg",
                    elem_id="show-seed-btn",
                )
                gr.HTML(
                    js_on_load=f"""
                        const btn = document.getElementById("show-seed-btn")
                        btn.title = "{t("Use a specific or random seed")}"
                    """
                )

                change_out_folder_btn = gr.Button(
                    "",
                    icon=assets_dir / "freepik" / "folder.svg",
                    elem_id="change-output-folder-btn",
                )
                gr.HTML(
                    js_on_load=f"""
                        const btn = document.getElementById("change-output-folder-btn")
                        btn.title = "{t("Change output folder")}"
                    """
                )
                change_out_folder_btn.click(
                    lambda: change_output_dir(t),
                )

                clean_btn = gr.Button(
                    "",
                    icon=assets_dir / "smashicons" / "broom_2954888.svg",
                    elem_id="clean-btn",
                )
                gr.HTML(
                    js_on_load=f"""
                        const btn = document.getElementById("clean-btn")
                        btn.title = "{t("Clean files downloaded by ZPix (models and other caches)")}"
                    """
                )

                # On cleaning button click: validate cleaning, show modal, then
                # measure sizes.
                clean_btn.click(validate_cleaning).success(
                    lambda: open_cleaning_modal(curated_models_list, image_pipe, t),
                    outputs=cleaning,
                ).then(
                    lambda: measure_cleanables(curated_models_list, image_pipe, t),
                    outputs=cleaning,
                )

                # On "Clean" click: hide modal, validate cleaning again, as another
                # browser tab may have started a blocking task, then clean
                # selected files.
                cleaning.clean(
                    lambda: gr.update(visible=False),
                    outputs=cleaning,
                ).then(validate_cleaning).success(
                    lambda v: clean_selected(v, curated_models_list, image_pipe, t),
                    inputs=cleaning,
                ).success(
                    lambda: gr.Info(t("Cleaning done."), duration=2),
                )

                cleaning.close(lambda: gr.update(visible=False), outputs=cleaning)

                access_faq_btn = gr.Button(
                    "",
                    icon=assets_dir / "kerismaker" / "tech_13631866.svg",
                    elem_id="access-faq-btn",
                )
                gr.HTML(
                    js_on_load=f"""
                        const btn = document.getElementById("access-faq-btn")
                        btn.title = "{t("Access the ZPix FAQ")}"
                    """
                )
                access_faq_btn.click(
                    lambda: open_with_default_app(
                        f"{get_metadata('HOME_URL')}/blob/main/docs/FAQ.md"
                    ),
                )

                donate_btn = gr.Button(
                    "",
                    icon=assets_dir / "kofi_symbol.svg",
                    elem_id="donate-btn",
                )
                gr.HTML(
                    js_on_load=f"""
                        const btn = document.getElementById("donate-btn")
                        btn.title = "{t("Keep project developer awake with a coffee")} 😄"
                    """
                )
                donate_btn.click(
                    lambda: open_with_default_app(get_metadata("DONATE_URL")),
                )

            with gr.Column():
                with gr.Row():
                    model_select = gr.Dropdown(
                        container=False,
                        scale=2,
                        choices=[(t(m.name), m.id) for m in models],
                        value=initial_model.id,
                        filterable=False,
                        elem_id="model-select",
                    )
                    gr.HTML(
                        visible="hidden",
                        js_on_load=f"""
                            let select = document.getElementById("model-select")
                            select.title = "{t("For more contextual edits, select [klein]")}"
                        """,
                    )
                    model_status = gr.HTML(
                        t("Model loaded"),
                        elem_id="model-status",
                    )

                trigger_words = gr.State(value=[None, None])
                """Trigger words (previous, current)."""

                show_raw_repr = gr.State(value=False)
                """Does the prompt show its value raw, rather than as fields,
                when the loaded model has a prompt schema?"""

                already_reported = gr.State(value=[])
                """Issues of the prompt as a caption, already reported to user."""

                # The text in use is in the prompt: it is stored as user leaves it.
                # Elements without a bounding box stay unseen in the multi-field
                # representation, yet are sent with any description.
                prompt_state = gr.State(value=EMPTY_PROMPT_STATE)
                """Prompts by schema, then mode, e.g. text-to-image or image-to-image.
                Those of Ideogram come with the style of its fields and the
                composition user edits in the Background field and on the canvas,
                or with the instruction they edit on the canvas too."""

                prompt_slot = gr.State(
                    value=get_prompt_slot(
                        image_pipe, initial_model, ref_images=None, lasso=None
                    )
                )
                """Schema and mode of the prompt in use."""

                raw_prompt = gr.State(value=None)
                """Raw prompt, while a model without its schema is loaded."""

                last_prompt = gr.State(value="")
                """Last prompt accepted, to put it back if one user drops or pastes
                over it is refused."""

                # Rendered right of the prompt, which hosts a tool on it.
                alt = get_key_name("Alt")
                selection_tooltips = [
                    t("Shift: add to selection"),
                    t("{alt}: subtract from selection").format(alt=alt),
                    t("Shift+{alt}: intersect with selection").format(alt=alt),
                ]
                free_lasso = FreehandLassoTool(
                    enable_tooltip=t("Enable lasso (L)"),
                    disable_tooltip=t("Disable lasso"),
                    draw_tooltip=t("Select an area to inpaint"),
                    clear_tooltip="\n".join(
                        [*selection_tooltips, t("Click: clear selection")]
                    ),
                    interactive=image_pipe.supports_mask_image(),
                    render=False,
                )
                """Region to edit in displayed document."""

                # Select tools share their selection with `free_lasso`, whose value follows it.
                poly_lasso = PolygonalLassoTool(
                    enable_tooltip=t("Enable polygonal lasso (L)"),
                    disable_tooltip=t("Disable polygonal lasso"),
                    draw_tooltip=t("Click around an area to inpaint"),
                    clear_tooltip="\n".join(
                        [
                            *selection_tooltips,
                            t("{ctrl}+D: clear selection").format(
                                ctrl=get_key_name("Ctrl")
                            ),
                        ]
                    ),
                    interactive=image_pipe.supports_mask_image(),
                    render=False,
                )
                rect_select = RectangleSelectTool(
                    enable_tooltip=t("Enable rectangular selection (M)"),
                    disable_tooltip=t("Disable rectangular selection"),
                    draw_tooltip=t("Select an area to inpaint"),
                    clear_tooltip="\n".join(
                        [*selection_tooltips, t("Click: clear selection")]
                    ),
                    interactive=image_pipe.supports_mask_image(),
                    render=False,
                )
                ellipse_select = EllipseSelectTool(
                    enable_tooltip=t("Enable elliptical selection (M)"),
                    disable_tooltip=t("Disable elliptical selection"),
                    draw_tooltip=t("Select an area to inpaint"),
                    clear_tooltip="\n".join(
                        [*selection_tooltips, t("Click: clear selection")]
                    ),
                    interactive=image_pipe.supports_mask_image(),
                    render=False,
                )
                select_tools = [free_lasso, poly_lasso, rect_select, ellipse_select]

                canvas = Canvas(
                    label=t("Canvas"),
                    show_label=False,
                    tools=[
                        [free_lasso, poly_lasso],
                        [rect_select, ellipse_select],
                    ],
                    result_tooltip=t("See this result"),
                    imported_tooltip=t("See the imported image"),
                    placeholder=t("Drop an image or generate one with a prompt"),
                    fullscreen_tooltip=t("Go fullscreen (F)"),
                    exit_fullscreen_tooltip=t("Exit fullscreen mode (F)"),
                    pan_tooltip=t("Space+drag: pan"),
                    height="86vh",
                    # Bounding boxes are drawn on it before generation.
                    blank_size=parse_resolution(default_resolution_choices[0]),
                    elem_id="canvas",
                    render=False,
                )
                """Generated and dropped images."""

                with gr.Row():
                    # Recovers the prompt of a dropped image ZPix generated.
                    # With the Ideogram schema, edits the elements of the
                    # composition on the canvas, with a tool per element type, or
                    # if there are reference images, the edits to make.
                    prompt = Prompt(
                        label=t("Prompt"),
                        placeholder=t("Describe the image..."),
                        drop_tooltip=t("Drag an image here to recover its prompt"),
                        drop_elem_id="style-fields",
                        clear_label=t("Clear the prompt"),
                        canvas=canvas,
                        subject_finder=find_subject,
                        element_tool_labels={
                            "obj_tool": {
                                "enable": t("Enable object boxes"),
                                "disable": t("Disable object boxes"),
                                "draw": t("Draw a box the size of the object"),
                            },
                            "text_tool": {
                                "enable": t("Enable text boxes"),
                                "disable": t("Disable text boxes"),
                                "draw": t("Draw a box the size of the text"),
                            },
                            "desc": t("Detailed description..."),
                            "text": t("Text to render..."),
                            "add_color": t("Add a color"),
                            "edit_color": t("Edit or remove this color"),
                            "pick_color": t("Pick a color from an image"),
                            "remove_color": t("Remove this color"),
                            "hex_color": t("Switch to hexadecimal"),
                            "rgb_color": t("Switch to RGB"),
                            "rgb_label": t("RGB"),
                            "red": t("Red"),
                            "green": t("Green"),
                            "blue": t("Blue"),
                            "edit": t("Click to edit"),
                            "delete": t("Remove this element"),
                        },
                        instruction_labels={
                            "tools": {
                                "object_add": {
                                    "enable": t("Add an object"),
                                    "disable": t("Disable tool"),
                                    "draw": t("Draw a box the size of the object"),
                                },
                                "object_modify": {
                                    "enable": t("Modify an object"),
                                    "disable": t("Disable tool"),
                                    "draw": t("Frame the object to modify"),
                                },
                                "object_remove": {
                                    "enable": t("Remove an object"),
                                    "disable": t("Disable tool"),
                                    "draw": t("Frame the object to remove"),
                                },
                                "object_move": {
                                    "enable": t("Move an object"),
                                    "disable": t("Disable tool"),
                                    "draw": t(
                                        "Frame the object and its shadow, then drag it"
                                    ),
                                },
                                "character_add": {
                                    "enable": t("Add a character"),
                                    "disable": t("Disable tool"),
                                    "draw": t("Draw a box the size of the character"),
                                },
                                "character_modify": {
                                    "enable": t("Modify a character"),
                                    "disable": t("Disable tool"),
                                    "draw": t("Frame the character to modify"),
                                },
                                "character_remove": {
                                    "enable": t("Remove a character"),
                                    "disable": t("Disable tool"),
                                    "draw": t("Frame the character to remove"),
                                },
                                "character_move": {
                                    "enable": t("Move a character"),
                                    "disable": t("Disable tool"),
                                    "draw": t(
                                        "Frame the character and its shadow, then drag it"
                                    ),
                                },
                                "text_add": {
                                    "enable": t("Add a text"),
                                    "disable": t("Disable tool"),
                                    "draw": t("Draw a box the size of the text"),
                                },
                                "text_modify": {
                                    "enable": t("Modify a text"),
                                    "disable": t("Disable tool"),
                                    "draw": t("Frame the text to modify"),
                                },
                                "text_remove": {
                                    "enable": t("Remove a text"),
                                    "disable": t("Disable tool"),
                                    "draw": t("Frame the text to remove"),
                                },
                            },
                            "desc": t("Detailed description..."),
                            "reference": t("Reference Image"),
                            "edit": t("Click to edit"),
                            "delete": t("Remove this request"),
                        },
                        elem_id="prompt",
                    )

                # Shown when the loaded model has a prompt schema. Fields as the
                # prompt, each in its block. Take the images dropped for their
                # prompt too.
                with gr.Column(
                    visible=False,
                    elem_id="style-fields",
                    elem_classes=["style-fields", "thin-scrollbar"],
                ) as style_column:
                    # No spellcheck, as in the prompt.
                    no_spellcheck = gr.InputHTMLAttributes(spellcheck=False)

                    # Each field in a column, as wide as a field at least: Gradio
                    # would merge adjacent fields into one block.
                    with gr.Row(equal_height=True):
                        with gr.Column(min_width=160):
                            aesthetics = gr.Textbox(
                                label=t("Aesthetics"),
                                html_attributes=no_spellcheck,
                            )
                        with gr.Column(min_width=160):
                            lighting = gr.Textbox(
                                label=t("Lighting"),
                                html_attributes=no_spellcheck,
                            )
                    with gr.Row(equal_height=True):
                        with gr.Column(min_width=160):
                            medium = gr.Dropdown(
                                label=t("Medium"),
                                choices=[(t(label), m) for m, label in MEDIUMS.items()],
                                value="photograph",
                                # The schema takes any medium: these are examples.
                                allow_custom_value=True,
                                elem_id="medium",
                            )
                            gr.HTML(
                                visible="hidden",
                                elem_classes="hidden",
                                js_on_load=f"""
                                    let select = document.getElementById("medium")
                                    select.title = "{t("Custom values are allowed")}"
                                """,
                            )
                        with gr.Column(scale=4, min_width=160):
                            photo_or_art = gr.Textbox(
                                label=t("Photo"),
                                html_attributes=no_spellcheck,
                            )
                    palette = Palette(
                        label=t("Color palette"),
                        elem_id="palette",
                        max_colors=MAX_COLORS,
                        add_tooltip=t("Add a color"),
                        edit_tooltip=t("Edit or remove this color"),
                        pick_tooltip=t("Pick a color from an image"),
                        remove_tooltip=t("Remove this color"),
                        hex_tooltip=t("Switch to hexadecimal"),
                        rgb_tooltip=t("Switch to RGB"),
                        rgb_label=t("RGB"),
                        red_tooltip=t("Red"),
                        green_tooltip=t("Green"),
                        blue_tooltip=t("Blue"),
                    )
                    background = gr.Textbox(
                        label=t("Background"),
                        placeholder=t("Describe the background or environment..."),
                        html_attributes=no_spellcheck,
                    )

                def store_background(
                    background: str, prompt_state: PromptState
                ) -> PromptState:
                    composition = prompt_state["ideogram"]["t2i"]["composition"]

                    return store_prompt(
                        prompt_state,
                        IDEOGRAM_T2I,
                        {"composition": {**composition, "background": background}},
                    )

                background.input(
                    store_background,
                    inputs=[background, prompt_state],
                    outputs=prompt_state,
                    trigger_mode="always_last",
                    show_progress="hidden",
                )

                # The prompt sends the composition user edits on the canvas,
                # whose background the Background field edits.
                def store_composition(
                    background: str, prompt_state: PromptState, event: CompositionEvent
                ) -> PromptState:
                    return store_prompt(
                        prompt_state,
                        IDEOGRAM_T2I,
                        {
                            "composition": {
                                **event.composition,
                                "background": background,
                            }
                        },
                    )

                prompt.composition_edit(
                    store_composition,
                    inputs=[background, prompt_state],
                    outputs=prompt_state,
                    trigger_mode="always_last",
                    show_progress="hidden",
                )

                def store_instruction(
                    prompt_state: PromptState, event: InstructionEvent
                ) -> PromptState:
                    return store_prompt(
                        prompt_state,
                        IDEOGRAM_I2I,
                        {"edit_instructions": event.instruction},
                    )

                prompt.instruction_edit(
                    store_instruction,
                    inputs=prompt_state,
                    outputs=prompt_state,
                    trigger_mode="always_last",
                    show_progress="hidden",
                )

                # Once at a time: searches made during the download don't repeat its toast.
                prompt.subject_search(
                    lambda: download_segmentation_model(t),
                    trigger_mode="once",
                    show_progress="hidden",
                )

                style_fields = [aesthetics, lighting, medium, photo_or_art, palette]
                """Style fields, in the order `style_from_fields` takes them."""

                def store_style(prompt_state: PromptState, *fields) -> PromptState:
                    return store_prompt(
                        prompt_state,
                        IDEOGRAM_T2I,
                        {"style": style_from_fields(*fields)},
                    )

                gr.on(
                    [field.input for field in style_fields],
                    store_style,
                    inputs=[prompt_state, *style_fields],
                    outputs=prompt_state,
                    trigger_mode="always_last",
                    show_progress="hidden",
                )

                # Fields `_fields_from_caption` fills, but the prompt.
                caption_field_outputs = [
                    *style_fields,
                    background,
                    prompt_state,
                ]

                # Placeholders give an example of the medium.
                medium.change(
                    lambda m: show_rand_example(m, t),
                    inputs=medium,
                    outputs=[aesthetics, lighting, photo_or_art],
                    show_progress="hidden",
                )

                # Hidden in place of inpainting settings when a lasso is drawn.
                with gr.Column(elem_id="ref-images-column") as ref_images_column:
                    with gr.Row():
                        reference_images = gr.MultimodalTextbox(
                            label=get_ref_images_label(image_pipe, t),
                            sources=["upload"],
                            file_count=get_ref_images_file_count(image_pipe),
                            file_types=["image"],
                            max_plain_text_length=0,
                            submit_btn=False,
                            elem_id="reference-images",
                        )
                        gr.HTML(
                            visible="hidden",
                            elem_classes="hidden",
                            js_on_load=f"""
                                let zone = document.getElementById("reference-images")
                                zone.title = "{t("Drag an image here to add it as a reference")}"
                            """,
                        )

                    with gr.Row() as ref_image_strength_row:
                        ref_image_strength = gr.Slider(
                            label=t("Reference Strength"),
                            minimum=0.1,
                            maximum=0.9,
                            step=0.1,
                            value=0.5,
                        )

                # On reference images change: show the reference strength row if
                # the loaded model uses it, and update the reference images block.
                reference_images.change(
                    lambda image_model, ref_images: (
                        show_ref_image_strength(image_pipe, ref_images),
                        update_ref_images(image_model, image_pipe, ref_images, t),
                    ),
                    inputs=[model, reference_images],
                    outputs=[ref_image_strength_row, reference_images],
                    show_progress="hidden",
                )

                # Switch between the multi-field and raw representations of
                # the prompt, serializing or deserializing the caption.
                prompt.repr_toggle(
                    partial(toggle_prompt_repr, t, image_pipe),
                    inputs=[
                        model,
                        show_raw_repr,
                        prompt,
                        reference_images,
                        free_lasso,
                        prompt_slot,
                        prompt_state,
                    ],
                    outputs=[
                        show_raw_repr,
                        prompt,
                        style_column,
                        *caption_field_outputs,
                        prompt_slot,
                        already_reported,
                    ],
                    show_progress="hidden",
                ).then(
                    # Medium can't fire its change while hidden with the fields.
                    lambda m: show_rand_example(m, t),
                    inputs=medium,
                    outputs=[aesthetics, lighting, photo_or_art],
                    show_progress="hidden",
                )

                prompt.clear(
                    clear_prompt,
                    inputs=[
                        model,
                        show_raw_repr,
                        prompt,
                        trigger_words,
                        prompt_slot,
                        prompt_state,
                    ],
                    outputs=[prompt, *caption_field_outputs],
                    show_progress="hidden",
                )

                prompt.change(
                    partial(last_accepted_prompt, image_pipe),
                    inputs=[model, prompt, reference_images, free_lasso],
                    outputs=last_prompt,
                    trigger_mode="always_last",
                    show_progress="hidden",
                )

                prompt.palette_closed(
                    lambda: gr.Warning(t("Palette closed automatically."), duration=2),
                    show_progress="hidden",
                )

                # Check the caption user types, pastes or drops, and fill the
                # fields from it in the multi-field representation.
                prompt.input(
                    partial(check_prompt_input, t, image_pipe),
                    inputs=[
                        model,
                        show_raw_repr,
                        prompt,
                        reference_images,
                        free_lasso,
                        prompt_state,
                        already_reported,
                        last_prompt,
                    ],
                    outputs=[prompt, *caption_field_outputs, already_reported],
                    trigger_mode="always_last",
                    show_progress="hidden",
                )

                # Reference images and inpainting switch to the image-to-image prompt.
                # If structured, it is an instruction, which inpainting doesn't take:
                # a region then has a raw prompt of its own.
                gr.on(
                    [reference_images.change, free_lasso.drawn, free_lasso.cleared],
                    partial(show_prompt_repr, t, image_pipe),
                    inputs=[
                        model,
                        show_raw_repr,
                        prompt,
                        reference_images,
                        free_lasso,
                        prompt_slot,
                        prompt_state,
                        raw_prompt,
                    ],
                    outputs=[
                        show_raw_repr,
                        prompt,
                        style_column,
                        prompt_slot,
                        prompt_state,
                        raw_prompt,
                    ],
                    trigger_mode="always_last",
                    show_progress="hidden",
                ).then(
                    # Medium can't fire its change while hidden with the fields.
                    lambda m: show_rand_example(m, t),
                    inputs=medium,
                    outputs=[aesthetics, lighting, photo_or_art],
                    show_progress="hidden",
                )

                # Shown in place of reference images when a lasso is drawn.
                with gr.Row(elem_classes=["hidden"]) as inpaint_settings_row:
                    inpaint_steps = gr.Slider(
                        scale=3,
                        label=t("Inpainting Strength"),
                        minimum=1,
                        maximum=initial_model.default.steps,
                        step=1,
                        value=get_inpaint_steps(
                            get_inpaint_strength_ratio(image_pipe),
                            initial_model.default.steps,
                        ),
                    )
                    high_res_fix_factor = gr.Dropdown(
                        scale=1,
                        label=t("High-Res Fix"),
                        choices=[
                            (t("None"), 0),
                            *(
                                (f"{factor:g}x", factor)
                                for factor in HIGH_RES_FIX_FACTORS
                            ),
                        ],
                        value=0,
                    )

                with gr.Row():
                    aspect_ratio = gr.Dropdown(
                        value=default_aspect_ratio,
                        choices=aspect_ratio_choices,
                        container=False,
                        elem_id="aspect-ratio",
                    )
                    gr.HTML(
                        visible="hidden",
                        js_on_load=f"""
                            let select = document.getElementById("aspect-ratio")
                            select.title = "{t("Aspect Ratio")}"
                        """,
                    )
                    resolution = gr.Dropdown(
                        value=default_resolution_choices[0],
                        choices=default_resolution_choices,
                        container=False,
                        elem_id="resolution",
                    )
                    gr.HTML(
                        visible="hidden",
                        js_on_load=f"""
                            let select = document.getElementById("resolution")
                            select.title = "{t("Resolution")}"
                        """,
                    )
                    generate_btn = gr.Button(
                        t("Generate Image"),
                        variant="primary",
                    )

                # Start visible so Gradio mounts and lays out the slider at
                # load time, then gets collapsed on app load (see app.load
                # below). Otherwise the slider, first mounted while hidden,
                # stays invisible the first time the row is revealed.
                with gr.Row() as lora_row:
                    lora_strength = gr.Slider(
                        scale=2,
                        label=t("LoRA Strength"),
                        minimum=-2.5,
                        maximum=2.5,
                        step=0.1,
                        value=1.0,
                    )
                    lora_strength.change(
                        lambda strength: set_lora_strength(
                            strength, image_pipe.instance
                        ),
                        inputs=lora_strength,
                    )
                    unload_lora_btn = gr.Button(t("Unload LoRA"))

                    # On "Unload LoRA" button click:
                    # - lock image model dropdown,
                    # - unload LoRA model,
                    # - release image model dropdown, unless it's owned,
                    # - remove trigger word from prompts,
                    # - empty trigger words history,
                    # - make LoRA row invisible,
                    # - forget name of loaded LoRA.
                    unload_lora_btn.click(
                        lambda: gr.update(interactive=False),
                        outputs=model_select,
                    ).then(
                        lambda: unload_lora(image_pipe),
                    ).then(
                        lambda: gr.update(interactive=not BlockingTask.is_running),
                        outputs=model_select,
                    ).then(
                        remove_trigger_word,
                        inputs=[trigger_words, prompt, prompt_state, prompt_slot],
                        outputs=[trigger_words, prompt, prompt_state],
                    ).then(
                        lambda: gr.update(visible=False),
                        outputs=lora_row,
                    ).then(
                        lambda: None,
                        outputs=lora_name,
                    )

                # When the LoRA button is clicked:
                # - lock image model dropdown,
                # - prompt for a LoRA file,
                # - validate the selection.
                lora_swap_validated = (
                    swap_lora_btn.click(
                        lambda: gr.update(interactive=False),
                        outputs=model_select,
                    )
                    .then(
                        lambda: select_lora_file(t),
                        outputs=lora_path,
                    )
                    .then(
                        lambda p: validate_lora_swap(p, t),
                        inputs=lora_path,
                    )
                )

                # If the LoRA selection was validated, shift trigger words
                # history, unload any LoRA model then load selected LoRA model.
                lora_swapped = lora_swap_validated.success(
                    lambda p, tw, m: [tw[1], swap_lora(p, m, t, image_pipe)],
                    inputs=[lora_path, trigger_words, model],
                    outputs=trigger_words,
                )

                # On LoRA swap success:
                # - release image model dropdown, unless it's owned,
                # - update trigger word in prompts,
                # - make LoRA row visible,
                # - remember name of loaded LoRA.
                lora_swapped.success(
                    lambda: gr.update(interactive=not BlockingTask.is_running),
                    outputs=model_select,
                ).then(
                    update_trigger_word,
                    inputs=[trigger_words, prompt, prompt_state, prompt_slot],
                    outputs=[prompt, prompt_state],
                ).then(
                    lambda: gr.update(visible=True),
                    outputs=lora_row,
                ).then(
                    extract_lora_name,
                    inputs=lora_path,
                    outputs=lora_name,
                ).then(
                    lambda: gr.Info(t("LoRA loaded"), duration=2),
                )

                # On cancelled/invalid LoRA selection:
                # - release image model dropdown, unless it's owned,
                # - forget selected path.
                lora_swap_validated.failure(
                    lambda: gr.update(interactive=not BlockingTask.is_running),
                    outputs=model_select,
                ).then(
                    lambda: None,
                    outputs=lora_path,
                )

                # On failed LoRA swap:
                # - unload any LoRA model,
                # - remove trigger word from prompts,
                # - empty trigger words history,
                # - release image model dropdown, unless it's owned,
                # - make LoRA row invisible,
                # - forget path and name of loaded LoRA.
                lora_swapped.failure(
                    lambda: unload_lora(image_pipe),
                ).then(
                    remove_trigger_word,
                    inputs=[trigger_words, prompt, prompt_state, prompt_slot],
                    outputs=[trigger_words, prompt, prompt_state],
                ).then(
                    lambda: gr.update(interactive=not BlockingTask.is_running),
                    outputs=model_select,
                ).then(
                    lambda: gr.update(visible=False),
                    outputs=lora_row,
                ).then(
                    lambda: None,
                    outputs=lora_path,
                ).then(
                    lambda: None,
                    outputs=lora_name,
                )

                with gr.Row(visible=False) as adv_params_row:
                    with gr.Column(min_width=160):
                        cfg = gr.Slider(
                            label=t("CFG"),
                            minimum=0.0,
                            maximum=30.0,
                            value=initial_model.default.cfg,
                            step=0.1,
                        )
                    with gr.Column(min_width=160):
                        steps = gr.Slider(
                            label=t("Steps"),
                            minimum=1,
                            maximum=50,
                            value=initial_model.default.steps,
                            step=1,
                        )
                        steps.change(
                            lambda steps: sync_inpaint_steps(image_pipe, steps),
                            inputs=steps,
                            outputs=inpaint_steps,
                            show_progress="hidden",
                        )

                show_adv_params_state = gr.State(value=False)

                def toggle_row(visibility):
                    visibility = not visibility
                    return visibility, gr.update(visible=visibility)

                show_adv_params_btn.click(
                    toggle_row,
                    inputs=show_adv_params_state,
                    outputs=[show_adv_params_state, adv_params_row],
                )

                with gr.Row(visible=False) as seed_row:
                    seed = gr.Number(label=t("Seed"), value=42, precision=0)
                    random_seed = gr.Checkbox(label=t("Random"), value=True)

                show_seed_state = gr.State(value=False)

                show_seed_btn.click(
                    toggle_row,
                    inputs=show_seed_state,
                    outputs=[show_seed_state, seed_row],
                )

                def validate_model_swap():
                    """Validate that a model swap can start, blocking otherwise.

                    Raises:
                        gr.Error: If a blocking task (e.g. a LoRA load) is running.
                    """
                    if BlockingTask.is_running:
                        raise gr.Error(str(BlockingTask.message), duration=6)

                # When a new image model is selected, validate the swap.
                model_swap_validated = model_select.change(
                    validate_model_swap,
                    show_progress="hidden",
                )

                # On rejected model swap, resync the dropdown with the model
                # actually loaded, otherwise it keeps showing the rejected one.
                model_swap_validated.failure(
                    lambda loaded_model: gr.update(value=loaded_model.id),
                    inputs=model,
                    outputs=model_select,
                    show_progress="hidden",
                )

                # If the swap was validated:
                # - lock model dropdown,
                # - unload LoRA model,
                # - remove trigger word from prompts,
                # - empty trigger words history,
                # - make LoRA row invisible,
                # - forget name of loaded LoRA,
                # - download selected model...
                model_download = (
                    model_swap_validated.success(
                        lambda: gr.update(interactive=False),
                        outputs=model_select,
                        show_progress="hidden",
                    )
                    .then(lambda: unload_lora(image_pipe))
                    .then(
                        remove_trigger_word,
                        inputs=[trigger_words, prompt, prompt_state, prompt_slot],
                        outputs=[trigger_words, prompt, prompt_state],
                        show_progress="hidden",
                    )
                    .then(
                        lambda: gr.update(visible=False),
                        outputs=lora_row,
                    )
                    .then(
                        lambda: None,
                        outputs=lora_name,
                    )
                    .then(
                        lambda: gr.update(value=t("Downloading...")),
                        outputs=model_status,
                        show_progress="hidden",
                    )
                    .then(
                        lambda model_id: fetch_model(find_model(model_id, models), t),
                        inputs=model_select,
                    )
                )

                # On model download success: load model...
                model_load = model_download.success(
                    lambda: gr.update(
                        value=f"""
                            <span class='text'>{t("Loading")}</span>
                            <span class='pac-loader'/>
                        """
                    ),
                    outputs=model_status,
                    show_progress="hidden",
                ).then(
                    lambda model_id: image_pipe.swap(find_model(model_id, models), t),
                    inputs=model_select,
                    outputs=model,
                    show_progress="hidden",
                )

                # On failed model download or load:
                # - reselect initial model,
                # - release model dropdown.
                for model_phase in (model_download, model_load):
                    model_phase.failure(
                        lambda: gr.Info(f"{t('Fallback to')} {initial_model.name}.")
                    ).then(
                        lambda: gr.update(
                            value=initial_model.id,  # This triggers a change.
                            interactive=True,
                        ),
                        outputs=model_select,
                    )

                # On model load success:
                # - update reference images block and strength row according to model,
                # - update other settings according to model,
                # - release model dropdown.
                model_load.success(
                    lambda image_model, ref_images: (
                        update_ref_images(image_model, image_pipe, ref_images, t),
                        show_ref_image_strength(image_pipe, ref_images),
                        gr.update(value=image_model.default.steps),
                        gr.update(value=image_model.default.cfg),
                        sync_inpaint_steps(image_pipe, image_model.default.steps),
                    ),
                    inputs=[model, reference_images],
                    outputs=[
                        reference_images,
                        ref_image_strength_row,
                        steps,
                        cfg,
                        inpaint_steps,
                    ],
                    show_progress="hidden",
                ).then(
                    lambda: gr.update(interactive=True),
                    outputs=model_select,
                    show_progress="hidden",
                ).then(
                    lambda: gr.update(value=t("Model loaded")),
                    outputs=model_status,
                    show_progress="hidden",
                )

                # On model load success, fit prompt to model.
                model_load.success(
                    partial(show_prompt_repr, t, image_pipe),
                    inputs=[
                        model,
                        show_raw_repr,
                        prompt,
                        reference_images,
                        free_lasso,
                        prompt_slot,
                        prompt_state,
                        raw_prompt,
                    ],
                    outputs=[
                        show_raw_repr,
                        prompt,
                        style_column,
                        prompt_slot,
                        prompt_state,
                        raw_prompt,
                    ],
                    show_progress="hidden",
                )

                # Hidden until a model with prompt schema loads: draw a new
                # example each time, showing the range of the fields.
                model_load.success(
                    lambda m: show_rand_example(m, t),
                    inputs=medium,
                    outputs=[aesthetics, lighting, photo_or_art],
                    show_progress="hidden",
                )

                example_prompts = get_example_prompts(
                    app_dir / "data" / "example_prompts.json"
                )

                with gr.Column() as examples_column:
                    # TODO: before adding Ideogram examples, have a click call
                    # `reuse_prompt`: this one resets the prompt to its initial
                    # props, and doesn't fill the fields from a caption.
                    examples = gr.Examples(
                        examples=example_prompts["no_schema"],
                        inputs=prompt,
                        label=t("Example Prompts"),
                        elem_id="example-prompts",
                    )

                # On model load success, show the example prompts for its schema.
                model_load.success(
                    lambda m: show_example_prompts(m, example_prompts),
                    inputs=model,
                    outputs=examples.dataset,
                    show_progress="hidden",
                )

                reuse_prompt_btn = gr.Button(value=t("Reuse"))

                with gr.Row():
                    used_prompt = gr.Textbox(
                        visible="hidden",
                        label=t("Displayed Image Prompt"),
                        max_lines=6,
                        buttons=["copy", reuse_prompt_btn],
                        interactive=False,
                        elem_id="used-prompt",
                        elem_classes=["thin-scrollbar"],
                    )

                reuse_prompt_btn.click(
                    partial(reuse_prompt, t, image_pipe),
                    inputs=[
                        model,
                        show_raw_repr,
                        used_prompt,
                        reference_images,
                        free_lasso,
                        prompt_state,
                    ],
                    outputs=[prompt, *caption_field_outputs, already_reported],
                    show_progress="hidden",
                )

            with gr.Column(scale=2):
                # Created before the prompt, which hosts a tool on it.
                for tool in select_tools:
                    tool.render()
                canvas.render()

                # Show inpainting settings in place of reference images, and
                # hide aspect ratio and resolution, while model inpaints a
                # drawn lasso: inpainting ignores them.
                inpaint_settings = [
                    ref_images_column,
                    inpaint_settings_row,
                    aspect_ratio,
                    resolution,
                ]
                free_lasso.drawn(
                    lambda: sync_ui_to_inpainting_mode(image_pipe, lasso_drawn=True),
                    outputs=inpaint_settings,
                    show_progress="hidden",
                )
                free_lasso.cleared(
                    lambda: sync_ui_to_inpainting_mode(image_pipe, lasso_drawn=False),
                    outputs=inpaint_settings,
                    show_progress="hidden",
                )

                # On model load success, allow selecting only if model inpaints.
                # Selection is kept, but ignored by models that don't inpaint.
                model_load.success(
                    lambda points: (
                        *[
                            gr.update(interactive=image_pipe.supports_mask_image())
                            for _ in select_tools
                        ],
                        *sync_ui_to_inpainting_mode(
                            image_pipe, lasso_drawn=bool(points)
                        ),
                    ),
                    inputs=free_lasso,
                    outputs=[*select_tools, *inpaint_settings],
                    show_progress="hidden",
                )

                canvas.change(
                    sync_used_prompt,
                    inputs=canvas,
                    outputs=used_prompt,
                    show_progress="hidden",
                )

                with gr.Row():
                    discard_image_btn = gr.Button(
                        t("Discard Image"),
                        visible="hidden",
                        elem_id="discard-image-btn",
                    )

                    discard_image_btn.click(
                        partial(discard_image, output_dir, t),
                        inputs=canvas,
                        outputs=canvas,
                        show_progress="hidden",
                    )

                    # Once canvas is empty, show example prompts and clear lasso:
                    # see `free_lasso.cleared`.
                    canvas.empty(
                        lambda: (
                            gr.update(visible=False),
                            gr.update(visible=True),
                            None,
                        ),
                        outputs=[discard_image_btn, examples_column, free_lasso],
                        show_progress="hidden",
                    )
                    # Once canvas is filled, hide example prompts.
                    canvas.filled(
                        lambda: (gr.update(visible=True), gr.update(visible=False)),
                        outputs=[discard_image_btn, examples_column],
                        show_progress="hidden",
                    )

                    open_output_folder_btn = gr.Button(
                        t("Open Output Folder"),
                        variant="primary",
                        elem_id="open-output-folder-btn",
                    )
                    gr.HTML(
                        visible="hidden",
                        js_on_load=f"""
                            const btn = document.getElementById("open-output-folder-btn")
                            btn.title = "{t("of generated images")}"
                        """,
                    )

                    def create_open_output_dir():
                        output_dir.mkdir(parents=True, exist_ok=True)
                        open_with_default_app(output_dir)

                    open_output_folder_btn.click(create_open_output_dir)

        with gr.Row():
            # Add a credits link to footer, after Gradio credit.
            gr.HTML(
                visible="hidden",
                js_on_load=f"""
                    document.querySelector("footer").insertAdjacentHTML(
                        "beforeend",
                        `<a
                            href="{get_metadata("HOME_URL")}#credits"
                            target="_blank"
                        >
                            {t("See all credits")}
                        </a>`
                    )
                """,
            )

        with (
            gr.Row(
                visible=not tou.accepted(),
                elem_id="tou-row",
            ) as tou_row,
            gr.Column(elem_id="tou-card"),
        ):
            gr.Markdown(f"### {t('Terms of Use')}")
            gr.Markdown(t(get_metadata("TERMS_OF_USE")))
            agree_tou_btn = gr.Button(
                t("I am an adult and I accept these terms"),
                variant="primary",
            )

            agree_tou_btn.click(tou.accept).then(
                lambda: (gr.update(visible=False), gr.update(elem_classes=[])),
                outputs=[tou_row, ui_row],
            )

        def update_resolution_choices(_aspect_ratio):
            resolution_choices = resolutions_by_aspect.get(
                _aspect_ratio, default_resolution_choices
            )
            return gr.update(value=resolution_choices[0], choices=resolution_choices)

        aspect_ratio.change(
            update_resolution_choices,
            inputs=aspect_ratio,
            outputs=resolution,
            show_progress="hidden",
        )

        fitted_ref = gr.State(value=None)
        """Path of the reference image the aspect ratio was last fitted to."""

        # Only sets the aspect ratio, whose change then sets the resolution.
        reference_images.change(
            partial(fit_aspect_to_first_ref, t),
            inputs=[reference_images, fitted_ref, aspect_ratio],
            outputs=[aspect_ratio, fitted_ref],
            show_progress="hidden",
        )

        # Blank document of the canvas as the image to generate.
        resolution.change(
            lambda r: gr.update(blank_size=parse_resolution(r)),
            inputs=resolution,
            outputs=canvas,
            show_progress="hidden",
        )

        def validate_generation(
            image_model, show_raw_repr, prompt_value, ref_images, lasso
        ):
            """Validate that generation can start, blocking otherwise.

            Raises:
                gr.Error: If a blocking task (e.g. a model load) is running,
                    or if the raw prompt is a broken caption, or one of the
                    wrong kind.
            """
            if BlockingTask.is_running:
                raise gr.Error(str(BlockingTask.message), duration=6)

            validate_raw_prompt(image_model, show_raw_repr, prompt_value, t)
            validate_raw_prompt_kind(
                t,
                image_pipe,
                image_model,
                show_raw_repr,
                prompt_value,
                ref_images,
                lasso,
            )

        sent_prompt = gr.State(value="")
        """Prompt sent to the model, as `assemble_prompt` assembles it."""

        # On "Generate Image" button click: validate generation, then assemble
        # prompt before UI is locked, so that a failure doesn't leave it locked.
        generation_validated = generate_btn.click(
            validate_generation,
            inputs=[model, show_raw_repr, prompt, reference_images, free_lasso],
        ).success(
            partial(assemble_prompt, t, image_pipe),
            inputs=[
                model,
                show_raw_repr,
                prompt,
                reference_images,
                free_lasso,
                prompt_state,
            ],
            outputs=sent_prompt,
        )

        # If generation was validated:
        # - lock model dropdown,
        # - hide "Used Prompt" a.k.a "Displayed Image Prompt" block,
        # - hide "Discard Image" button,
        # - lock canvas, so generated image doesn't override drops meanwhile.
        ui_setup_for_generation = generation_validated.success(
            lambda: (
                gr.update(interactive=False),
                gr.update(visible=False),
                gr.update(visible=False),
                gr.update(interactive=False),
            ),
            outputs=[model_select, used_prompt, discard_image_btn, canvas],
        )

        # Once UI is setup: generate image.
        generation = ui_setup_for_generation.success(
            partial(generate, image_pipe, output_dir, t),
            inputs=[
                model,
                sent_prompt,
                reference_images,
                ref_image_strength,
                resolution,
                seed,
                random_seed,
                steps,
                cfg,
                canvas,
                lora_name,
                trigger_words,
                free_lasso,
                inpaint_steps,
                high_res_fix_factor,
            ],
            outputs=[canvas, seed],
            show_progress_on=canvas,
        )

        # On generation success (canvas displays generated image and syncs used
        # prompt): release model dropdown.
        generation.success(
            lambda: gr.update(interactive=True),
            outputs=model_select,
        )

        # On failed generation: release the model dropdown, unless another
        # blocking task (e.g. a model download) is still running and "owns" it.
        generation.failure(
            lambda: gr.update(interactive=not BlockingTask.is_running),
            outputs=model_select,
        )

        # Once generation is over: release canvas and "Discard Image" button.
        generation.then(
            lambda c: (gr.update(interactive=True), gr.update(visible=not c.is_empty)),
            inputs=canvas,
            outputs=[canvas, discard_image_btn],
            show_progress="hidden",
        )

        app.load(lambda: ImagePipeline.warn_if_not_optimizable(t))

        app.load(
            lambda: check_for_updates(
                get_metadata("VERSION"),
                get_metadata("VERSION_URL"),
                f"{get_metadata('HOME_URL')}/releases",
                t,
            )
        )

        # Collapse the LoRA settings row, which starts visible only so its
        # slider mounts and lays out at load time (see lora_row above).
        app.load(lambda: gr.update(visible=False), outputs=lora_row)

        # Same for the reference image strength slider, which stays collapsed
        # until a reference image is added (see reference_images.change above).
        app.load(lambda: gr.update(visible=False), outputs=ref_image_strength_row)

        # Not required on Windows where launcher kills server on WebView close.
        if args.in_browser:
            app.unload(lambda: close_server(app))

    try:
        app.launch(
            server_port=int(get_metadata("HTTP_PORT")),
            inbrowser=args.in_browser,
            favicon_path=assets_dir / "favicon_180.png",
            theme=get_theme(),
            footer_links=["gradio"],  # Credit
            css_paths=[
                app_dir / "source" / "css" / "pac-loader.css",
                app_dir / "source" / "css" / "app.css",
            ],
            js=(app_dir / "source" / "app.js").read_text(),
            allowed_paths=[output_dir],
        )
    except OSError as os_error:
        # Don't blame a busy port unless Gradio says so.
        if "empty port" not in str(os_error):
            raise

        raise BusyPortError(
            "Looks like ZPix is already running."
            " Please close all instances then run it again."
        ) from os_error
