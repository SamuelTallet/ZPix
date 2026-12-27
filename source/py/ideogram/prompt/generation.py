"""Ideogram 4.6 prompt at generation."""

from collections.abc import Callable

import gradio as gr

from source.py.ideogram.prompt.caption import (
    build_caption,
    build_instruction_caption,
    caption_syntax_error,
    is_instruction_caption,
    load_caption,
)
from source.py.ideogram.prompt.reported_issues import ReportedIssues
from source.py.ideogram.prompt.schema_check import (
    check_caption,
    check_instruction_caption,
)
from source.py.image_model import ImageModel
from source.py.image_pipe import ImagePipeline
from source.py.prompt_modes import PromptState, is_image_to_image


def shows_multi_field_repr(model: ImageModel, show_raw_repr: bool) -> bool:
    """Does the prompt show its value as fields?"""
    return model.prompt_schema is not None and not show_raw_repr


def edits_ref_images(
    image_pipe: ImagePipeline,
    model: ImageModel,
    ref_images: dict | None,
    lasso: list[list[tuple[int, int]]] | None,
) -> bool:
    """Is the structured prompt an instruction caption, which describes an edit
    of reference images? Inpainting ignores them, so it takes a caption.

    Args:
        image_pipe: Image pipeline holding the loaded model.
        model: Loaded image model.
        ref_images: Multimodal dictionary possibly containing files.
        lasso: Lasso drawn around region to inpaint, if any.
    """
    return model.prompt_schema is not None and is_image_to_image(
        image_pipe, model, ref_images, lasso
    )


def suits_mode(caption: dict | None, edits_refs: bool) -> bool:
    """Is the caption of the kind the model expects: an instruction one to edit
    reference images, else one of an image? Plain text, i.e. None, suits both."""
    return caption is None or is_instruction_caption(caption) == edits_refs


def other_mode_message(edits_refs: bool, t: Callable[[str], str]) -> str:
    """Tell user how to use a prompt of the other mode."""
    if edits_refs:
        return t("Remove the reference images to use this prompt.")

    return t("Add a reference image to use this prompt.")


def assemble_prompt(
    t: Callable[[str], str],
    image_pipe: ImagePipeline,
    model: ImageModel,
    show_raw_repr: bool,
    prompt_value: str,
    ref_images: dict | None,
    lasso: list[list[tuple[int, int]]] | None,
    prompt_state: PromptState,
) -> str:
    """Assemble the prompt sent to the model.

    Args:
        t: Translation function.
        image_pipe, model, ref_images, lasso: See `edits_ref_images`.
        show_raw_repr: Does the prompt show its value raw?
        prompt_value: Value of the prompt: a description, a high-level
            instruction, or a raw caption.
        prompt_state: Prompts by schema, then mode, for what goes with the value.

    Returns:
        A caption of the fields, or of the valid parts of a raw caption, in
        the schema key order. The prompt value otherwise.
    """
    if model.prompt_schema is None:
        return prompt_value

    if show_raw_repr:
        caption = load_caption(prompt_value)

        if caption is None:
            return prompt_value

        # Its issues were reported as user typed or reused it.
        issues = ReportedIssues(t)

        # Of the kind model expects: see `validate_raw_prompt_kind`.
        if is_instruction_caption(caption):
            return build_instruction_caption(
                *check_instruction_caption(caption, issues)
            )

        return build_caption(*check_caption(caption, issues))

    if edits_ref_images(image_pipe, model, ref_images, lasso):
        instruction = prompt_state["ideogram"]["i2i"]["edit_instructions"]
        return build_instruction_caption(prompt_value.strip(), instruction)

    content = prompt_state["ideogram"]["t2i"]

    return build_caption(prompt_value.strip(), content["style"], content["composition"])


def validate_raw_prompt(
    model: ImageModel, show_raw_repr: bool, text: str, t: Callable[[str], str]
) -> None:
    """Validate that a raw caption can be sent, its syntax being final.

    Raises:
        gr.Error: If the raw prompt starts as a caption but isn't valid JSON.
    """
    if model.prompt_schema is None or not show_raw_repr:
        return

    if error := caption_syntax_error(text):
        raise gr.Error(
            t("The raw prompt isn't valid JSON: {error}.").format(error=error),
            duration=None,
        )


def validate_raw_prompt_kind(
    t: Callable[[str], str],
    image_pipe: ImagePipeline,
    model: ImageModel,
    show_raw_repr: bool,
    text: str,
    ref_images: dict | None,
    lasso: list[list[tuple[int, int]]] | None,
) -> None:
    """Validate that a raw caption is of the kind the model expects: an
    instruction one with reference images, else one of an image. Plain text
    suits both.

    Args:
        t: Translation function.
        image_pipe, model, ref_images, lasso: See `edits_ref_images`.
        show_raw_repr: Does the prompt show its value raw?
        text: Value of the prompt.

    Raises:
        gr.Error: If the raw caption is of the other kind.
    """
    if model.prompt_schema is None or not show_raw_repr:
        return

    edits_refs = edits_ref_images(image_pipe, model, ref_images, lasso)

    if not suits_mode(load_caption(text), edits_refs):
        raise gr.Error(other_mode_message(edits_refs, t), duration=None)
