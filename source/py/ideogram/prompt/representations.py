"""Ideogram 4.6 prompt in the UI: its multi-field and raw representations."""

from collections.abc import Callable
from typing import TypedDict

import gradio as gr
from gradio_prompt import Composition, Instruction, Prompt

from source.py.ideogram.prompt.caption import (
    build_caption,
    build_instruction_caption,
    is_instruction_caption,
    load_caption,
)
from source.py.ideogram.prompt.generation import (
    edits_ref_images,
    other_mode_message,
    shows_multi_field_repr,
    suits_mode,
    validate_raw_prompt,
)
from source.py.ideogram.prompt.reported_issues import ReportedIssues
from source.py.ideogram.prompt.schema import EMPTY_COMPOSITION, EMPTY_INSTRUCTION
from source.py.ideogram.prompt.schema_check import (
    check_caption,
    check_instruction_caption,
    split_caption,
)
from source.py.ideogram.prompt.style_fields import fields_from_style, style_from_fields
from source.py.image_model import ImageModel
from source.py.image_pipe import ImagePipeline
from source.py.prompt_modes import (
    IDEOGRAM_I2I,
    IDEOGRAM_INPAINT,
    IDEOGRAM_T2I,
    PromptContent,
    PromptSlot,
    PromptState,
    get_plain_placeholder,
    get_prompt_slot,
    store_prompt,
)
from source.py.ref_images import has_ref_images
from source.py.regional_edits import inpaints

SKIP_IMAGE_FIELDS = (gr.skip(),) * (len(fields_from_style({})) + 1)
"""Skip of the fields describing an image: style and background."""


SKIP_CAPTION_FIELDS = (*SKIP_IMAGE_FIELDS, gr.skip())
"""Skip of every field `_fields_from_caption` fills, but the prompt."""


class PromptProps(TypedDict, total=False):
    """Props of the prompt to update, what it lacks being kept."""

    value: str
    composition: Composition
    instruction: Instruction
    reference_image: str | None


def _fields_from_caption(
    text: str, prompt_state: PromptState, issues: ReportedIssues
) -> tuple:
    """Deserialize a caption, possibly an instruction one, into the prompt and
    the fields. The fields this kind of caption lacks are kept, hidden, for the
    other kind.

    Args:
        text: Caption, or a plain text description.
        prompt_state: Prompts by schema, then mode.
        issues: Where to report the issues of the caption.

    Returns:
        Tuple of (`PromptProps`: the description or high-level instruction, and
        the composition or instruction it shows, `fields_from_style` of style,
        background of the composition, prompt state holding this content).
    """
    caption = load_caption(text)

    if caption is not None and is_instruction_caption(caption):
        value, instruction = check_instruction_caption(caption, issues)
        content = PromptContent(prompt=value, edit_instructions=instruction)

        return (
            PromptProps(value=value, instruction=instruction),
            *SKIP_IMAGE_FIELDS,
            store_prompt(prompt_state, IDEOGRAM_I2I, content),
        )

    value, style, composition = split_caption(text, issues)
    style_fields = fields_from_style(style)
    content = PromptContent(
        prompt=value,
        # As the fields show it, e.g. with the medium the caption lacks.
        style=style_from_fields(*style_fields),
        composition=composition,
    )

    return (
        PromptProps(value=value, composition=composition),
        *style_fields,
        composition["background"],
        store_prompt(prompt_state, IDEOGRAM_T2I, content),
    )


def _check_raw_caption(caption: dict, issues: ReportedIssues) -> None:
    """Check a caption shown raw, of either kind."""
    if is_instruction_caption(caption):
        check_instruction_caption(caption, issues)
    else:
        check_caption(caption, issues)


def last_accepted_prompt(
    image_pipe: ImagePipeline,
    model: ImageModel,
    text: str,
    ref_images: dict | None,
    lasso: list[list[tuple[int, int]]] | None,
) -> str | dict:
    """Get the prompt to put back if the next one is refused: this one, or a skip
    if it is itself to be refused, as `check_prompt_input` does."""
    edits_refs = edits_ref_images(image_pipe, model, ref_images, lasso)

    return text if suits_mode(load_caption(text), edits_refs) else gr.skip()


def check_prompt_input(
    t: Callable[[str], str],
    image_pipe: ImagePipeline,
    model: ImageModel,
    show_raw_repr: bool,
    text: str,
    ref_images: dict | None,
    lasso: list[list[tuple[int, int]]] | None,
    prompt_state: PromptState,
    already_reported: list[str],
    last_prompt: str,
) -> tuple | dict:
    """Check the prompt as user types, pastes or drops it, ignoring syntax errors
    as user may be typing. In the multi-field representation, fill the fields
    from a caption.

    Args:
        t: Translation function.
        image_pipe, model, ref_images, lasso: See `edits_ref_images`.
        show_raw_repr: Does the prompt show its value raw?
        text: Value of the prompt.
        prompt_state: Prompts by schema, then mode.
        already_reported: Issues already reported, not to report them again.
        last_prompt: Prompt to put back if a caption of the other mode is refused.
            It isn't if user edits one left from before they switched.

    Returns:
        Tuple of (`_fields_from_caption` of text, or last prompt and skips, or
        skips, reported issues), or a skip of every field.
    """
    caption = load_caption(text) if model.prompt_schema else None

    if caption is None:
        return gr.skip()

    edits_refs = edits_ref_images(image_pipe, model, ref_images, lasso)

    if not suits_mode(caption, edits_refs) and suits_mode(
        load_caption(last_prompt), edits_refs
    ):
        gr.Warning(other_mode_message(edits_refs, t), duration=8)
        return last_prompt, *SKIP_CAPTION_FIELDS, gr.skip()

    issues = ReportedIssues(t)

    if show_raw_repr:
        _check_raw_caption(caption, issues)
        fields = (gr.skip(), *SKIP_CAPTION_FIELDS)
    else:
        props, *fields = _fields_from_caption(text, prompt_state, issues)
        fields = (Prompt(**props), *fields)

    issues.warn(
        [message for message in issues.messages if message not in already_reported]
    )

    return *fields, issues.messages


def reuse_prompt(
    t: Callable[[str], str],
    image_pipe: ImagePipeline,
    model: ImageModel,
    show_raw_repr: bool,
    text: str,
    ref_images: dict | None,
    lasso: list[list[tuple[int, int]]] | None,
    prompt_state: PromptState,
) -> tuple | dict:
    """Reuse the prompt of the displayed image, checking it as a caption, and
    filling the fields from it in the multi-field representation.

    Returns:
        Tuple of (`_fields_from_caption` of text, or text and skips, reported
        issues), or a skip of every field if a prompt of the other mode is
        refused.
    """
    edits_refs = edits_ref_images(image_pipe, model, ref_images, lasso)
    caption = load_caption(text) if model.prompt_schema else None

    if not suits_mode(caption, edits_refs):
        gr.Warning(other_mode_message(edits_refs, t), duration=8)
        return gr.skip()

    issues = ReportedIssues(t)

    # To edit reference images, plain text is only the high-level instruction: the
    # edits drawn are kept.
    if shows_multi_field_repr(model, show_raw_repr) and not (
        edits_refs and caption is None
    ):
        props, *fields = _fields_from_caption(text, prompt_state, issues)
        fields = (Prompt(**props), *fields)
    else:
        if caption is not None:
            _check_raw_caption(caption, issues)
        fields = (text, *SKIP_CAPTION_FIELDS)

    issues.warn(issues.messages)

    return *fields, issues.messages


def _get_raw_placeholder(
    image_pipe: ImagePipeline,
    model: ImageModel,
    slot: PromptSlot,
    lasso: list[list[tuple[int, int]]] | None,
    t: Callable[[str], str],
) -> str:
    """Get the placeholder of the prompt when it isn't shown as fields."""
    if model.prompt_schema is None:
        return get_plain_placeholder(image_pipe, slot.mode, t)

    if inpaints(image_pipe, lasso_drawn=bool(lasso)):
        return t("Describe the edit...")

    return t("Enter a prompt, preferably in JSON...")


def _show_prompt_repr(
    model: ImageModel,
    show_raw_repr: bool,
    edits_refs: bool,
    props: PromptProps,
    t: Callable[[str], str],
    raw_placeholder: str = "",
) -> tuple[Prompt, dict]:
    """Show the prompt as fields or raw, as the loaded model and user ask, and
    as an instruction if it edits reference images: see `edits_ref_images`.

    Unless shown as fields, it takes the raw placeholder.

    Returns:
        Tuple of (prompt update, style fields column visibility update).
    """
    if model.prompt_schema is None:
        toggle = None
    elif show_raw_repr:
        toggle = t("Use classic controls")
    else:
        toggle = t("Show raw prompt")

    shows_fields = shows_multi_field_repr(model, show_raw_repr)
    draws_bboxes = model.prompt_schema == "ideogram" and not edits_refs

    # As fields, the prompt is the high-level instruction or description of the
    # caption.
    if shows_fields and edits_refs:
        label = t("Global Instruction")
        placeholder = t("Prefer canvas tools for targeted edits...")
        clear_label = t("Clear this instruction and those on the canvas")
    elif shows_fields:
        label = t("Global Description")
        placeholder = t("Sum up the image in one or two sentences...")
        clear_label = t("Clear the prompt fields and the boxes on the canvas")
    else:
        label = t("Prompt")
        placeholder = raw_placeholder
        clear_label = t("Clear the prompt")

    return (
        # Not a `gr.update`, which would ignore the None hiding the toggle button.
        Prompt(
            **props,
            repr_toggle_label=toggle,
            show_raw_repr=show_raw_repr,
            clear_label=clear_label,
            label=label,
            placeholder=placeholder,
            bbox_tools=["obj", "text"] if draws_bboxes else [],
            edit_mode=edits_refs,
        ),
        gr.update(visible=shows_fields and not edits_refs),
    )


def show_prompt_repr(
    t: Callable[[str], str],
    image_pipe: ImagePipeline,
    model: ImageModel,
    show_raw_repr: bool,
    prompt_value: str,
    ref_images: dict | None,
    lasso: list[list[tuple[int, int]]] | None,
    last_slot: PromptSlot,
    prompt_state: PromptState,
    raw_prompt: str | None,
) -> tuple:
    """Fit the prompt to the reference images, the lasso and the loaded model, as
    any changes: store it in the slot user leaves, and show the one of the new
    slot, empty until user writes it.

    A raw prompt is kept as the mode changes, as it may hold more than the fields
    do. As the schema changes, it is put aside until a model with its schema loads.

    In place of the fields, which describe a whole image, a region to inpaint shows
    a raw prompt of its own, until user clears it.

    Args:
        t: Translation function.
        image_pipe, model, ref_images, lasso: See `edits_ref_images`.
        show_raw_repr: Does the prompt show its value raw?
        prompt_value: Value of the prompt.
        last_slot: Slot of the prompt until now.
        prompt_state: Prompts by schema, then mode.
        raw_prompt: Raw prompt put aside, if any.

    Returns:
        Tuple of (whether prompt shows its value raw, prompt update, style fields
        column visibility update, slot of the prompt, prompt state, raw prompt put
        aside).
    """
    slot = get_prompt_slot(image_pipe, model, ref_images, lasso)
    edits_refs = edits_ref_images(image_pipe, model, ref_images, lasso)

    # User didn't ask for this one to be raw.
    if last_slot == IDEOGRAM_INPAINT:
        show_raw_repr = False

    if (
        model.prompt_schema == "ideogram"
        and inpaints(image_pipe, lasso_drawn=bool(lasso))
        and not show_raw_repr
        and raw_prompt is None
    ):
        slot = IDEOGRAM_INPAINT

    changes_schema = slot.schema != last_slot.schema
    # Shown under the edits drawn on the canvas.
    props = PromptProps(
        reference_image=ref_images["files"][0] if has_ref_images(ref_images) else None
    )

    if show_raw_repr and changes_schema:
        show_raw_repr, raw_prompt = False, prompt_value
        props["value"] = prompt_state[slot.schema][slot.mode]["prompt"]
    elif not show_raw_repr and slot != last_slot:
        prompt_state = store_prompt(prompt_state, last_slot, {"prompt": prompt_value})

        if changes_schema and raw_prompt is not None:
            props["value"] = raw_prompt
            show_raw_repr, raw_prompt = True, None
        else:
            props["value"] = prompt_state[slot.schema][slot.mode]["prompt"]

    if slot == IDEOGRAM_INPAINT:
        show_raw_repr = True

    raw_placeholder = _get_raw_placeholder(image_pipe, model, slot, lasso, t)
    prompt_update, column_update = _show_prompt_repr(
        model, show_raw_repr, edits_refs, props, t, raw_placeholder
    )

    return (
        show_raw_repr,
        prompt_update,
        column_update,
        slot,
        prompt_state,
        raw_prompt,
    )


def _deserialize_into_fields(
    model: ImageModel,
    prompt_value: str,
    slot: PromptSlot,
    prompt_state: PromptState,
    t: Callable[[str], str],
) -> tuple:
    """Deserialize a raw caption into the fields, and show them. The fields it
    lacks are kept.

    If the caption is of the other mode, as user switched while it was raw, its
    description is stored there, and the prompt of the current mode is shown.

    Returns:
        Tuple of (False as prompt no longer shows its value raw, prompt update,
        style fields column update, `_fields_from_caption` but prompt update).
    """
    edits_refs = slot.mode == "i2i"
    caption = load_caption(prompt_value)

    # Plain text is the high-level instruction then, not a description.
    if edits_refs and caption is None:
        prompt_value = build_instruction_caption(prompt_value, EMPTY_INSTRUCTION)

    issues = ReportedIssues(t)
    props, *fields, prompt_state = _fields_from_caption(
        prompt_value, prompt_state, issues
    )

    if not suits_mode(caption, edits_refs):
        props["value"] = prompt_state[slot.schema][slot.mode]["prompt"]

    issues.warn(issues.messages)
    prompt_update, column_update = _show_prompt_repr(model, False, edits_refs, props, t)

    return False, prompt_update, column_update, *fields, prompt_state


def toggle_prompt_repr(
    t: Callable[[str], str],
    image_pipe: ImagePipeline,
    model: ImageModel,
    show_raw_repr: bool,
    prompt_value: str,
    ref_images: dict | None,
    lasso: list[list[tuple[int, int]]] | None,
    last_slot: PromptSlot,
    prompt_state: PromptState,
) -> tuple:
    """Switch between the multi-field and raw representations of the prompt,
    serializing the fields into a caption, or deserializing it into them.

    Args:
        t: Translation function.
        image_pipe, ref_images, lasso: See `edits_ref_images`.
        model: Loaded image model, which has a prompt schema.
        show_raw_repr: Does the prompt show its value raw?
        prompt_value: Value of the prompt: a description, a high-level
            instruction, or a raw caption.
        last_slot: Slot of the prompt until now.
        prompt_state: Prompts by schema, then mode.

    Returns:
        Tuple of (whether prompt shows its value raw, prompt update, style fields
        column update, `_fields_from_caption` but prompt update, slot of the
        prompt, no issue reported yet in the new representation).

    Raises:
        gr.Error: If the raw prompt starts as a caption but isn't valid JSON.
    """
    slot = get_prompt_slot(image_pipe, model, ref_images, lasso)

    if show_raw_repr:
        validate_raw_prompt(model, show_raw_repr, prompt_value, t)

        if last_slot == IDEOGRAM_INPAINT:
            prompt_state = store_prompt(
                prompt_state, last_slot, {"prompt": prompt_value}
            )

            # Plain text is only the description: the other fields are kept.
            if load_caption(prompt_value) is None:
                content = prompt_state["ideogram"]["t2i"]
                prompt_value = build_caption(
                    prompt_value.strip() or content["prompt"],
                    content["style"],
                    content["composition"],
                )

        fields = _deserialize_into_fields(model, prompt_value, slot, prompt_state, t)
        return *fields, slot, []

    edits_refs = edits_ref_images(image_pipe, model, ref_images, lasso)
    prompt_value = prompt_value.strip()

    if edits_refs:
        instruction = prompt_state["ideogram"]["i2i"]["edit_instructions"]
        caption = build_instruction_caption(prompt_value, instruction)
    else:
        content = prompt_state["ideogram"]["t2i"]
        caption = build_caption(prompt_value, content["style"], content["composition"])

    raw_placeholder = _get_raw_placeholder(image_pipe, model, slot, lasso, t)
    prompt_update, column_update = _show_prompt_repr(
        model, True, edits_refs, PromptProps(value=caption), t, raw_placeholder
    )

    return True, prompt_update, column_update, *SKIP_CAPTION_FIELDS, slot, []


def clear_prompt(
    model: ImageModel,
    show_raw_repr: bool,
    prompt_value: str,
    trigger_words: list[str | None],
    slot: PromptSlot,
    prompt_state: PromptState,
) -> tuple:
    """Clear the prompt, but the trigger word of the loaded LoRA if it's there. As
    fields, clear the others too, and what user drew on the canvas, even elements or
    entries without a box, which they can't see.

    Args:
        model: Loaded image model.
        show_raw_repr: Does the prompt show its value raw?
        prompt_value: Value of the prompt.
        trigger_words: List of [previous, current] trigger words.
        slot: Slot of the prompt.
        prompt_state: Prompts by schema, then mode.

    Returns:
        Tuple of (prompt update, `_fields_from_caption` but prompt update).
    """
    _, trigger_word = trigger_words
    keeps_trigger_word = trigger_word and trigger_word in prompt_value
    props = PromptProps(value=f"{trigger_word} " if keeps_trigger_word else "")

    image_fields = SKIP_IMAGE_FIELDS

    if shows_multi_field_repr(model, show_raw_repr):
        if slot == IDEOGRAM_I2I:
            props["instruction"] = EMPTY_INSTRUCTION
            content = PromptContent(edit_instructions=EMPTY_INSTRUCTION)
        else:
            image_fields = (*fields_from_style({}), EMPTY_COMPOSITION["background"])
            props["composition"] = EMPTY_COMPOSITION
            content = PromptContent(style={}, composition=EMPTY_COMPOSITION)

        prompt_state = store_prompt(prompt_state, slot, content)

    return Prompt(**props), *image_fields, prompt_state
