"""Prompts of text-to-image and image-to-image, which user words differently: one
describes an image, the other an edit. Each prompt schema has its own two."""

from collections.abc import Callable
from typing import Literal, NamedTuple, TypedDict

from gradio_prompt import Composition, Instruction

from source.py.ideogram.prompt.schema import EMPTY_COMPOSITION, EMPTY_INSTRUCTION, Style
from source.py.image_model import ImageModel
from source.py.image_pipe import ImagePipeline
from source.py.ref_images import has_ref_images
from source.py.regional_edits import inpaints

type PromptSchema = Literal["ideogram", "no_schema"]
type PromptMode = Literal["t2i", "i2i", "inpaint"]


class PromptContent(TypedDict, total=False):
    """Content of a prompt: its text, and in an Ideogram one, what goes with it."""

    prompt: str
    style: Style
    composition: Composition
    edit_instructions: Instruction


type PromptState = dict[PromptSchema, dict[PromptMode, PromptContent]]
"""Prompts by schema, then mode."""


EMPTY_PROMPT_STATE: PromptState = {
    "ideogram": {
        "t2i": {"prompt": "", "style": {}, "composition": EMPTY_COMPOSITION},
        "i2i": {"prompt": "", "edit_instructions": EMPTY_INSTRUCTION},
        "inpaint": {"prompt": ""},
    },
    "no_schema": {
        "t2i": {"prompt": ""},
        "i2i": {"prompt": ""},
    },
}
"""Prompts until user writes them."""


class PromptSlot(NamedTuple):
    """Place of a prompt in the prompt state."""

    schema: PromptSchema
    mode: PromptMode


IDEOGRAM_T2I = PromptSlot("ideogram", "t2i")
IDEOGRAM_I2I = PromptSlot("ideogram", "i2i")
IDEOGRAM_INPAINT = PromptSlot("ideogram", "inpaint")
"""Prompt of a region, shown raw in place of the fields: see `show_prompt_repr`."""


def is_image_to_image(
    image_pipe: ImagePipeline,
    model: ImageModel,
    ref_images: dict | None,
    lasso: list[list[tuple[int, int]]] | None,
) -> bool:
    """Does the prompt describe an edit, of reference images or by inpainting?

    To inpaint, a model with a prompt schema takes a caption of the image instead:
    its description goes with the style and composition of text-to-image.

    Args:
        image_pipe: Image pipeline holding the loaded model.
        model: Loaded image model.
        ref_images: Multimodal dictionary possibly containing files.
        lasso: Lasso drawn around region to inpaint, if any.
    """
    if inpaints(image_pipe, lasso_drawn=bool(lasso)):
        return model.prompt_schema is None

    return has_ref_images(ref_images)


def get_prompt_slot(
    image_pipe: ImagePipeline,
    model: ImageModel,
    ref_images: dict | None,
    lasso: list[list[tuple[int, int]]] | None,
) -> PromptSlot:
    """Get the slot of the prompt, but `IDEOGRAM_INPAINT`: see `is_image_to_image`."""
    is_i2i = is_image_to_image(image_pipe, model, ref_images, lasso)

    return PromptSlot(model.prompt_schema or "no_schema", "i2i" if is_i2i else "t2i")


def get_plain_placeholder(
    image_pipe: ImagePipeline, mode: PromptMode, t: Callable[[str], str]
) -> str:
    """Get the placeholder of the prompt of a model without a prompt schema: what
    to describe depends on the mode, and on how the model takes images."""
    if mode == "t2i":
        return t("Describe the image...")

    # Strength-based models don't follow instructions, even to inpaint.
    if image_pipe.supports_strength():
        return t("Describe the final image...")

    return t("Describe the edit...")


def store_prompt(
    state: PromptState, slot: PromptSlot, content: PromptContent
) -> PromptState:
    """Store content in the slot of a prompt, which keeps what this content lacks.
    The given state is left as is."""
    stored = state[slot.schema][slot.mode] | content

    return {**state, slot.schema: {**state[slot.schema], slot.mode: stored}}
