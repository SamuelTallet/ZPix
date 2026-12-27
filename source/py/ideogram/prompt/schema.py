"""Ideogram 4.6 caption schema: its parts, keys in order and limits.

See https://github.com/ideogram-oss/ideogram4.6/blob/main/docs/prompting.md#json-caption-schema
"""

import re
from typing import TypedDict

# The prompt edits compositions and instructions on a canvas.
from gradio_prompt import Composition, Instruction


class Style(TypedDict, total=False):
    """Style description of a caption."""

    aesthetics: str
    lighting: str
    photo: str
    medium: str
    art_style: str
    color_palette: list[str]


CAPTION_KEYS = (
    "high_level_description",
    "style_description",
    "compositional_deconstruction",
)
"""Keys of a caption."""


# Key order is strict: the model expects it.
PHOTO_KEYS = ("aesthetics", "lighting", "photo", "medium", "color_palette")
"""Keys of a style using `photo`, in order."""


ART_KEYS = ("aesthetics", "lighting", "medium", "art_style", "color_palette")
"""Keys of a style using `art_style`, in order."""


COMPOSITION_KEYS = ("background", "elements")
"""Keys of a composition."""


OBJ_KEYS = ("type", "bbox", "desc", "color_palette")
"""Keys of an object element, in order."""


TEXT_KEYS = ("type", "bbox", "text", "desc", "color_palette")
"""Keys of a text element, in order."""


MAX_COLORS = 16
"""Most colors a palette holds."""


MAX_ELEMENT_COLORS = 5
"""Most colors the palette of an element holds."""


HEX_COLOR = re.compile(r"#[0-9A-F]{6}")
"""Color, as the schema writes it."""


EMPTY_COMPOSITION: Composition = {"background": "", "elements": []}
"""Composition until user describes one on the canvas, or reuses a caption."""


INSTRUCTION_CAPTION_KEY = "instruction_caption"
"""Only key of an instruction caption, which describes an edit of reference images.

See https://github.com/ideogram-oss/ideogram4.6/blob/main/docs/prompting.md#instruction-caption-schema
"""


INSTRUCTION_LIST_KEYS = (
    "content_change_instructions",
    "content_that_stay_the_same",
    "style_change_instructions",
    "style_that_stay_the_same",
)
"""Keys of the lists of an instruction, in order."""


INSTRUCTION_KEYS = ("high_level_instruction", *INSTRUCTION_LIST_KEYS)
"""Keys of an instruction, in order."""


INSTRUCTION_ENTRY_KEYS = ("type", "desc")
"""Required keys of an entry of an instruction list, in order. Its boxes go after:
see `INSTRUCTION_BBOX_KEY`."""


INSTRUCTION_BBOX_KEY = re.compile(r"bbox|reference_bbox_[1-9]")
"""Key of a bounding box in an entry of an instruction list, as an element has.

Out of the official schema, which has no bounding box in instructions, but tried
with Ideogram 4.6 Dev:
- `bbox` is a place in the image to generate: what is added fills it, and what is
  modified is found by it. Too wide a box for one person got two of them. What is
  to be removed is drawn again there instead.
- `reference_bbox_1` is a place in the first reference image: it removes well. The
  ones of other reference images are untried.
- Both, in an addition, copy what `reference_bbox_1` frames to `bbox`, if the text
  describes it: "Add bird from image 1" got another bird.

An output with another aspect ratio than the reference image keeps boxes in
proportion.
"""


LOCAL_EDIT_TYPES = frozenset(
    {
        *(
            f"{kind}_{change}"
            for kind in ("object", "character", "text")
            for change in ("add", "modify", "move", "remove")
        ),
        "spot_change",
        "inpainting",
    }
)
"""Types of the content changes that stay in their boxes, without their prefix, e.g.
`object_reference:`. If an edit has only such changes, the reference image is
restored outside their boxes: see `get_edit_boxes`.

Any other type may change the whole image, e.g. `perspective_shift`. So may an
unknown one, which the schema check lets through.
"""


EMPTY_INSTRUCTION: Instruction = {
    "content_change_instructions": [],
    "content_that_stay_the_same": [],
    "style_change_instructions": [],
    "style_that_stay_the_same": [],
}
"""Instruction lists until user fills them, or reuses an instruction caption."""
