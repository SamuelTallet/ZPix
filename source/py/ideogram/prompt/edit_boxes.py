"""Boxes of an Ideogram 4.6 instruction caption: where it edits the first
reference image."""

from gradio_prompt import InstructionEntry

from source.py.ideogram.prompt.caption import is_instruction_caption, load_caption
from source.py.ideogram.prompt.schema import (
    INSTRUCTION_CAPTION_KEY,
    LOCAL_EDIT_TYPES,
)


def _get_entry_boxes(entry: InstructionEntry) -> list[list[int]]:
    """Get the boxes a change stays in, or none if it may go beyond."""
    # Without its prefix, e.g. "object_reference:".
    edit_type = entry["type"].rpartition(":")[2]

    if edit_type not in LOCAL_EDIT_TYPES:
        return []

    # The original of a copy stays as is: only the place of the copy changes.
    keys = ("bbox",) if edit_type.endswith("_add") else ("bbox", "reference_bbox_1")
    boxes = [entry[key] for key in keys if key in entry]

    # A move changes both where it starts and where it ends.
    if edit_type.endswith("_move") and len(boxes) < 2:
        return []

    return boxes


def get_edit_boxes(prompt: str) -> list[list[int]]:
    """Get the boxes an edit stays in, as `[y_min, x_min, y_max, x_max]` from 0
    to 1000, or none if it may change the image beyond them.

    Args:
        prompt: Prompt as `assemble_prompt` assembles it, without trigger word.
    """
    caption = load_caption(prompt)

    if caption is None or not is_instruction_caption(caption):
        return []

    instruction = caption[INSTRUCTION_CAPTION_KEY]

    # Either may ask for a change of the whole image, e.g. to make it night.
    if (
        instruction["high_level_instruction"]
        or instruction["style_change_instructions"]
    ):
        return []

    entries_boxes = [
        _get_entry_boxes(entry) for entry in instruction["content_change_instructions"]
    ]

    if not all(entries_boxes):
        return []

    return [box for boxes in entries_boxes for box in boxes]
