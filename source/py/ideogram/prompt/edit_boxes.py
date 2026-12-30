"""Boxes of an Ideogram 4.6 instruction caption: where it edits the first
reference image."""

from collections.abc import Callable

from gradio_prompt import InstructionEntry

from source.py.ideogram.prompt.caption import is_instruction_caption, load_caption
from source.py.ideogram.prompt.schema import (
    INSTRUCTION_CAPTION_KEY,
    LOCAL_EDIT_TYPES,
)

MAX_ROOM_SHARE = 0.5
"""Room added on each side of the box a move ends in, at most, as a share of its size:
a start box far larger than its subject would keep too much background redrawn."""


def _add_room(end: list[int], start: list[int], subject: list[int]) -> list[int]:
    """Add to the box a move ends in the room its start box leaves around the subject,
    at scale: what moves fills the end box, so its shadow may fall out of it."""
    roomy = [*end]

    for low, high in ((0, 2), (1, 3)):
        side = end[high] - end[low]
        subject_side = max(subject[high] - subject[low], 1)
        before = min((subject[low] - start[low]) / subject_side, MAX_ROOM_SHARE)
        after = min((start[high] - subject[high]) / subject_side, MAX_ROOM_SHARE)

        roomy[low] = min(max(round(end[low] - side * before), 0), 1000)
        roomy[high] = min(max(round(end[high] + side * after), 0), 1000)

    return roomy


def _get_entry_boxes(
    entry: InstructionEntry, find_subject: Callable[[list[int]], list[int]]
) -> list[list[int]]:
    """Get the boxes a change stays in, or none if it may go beyond."""
    # Without its prefix, e.g. "object_reference:".
    edit_type = entry["type"].rpartition(":")[2]

    if edit_type not in LOCAL_EDIT_TYPES:
        return []

    # The original of a copy stays as is: only the place of the copy changes.
    keys = ("bbox",) if edit_type.endswith("_add") else ("bbox", "reference_bbox_1")
    boxes = [entry[key] for key in keys if key in entry]

    # A move changes both where it starts and where it ends.
    if edit_type.endswith("_move"):
        if len(boxes) < 2:
            return []

        end, start = boxes
        return [_add_room(end, start, find_subject(start)), start]

    return boxes


def get_edit_boxes(
    prompt: str, find_subject: Callable[[list[int]], list[int]]
) -> list[list[int]]:
    """Get the boxes an edit stays in, as `[y_min, x_min, y_max, x_max]` from 0
    to 1000, or none if it may change the image beyond them.

    Args:
        prompt: Prompt as `assemble_prompt` assembles it, without trigger word.
        find_subject: Finds the box of the subject a box frames in the first reference
            image.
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
        _get_entry_boxes(entry, find_subject)
        for entry in instruction["content_change_instructions"]
    ]

    if not all(entries_boxes):
        return []

    return [box for boxes in entries_boxes for box in boxes]
