"""Ideogram 4.6 caption: compact JSON, serialized in the schema key order."""

import json
from collections.abc import Callable, Mapping

from gradio_prompt import Composition, Instruction, InstructionEntry

from source.py.ideogram.prompt.schema import (
    ART_KEYS,
    INSTRUCTION_BBOX_KEY,
    INSTRUCTION_CAPTION_KEY,
    INSTRUCTION_ENTRY_KEYS,
    INSTRUCTION_LIST_KEYS,
    OBJ_KEYS,
    PHOTO_KEYS,
    TEXT_KEYS,
    Style,
)


def _ordered(mapping: Mapping[str, object], keys: tuple[str, ...]) -> dict[str, object]:
    """Copy a mapping with the given keys in their order, leaving out the others."""
    return {key: mapping[key] for key in keys if key in mapping}


def build_caption(description: str, style: Style, composition: Composition) -> str:
    """Serialize a caption as compact JSON, with every key in the expected order.

    Order isn't taken from the input: the composition comes from a caption user
    may have edited raw.

    Args:
        description: High-level description of the image.
        style: Style description, left out when empty.
        composition: Background and elements of the image.
    """
    caption: dict[str, object] = {"high_level_description": description}

    if style:
        keys = PHOTO_KEYS if style.get("medium") == "photograph" else ART_KEYS
        # Every key but the color palette is required.
        full_style: dict[str, object] = {**dict.fromkeys(keys[:-1], ""), **style}

        if not style.get("color_palette"):
            full_style.pop("color_palette", None)

        caption["style_description"] = _ordered(full_style, keys)

    caption["compositional_deconstruction"] = {
        "background": composition["background"],
        "elements": [
            _ordered(element, TEXT_KEYS if element.get("type") == "text" else OBJ_KEYS)
            for element in composition["elements"]
        ],
    }

    return json.dumps(caption, separators=(",", ":"), ensure_ascii=False)


def _ordered_entry(entry: InstructionEntry) -> dict[str, object]:
    """Copy an entry of an instruction list with its keys in order, its boxes
    after the ones of the schema."""
    boxes = tuple(key for key in entry if INSTRUCTION_BBOX_KEY.fullmatch(key))
    return _ordered(entry, INSTRUCTION_ENTRY_KEYS + boxes)


def build_instruction_caption(instruction_text: str, instruction: Instruction) -> str:
    """Serialize an instruction caption, which describes an edit of reference
    images, as `build_caption` does a caption.

    Args:
        instruction_text: High-level instruction.
        instruction: What to change and to keep, in lists.
    """
    lists = {
        key: [_ordered_entry(entry) for entry in instruction[key]]
        for key in INSTRUCTION_LIST_KEYS
    }
    caption = {
        INSTRUCTION_CAPTION_KEY: {"high_level_instruction": instruction_text, **lists}
    }

    return json.dumps(caption, separators=(",", ":"), ensure_ascii=False)


def is_instruction_caption(caption: dict) -> bool:
    """Is it an instruction caption? Told as the official verifier does."""
    return INSTRUCTION_CAPTION_KEY in caption


def load_caption(text: str) -> dict | None:
    """Parse a caption, or return None if text isn't a JSON object."""
    try:
        caption = json.loads(text)
    except json.JSONDecodeError:
        return None

    return caption if isinstance(caption, dict) else None


def caption_syntax_error(text: str) -> str | None:
    """Get the syntax error of a text meant as a caption, i.e. starting with `{`."""
    if not text.lstrip().startswith("{"):
        return None

    try:
        json.loads(text)
    except json.JSONDecodeError as error:
        return str(error)

    return None


def map_description(text: str, update: Callable[[str], str]) -> str:
    """Update the description of a prompt: of the caption it holds raw, if any,
    or the high-level instruction of an instruction caption.

    A caption whose syntax is broken, e.g. as user types it, is left as is.
    """
    caption = load_caption(text)

    if caption is None:
        return text if caption_syntax_error(text) else update(text)

    if is_instruction_caption(caption):
        instruction = caption[INSTRUCTION_CAPTION_KEY]

        if not isinstance(instruction, dict) or not isinstance(
            instruction_text := instruction.get("high_level_instruction"), str
        ):
            return text

        # Updated in place, so key order is kept.
        instruction["high_level_instruction"] = update(instruction_text)

        return json.dumps(caption, separators=(",", ":"), ensure_ascii=False)

    description = caption.get("high_level_description", "")

    if not isinstance(description, str):
        return text

    return json.dumps(
        {"high_level_description": update(description)}
        | {
            key: value
            for key, value in caption.items()
            if key != "high_level_description"
        },
        separators=(",", ":"),
        ensure_ascii=False,
    )
