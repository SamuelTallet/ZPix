"""Ideogram 4.6 caption, strictly checked against its schema on deserialization."""

from collections.abc import Mapping
from typing import cast

from gradio_prompt import Composition, Element, Instruction, InstructionEntry

from source.py.ideogram.prompt.caption import load_caption
from source.py.ideogram.prompt.reported_issues import ReportedIssues
from source.py.ideogram.prompt.schema import (
    ART_KEYS,
    CAPTION_KEYS,
    COMPOSITION_KEYS,
    EMPTY_COMPOSITION,
    EMPTY_INSTRUCTION,
    HEX_COLOR,
    INSTRUCTION_BBOX_KEY,
    INSTRUCTION_CAPTION_KEY,
    INSTRUCTION_ENTRY_KEYS,
    INSTRUCTION_KEYS,
    INSTRUCTION_LIST_KEYS,
    MAX_COLORS,
    MAX_ELEMENT_COLORS,
    OBJ_KEYS,
    PHOTO_KEYS,
    TEXT_KEYS,
    Style,
)


def _check_keys(
    mapping: Mapping[str, object],
    keys: tuple[str, ...],
    required: tuple[str, ...],
    path: str,
    issues: ReportedIssues,
) -> None:
    """Check a mapping has only known keys, and every required one."""
    for key in mapping:
        if key not in keys:
            issues.add(f"{path}.{key}" if path else key, "unknown key")

    for key in required:
        if key not in mapping:
            issues.add(f"{path}.{key}" if path else key, "missing key")


def _check_string(
    mapping: Mapping[str, object], key: str, path: str, issues: ReportedIssues
) -> str | None:
    """Get a string value, or None if absent or of another type."""
    value = mapping.get(key)

    if value is None or isinstance(value, str):
        return value

    issues.add(f"{path}.{key}" if path else key, "not a string")
    return None


def _check_bbox(
    mapping: Mapping[str, object],
    key: str,
    path: str,
    issues: ReportedIssues,
) -> list[int] | None:
    """Get a bounding box, or None if absent or not a valid one."""
    value = mapping.get(key)

    if value is None:
        return None

    if (
        isinstance(value, list)
        and len(value) == 4
        and all(type(side) is int and 0 <= side <= 1000 for side in value)
    ):
        return value

    issues.add(f"{path}.{key}", "not 4 integers from 0 to 1000")
    return None


def _check_colors(
    mapping: Mapping[str, object],
    path: str,
    maximum: int,
    issues: ReportedIssues,
) -> list[str]:
    """Get the valid colors of a color palette, at most `maximum`."""
    value = mapping.get("color_palette")
    path = f"{path}.color_palette"

    if value is None:
        return []

    if not isinstance(value, list):
        issues.add(path, "not a list")
        return []

    colors = []

    for index, color in enumerate(value):
        if isinstance(color, str) and HEX_COLOR.fullmatch(color):
            colors.append(color)
        else:
            issues.add(f"{path}[{index}]", "not a #RRGGBB color")

    if len(colors) > maximum:
        issues.add(path, "more than {maximum} colors", maximum=maximum)

    return colors[:maximum]


def _check_style(value: object, issues: ReportedIssues) -> Style:
    """Get the valid parts of a style description."""
    path = "style_description"

    if not isinstance(value, dict):
        issues.add(path, "not an object")
        return {}

    _check_keys(
        value, PHOTO_KEYS + ART_KEYS, ("aesthetics", "lighting", "medium"), path, issues
    )

    if ("photo" in value) == ("art_style" in value):
        issues.add(path, "needs either photo or art_style")

    strings = {
        key: string
        for key in ("aesthetics", "lighting", "photo", "medium", "art_style")
        if (string := _check_string(value, key, path, issues)) is not None
    }

    # Only a photograph uses `photo`, the other mediums `art_style`.
    if (medium := strings.get("medium")) is not None:
        if "photo" in strings and medium != "photograph":
            issues.add(f"{path}.photo", "needs the photograph medium")
            del strings["photo"]

        if "art_style" in strings and medium == "photograph":
            issues.add(f"{path}.art_style", "needs another medium than photograph")
            del strings["art_style"]

    colors = _check_colors(value, path, MAX_COLORS, issues)

    return cast(Style, strings | ({"color_palette": colors} if colors else {}))


def _check_element(value: object, path: str, issues: ReportedIssues) -> Element | None:
    """Get the valid parts of a composition element, or None if it isn't a valid
    one."""
    if not isinstance(value, dict):
        issues.add(path, "not an object")
        return None

    kind = value.get("type")

    if kind not in ("obj", "text"):
        issues.add(f"{path}.type", "neither obj nor text")
        return None

    keys = TEXT_KEYS if kind == "text" else OBJ_KEYS
    required = ("type", "text", "desc") if kind == "text" else ("type", "desc")
    _check_keys(value, keys, required, path, issues)

    element: dict[str, object] = {"type": kind}

    for key in ("text", "desc"):
        if (
            key in keys
            and (string := _check_string(value, key, path, issues)) is not None
        ):
            element[key] = string

    if (bbox := _check_bbox(value, "bbox", path, issues)) is not None:
        element["bbox"] = bbox

    if colors := _check_colors(value, path, MAX_ELEMENT_COLORS, issues):
        element["color_palette"] = colors

    # Without a required key, it isn't an element the schema accepts.
    if any(key not in element for key in required):
        return None

    return cast(Element, element)


def _check_composition(value: object, issues: ReportedIssues) -> Composition:
    """Get the valid parts of a compositional deconstruction."""
    path = "compositional_deconstruction"

    if value is None:  # Missing, which `check_caption` reports.
        return EMPTY_COMPOSITION

    if not isinstance(value, dict):
        issues.add(path, "not an object")
        return EMPTY_COMPOSITION

    _check_keys(value, COMPOSITION_KEYS, COMPOSITION_KEYS, path, issues)
    elements = value.get("elements", [])

    if not isinstance(elements, list):
        issues.add(f"{path}.elements", "not a list")
        elements = []

    checked = (
        _check_element(element, f"{path}.elements[{index}]", issues)
        for index, element in enumerate(elements)
    )

    return {
        "background": _check_string(value, "background", path, issues) or "",
        "elements": [element for element in checked if element is not None],
    }


def check_caption(
    caption: dict, issues: ReportedIssues
) -> tuple[str, Style, Composition]:
    """Get the valid parts of a caption, strictly checked against the schema.

    Returns:
        Tuple of (description, style, composition).
    """
    _check_keys(caption, CAPTION_KEYS, ("compositional_deconstruction",), "", issues)
    description = _check_string(caption, "high_level_description", "", issues) or ""
    style = caption.get("style_description")

    return (
        description,
        {} if style is None else _check_style(style, issues),
        _check_composition(caption.get("compositional_deconstruction"), issues),
    )


def _check_instruction_entry(
    value: object, path: str, issues: ReportedIssues
) -> InstructionEntry | None:
    """Get an entry of an instruction list, or None if it isn't a valid one."""
    if not isinstance(value, dict):
        issues.add(path, "not an object")
        return None

    bbox_keys = tuple(key for key in value if INSTRUCTION_BBOX_KEY.fullmatch(key))
    _check_keys(
        value,
        INSTRUCTION_ENTRY_KEYS + bbox_keys,
        INSTRUCTION_ENTRY_KEYS,
        path,
        issues,
    )
    strings = {
        key: value[key]
        for key in INSTRUCTION_ENTRY_KEYS
        if isinstance(value.get(key), str)
    }

    for key in INSTRUCTION_ENTRY_KEYS:
        # Null too, as the entry is left out.
        if key in value and key not in strings:
            issues.add(f"{path}.{key}", "not a string")

    boxes = {
        key: bbox
        for key in bbox_keys
        if (bbox := _check_bbox(value, key, path, issues)) is not None
    }

    if len(strings) < len(INSTRUCTION_ENTRY_KEYS):
        return None

    return cast(InstructionEntry, strings | boxes)


def _check_instruction_list(
    value: object, path: str, issues: ReportedIssues
) -> list[InstructionEntry]:
    """Get the valid entries of an instruction list."""
    if not isinstance(value, list):
        issues.add(path, "not a list")
        return []

    checked = (
        _check_instruction_entry(entry, f"{path}[{index}]", issues)
        for index, entry in enumerate(value)
    )

    return [entry for entry in checked if entry is not None]


def check_instruction_caption(
    caption: dict, issues: ReportedIssues
) -> tuple[str, Instruction]:
    """Get the valid parts of an instruction caption, strictly checked against
    the schema, but for boxes: see `INSTRUCTION_BBOX_KEY`. As the official
    verifier, it takes any entry type.

    Returns:
        Tuple of (high-level instruction, instruction lists).
    """
    path = INSTRUCTION_CAPTION_KEY
    _check_keys(caption, (path,), (path,), "", issues)
    value = caption.get(path)

    if not isinstance(value, dict):
        issues.add(path, "not an object")
        return "", EMPTY_INSTRUCTION

    _check_keys(value, INSTRUCTION_KEYS, INSTRUCTION_KEYS, path, issues)
    lists = {
        key: _check_instruction_list(value.get(key, []), f"{path}.{key}", issues)
        for key in INSTRUCTION_LIST_KEYS
    }

    return (
        _check_string(value, "high_level_instruction", path, issues) or "",
        cast(Instruction, lists),
    )


def split_caption(text: str, issues: ReportedIssues) -> tuple[str, Style, Composition]:
    """Deserialize a caption: the reverse of `build_caption`.

    Returns:
        Tuple of (description, style, composition). Text that isn't a JSON object
        is the description, with an empty style and composition.
    """
    caption = load_caption(text)

    if caption is None:
        return text, {}, EMPTY_COMPOSITION

    return check_caption(caption, issues)
