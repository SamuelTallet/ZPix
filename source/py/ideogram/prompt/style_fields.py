"""Ideogram 4.6 style fields in the UI: values to and from a style."""

import random
from collections.abc import Callable

import gradio as gr

from source.py.ideogram.prompt.schema import HEX_COLOR, Style

MEDIUMS = {
    "photograph": "photograph",
    "illustration": "illustration",
    "3d_render": "3D render",
    "painting": "painting",
    "graphic_design": "graphic design",
}
"""Usual mediums the dropdown offers, with their labels. Only a photograph uses
`photo`, the others `art_style`."""


STYLE_EXAMPLES: tuple[Style, ...] = (
    {
        "aesthetics": "moody, cinematic, desaturated",
        "lighting": "low-key, deep shadows",
        "photo": "35mm, f/1.4",
        "medium": "photograph",
    },
    {
        "aesthetics": "warm, playful, vibrant",
        "lighting": "bright afternoon sun, long shadows",
        "photo": "85mm, shallow depth of field",
        "medium": "photograph",
    },
    {
        "aesthetics": "minimal, geometric",
        "lighting": "even studio lighting",
        "medium": "graphic_design",
        "art_style": "flat vector, generous whitespace",
    },
    {
        "aesthetics": "whimsical, cheerful, bold",
        "lighting": "flat, even lighting",
        "medium": "illustration",
        "art_style": "flat vector, bold outlines",
    },
    {
        "aesthetics": "dreamy, soft, pastel",
        "lighting": "diffuse morning light",
        "medium": "painting",
        "art_style": "watercolor, loose washes",
    },
    {
        "aesthetics": "dramatic, rich, classical",
        "lighting": "warm candlelight, soft glow",
        "medium": "painting",
        "art_style": "oil on canvas, impasto",
    },
    {
        "aesthetics": "playful, glossy, colorful",
        "lighting": "soft studio lighting",
        "medium": "3d_render",
        "art_style": "stylized clay look",
    },
)
"""Styles shown in the placeholders, one per usual medium at least: the
photograph and graphic design ones from the spec examples, shortened."""


def show_rand_example(medium: str, t: Callable[[str], str]) -> tuple[dict, dict, dict]:
    """Show a style example of the medium, drawn at random, in the placeholders:
    each field of the same example, for them to go together. A custom medium
    draws among the art ones. The Photo / Art style field fits the medium.

    Returns:
        Tuple of (aesthetics update, lighting update, photo or art style update).
    """
    examples = [example for example in STYLE_EXAMPLES if example["medium"] == medium]
    art_examples = [example for example in STYLE_EXAMPLES if "art_style" in example]
    example = random.choice(examples or art_examples)
    e_g = t("e.g. {example}")

    if medium == "photograph":
        label, photo_or_art = t("Photo"), example["photo"]
    else:
        label, photo_or_art = t("Art style"), example["art_style"]

    return (
        gr.update(placeholder=e_g.format(example=t(example["aesthetics"]))),
        gr.update(placeholder=e_g.format(example=t(example["lighting"]))),
        gr.update(label=label, placeholder=e_g.format(example=t(photo_or_art))),
    )


def style_from_fields(
    aesthetics: str,
    lighting: str,
    medium: str,
    photo_or_art: str,
    palette: list[str],
) -> Style:
    """Read the style from its fields: empty when only the medium is set, to
    photograph, the default one, or to nothing.

    Args:
        aesthetics: Aesthetics field.
        lighting: Lighting field.
        medium: Medium dropdown, usually among `MEDIUMS`.
        photo_or_art: Photo field if medium is a photograph, Art style one otherwise.
        palette: Colors of the palette.
    """
    # A cleared custom medium can be None.
    medium = medium or ""
    uppercase = (color.upper() for color in palette)
    colors = [color for color in uppercase if HEX_COLOR.fullmatch(color)]

    filled = aesthetics or lighting or photo_or_art or colors

    # Photograph being the default medium, it alone isn't a style.
    if not filled and medium in ("", "photograph"):
        return {}

    style: Style = {"aesthetics": aesthetics, "lighting": lighting, "medium": medium}

    if medium == "photograph":
        style["photo"] = photo_or_art
    else:
        style["art_style"] = photo_or_art

    if colors:
        style["color_palette"] = colors

    return style


def fields_from_style(style: Style) -> tuple:
    """Get the style fields values of a style, the reverse of `style_from_fields`.

    Returns:
        Tuple of (aesthetics, lighting, medium, photo or art style, palette).
    """
    # A medium the caption lacks follows its art style, if any.
    medium = style.get("medium") or (
        "illustration" if "art_style" in style else "photograph"
    )
    return (
        style.get("aesthetics", ""),
        style.get("lighting", ""),
        medium,
        style.get("photo", style.get("art_style", "")),
        style.get("color_palette", []),
    )
