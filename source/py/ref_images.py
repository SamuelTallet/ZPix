"""Reference images."""

from collections.abc import Callable
from typing import Literal, TypeGuard

import gradio as gr
from PIL import Image, ImageOps, UnidentifiedImageError

from source.py.image_model import ImageModel
from source.py.image_pipe import ImagePipeline
from source.py.image_utilities import get_upright_size, to_rgb
from source.py.resolutions import closest_aspect


def has_ref_images(ref_images: dict | None) -> TypeGuard[dict]:
    """Was a reference image added at least?

    Args:
        ref_images: Multimodal dictionary possibly containing files.
    """
    return bool(ref_images and ref_images.get("files"))


def _takes_and_has_one_ref(
    pipe: ImagePipeline,
    ref_images: dict | None,
) -> bool:
    """Does the loaded model take a single reference image, and was one added?

    Args:
        pipe: Image pipeline in use.
        ref_images: Multimodal dictionary possibly containing files.

    Returns:
        `True` when a strength-based pipeline is loaded
        and at least one reference image was added.
    """
    return pipe.supports_strength() and has_ref_images(ref_images)


def normalize_ref_image(file: str, width: int, height: int) -> Image.Image:
    """Normalize a reference image file.

    Some pipelines (e.g. Ideogram 4.6) take references up to 16.7MP, which
    slows down the denoising for detail the output can't show. So the image is
    downscaled to the output's area at most, and never below 1MP.

    Args:
        file: Path to the reference image.
        width: Output width.
        height: Output height.

    Returns:
        An upright RGB image.
    """
    image = Image.open(file)
    ImageOps.exif_transpose(image, in_place=True)
    image = to_rgb(image)

    scale = (max(width * height, 1024 * 1024) / (image.width * image.height)) ** 0.5

    if scale < 1:
        size = (round(image.width * scale), round(image.height * scale))
        image = image.resize(size, Image.Resampling.LANCZOS)

    return image


def fit_aspect_to_first_ref(
    t: Callable[[str], str],
    ref_images: dict | None,
    fitted_ref: str | None,
    aspect_ratio: str,
) -> tuple[dict, str | None]:
    """Fit the aspect ratio to the first reference image, once: user can then
    choose another one, and add or remove other reference images.

    Args:
        t: Translation function.
        ref_images: Multimodal dictionary possibly containing files.
        fitted_ref: Path of the reference image last fitted to, if any.
        aspect_ratio: Aspect ratio in use.

    Returns:
        Aspect ratio update, and path of the first reference image, if any.
    """
    first_ref = ref_images["files"][0] if has_ref_images(ref_images) else None

    if first_ref and first_ref != fitted_ref:
        try:
            with Image.open(first_ref) as image:
                closest = closest_aspect(get_upright_size(image))
        except UnidentifiedImageError:  # E.g. an SVG file.
            closest = aspect_ratio

        if closest != aspect_ratio:
            gr.Info(t("Aspect ratio adapted to the reference image."), duration=3)
            return gr.update(value=closest), first_ref

    return gr.skip(), first_ref


def show_ref_image_strength(
    pipe: ImagePipeline,
    ref_images: dict | None,
) -> dict:
    """Show the reference strength row only when the loaded model
    uses it and at least one reference image was added.

    Args:
        pipe: Image pipeline in use.
        ref_images: Multimodal dictionary possibly containing files.

    Returns:
        Reference strength row visibility update.
    """
    return gr.update(visible=_takes_and_has_one_ref(pipe, ref_images))


def get_ref_images_label(
    pipe: ImagePipeline,
    t: Callable[[str], str],
) -> str:
    """Get the reference images block label for the loaded model.

    Args:
        pipe: Image pipeline in use.
        t: Translation function.

    Returns:
        A singular label for strength-based pipelines, which condition
        on a single reference image, a plural one otherwise.
    """
    return t("Reference Image") if pipe.supports_strength() else t("Reference Images")


def get_ref_images_file_count(pipe: ImagePipeline) -> Literal["single", "multiple"]:
    """Get the reference images block file count for the loaded model.

    Args:
        pipe: Image pipeline in use.

    Returns:
        `"single"` for strength-based pipelines, which condition on a single
        reference image, `"multiple"` otherwise.
    """
    return "single" if pipe.supports_strength() else "multiple"


def update_ref_images(
    image_model: ImageModel,
    pipe: ImagePipeline,
    ref_images: dict | None,
    t: Callable[[str], str],
) -> dict:
    """Update the reference images block according to the loaded model.

    Args:
        image_model: Image model in use.
        pipe: Image pipeline in use.
        ref_images: Multimodal dictionary possibly containing files.
        t: Translation function.

    Returns:
        Reference images block label and file count update, along with a value
        update when reference images the model can't take were added.
    """
    files: list[str] = (ref_images or {}).get("files", [])

    block_update = gr.update(
        label=get_ref_images_label(pipe, t),
        # Let the block itself turn its upload zone off once it holds the single
        # reference image a strength-based pipeline conditions on.
        file_count=get_ref_images_file_count(pipe),
    )

    # A strength-based pipeline can be loaded while several reference images are
    # already added, e.g. coming from an edit model, so drop the extra ones. The
    # label would otherwise turn singular over a block still holding them all.
    if pipe.supports_strength() and len(files) > 1:
        block_update["value"] = {"files": files[:1]}

        gr.Warning(
            t("{model} supports only one reference image.").format(
                model=image_model.name
            ),
            duration=5,
        )

    return block_update
