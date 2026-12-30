"""Segmentation of what a box frames in an image."""

from collections.abc import Callable
from functools import cache, lru_cache
from math import ceil, floor
from threading import Lock

import gradio as gr
import numpy as np
import torch
from huggingface_hub import hf_hub_download, try_to_load_from_cache
from PIL import Image, ImageOps
from transformers import Sam2Model, Sam2Processor

from source.py.custom_logger import logger
from source.py.image_utilities import to_rgb

MODEL_ID = "facebook/sam2.1-hiera-small"
MODEL_NAME = "SAM 2.1"
MODEL_WEIGHTS = "model.safetensors"

IMAGE_SIDE = 1024
"""Side of the square the model sees images stretched to, in pixels."""

BBOX_SCALE = 1000

PASSES = 2
"""Each one starts from the box the previous one found: the second drops bits of
background, taken for the subject in a loose box."""

PASS_MARGIN = 0.08
"""Margin left around the box found before the next pass, as a share of its size: else
each pass would nibble the subject."""

SEARCH_SCALES = (1, 0.85, 0.7, 0.55, 0.4)
"""Sizes of the boxes searched, as shares of the one drawn: the model gets lost in a
box far larger than its subject."""

SURE_SCORE = 0.95
"""Score of the model, from 0 to 1, from which the search stops."""

MIN_SCORE = 0.3
"""Score under which what it found is not a subject."""

MIN_PART_SHARE = 0.05
"""Smallest part of the subject, as a share of the largest one. Others are noise."""

_lock = Lock()
"""User may draw a box before the subject of another one is found."""


def download_model(t: Callable[[str], str]) -> None:
    """Download the segmentation model on first use, telling user."""
    if isinstance(try_to_load_from_cache(MODEL_ID, MODEL_WEIGHTS), str):
        return

    gr.Info(
        t("Downloading the {name} segmentation model...").format(name=MODEL_NAME),
        duration=6,
    )

    try:
        hf_hub_download(MODEL_ID, MODEL_WEIGHTS)
    except OSError:
        gr.Warning(t("Can't download {name}.").format(name=MODEL_NAME))


@cache
def load_model() -> tuple[Sam2Model, Sam2Processor]:
    """Load the segmentation model, downloaded on first use.

    It stays on CPU, where it is fast enough: the GPU is for the image model.
    """
    logger.info(f"Loading {MODEL_ID}...")
    model = Sam2Model.from_pretrained(MODEL_ID, dtype=torch.float32)

    return model.eval(), Sam2Processor.from_pretrained(MODEL_ID)


@lru_cache(maxsize=1)
def embed_image(image_path: str) -> list[torch.Tensor]:
    """Analyze an image, once for all its boxes: it's the slow part."""
    model, processor = load_model()

    with Image.open(image_path) as file:
        image = to_rgb(ImageOps.exif_transpose(file))

    pixels = processor(images=image, return_tensors="pt")["pixel_values"]
    return model.get_image_embeddings(pixels)


def segment_box(image_path: str, bbox: list[float]) -> tuple[np.ndarray, float]:
    """Tell which pixels of an image are of the subject a box frames.

    Args:
        image_path: Path of the image.
        bbox: Box as `[y_min, x_min, y_max, x_max]`, from 0 to 1000.

    Returns:
        Mask stretched to a square, smaller than the image, and its score.
    """
    embeddings = embed_image(image_path)
    model, _ = load_model()

    y0, x0, y1, x1 = (side * IMAGE_SIDE / BBOX_SCALE for side in bbox)

    output = model(
        image_embeddings=embeddings,
        input_boxes=torch.tensor([[[x0, y0, x1, y1]]]),
        multimask_output=False,
    )
    return output.pred_masks[0, 0, 0].numpy() > 0, output.iou_scores.item()


def find_parts(mask: np.ndarray) -> list[tuple[int, list[int]]]:
    """Find the parts of a mask which don't touch each other.

    Returns:
        Area and box of each, as `[y_min, x_min, y_max, x_max]`, in pixels.
    """
    left = {(int(y), int(x)) for y, x in np.argwhere(mask)}
    parts: list[tuple[int, list[int]]] = []

    while left:
        part = [left.pop()]

        # Grows as it's read.
        for y, x in part:
            for neighbor in ((y - 1, x), (y + 1, x), (y, x - 1), (y, x + 1)):
                if neighbor in left:
                    left.remove(neighbor)
                    part.append(neighbor)

        ys, xs = zip(*part)
        parts.append((len(part), [min(ys), min(xs), max(ys) + 1, max(xs) + 1]))

    return parts


def search_subject(
    image_path: str, bbox: list[int], scale: float
) -> tuple[list[float], float] | None:
    """Search the subject of a box from the same one, scaled around its center.

    Returns:
        Box of the subject and its score, or `None` if none is found.
    """
    y0, x0, y1, x1 = bbox
    margin_y, margin_x = (y1 - y0) * (1 - scale) / 2, (x1 - x0) * (1 - scale) / 2
    searched = [y0 + margin_y, x0 + margin_x, y1 - margin_y, x1 - margin_x]
    subject, score = searched, 0.0

    for _ in range(PASSES):
        mask, score = segment_box(image_path, searched)
        ratio = len(mask) / BBOX_SCALE

        # What the box drawn frames, no more.
        framed = np.zeros_like(mask)
        framed[
            floor(y0 * ratio) : ceil(y1 * ratio),
            floor(x0 * ratio) : ceil(x1 * ratio),
        ] = True

        parts = find_parts(mask & framed)
        if not parts or score < MIN_SCORE:
            return None

        min_area = MIN_PART_SHARE * max(area for area, _ in parts)
        boxes = np.array([box for area, box in parts if area >= min_area])
        corners = [*boxes[:, :2].min(axis=0), *boxes[:, 2:].max(axis=0)]
        top, left, bottom, right = (float(corner) / ratio for corner in corners)
        subject = [top, left, bottom, right]

        margin_y, margin_x = (bottom - top) * PASS_MARGIN, (right - left) * PASS_MARGIN
        searched = [
            top - margin_y,
            left - margin_x,
            bottom + margin_y,
            right + margin_x,
        ]

    return subject, score


def find_subject(image_path: str, bbox: list[int]) -> list[int]:
    """Find the subject a box frames, without its shadow.

    Args:
        image_path: Path of the image.
        bbox: Box as `[y_min, x_min, y_max, x_max]`, from 0 to 1000.

    Returns:
        Box of the subject, or the one given if none is found.
    """
    y0, x0, y1, x1 = bbox
    if y0 >= y1 or x0 >= x1:
        return bbox

    subject: list[float] = [*bbox]
    best_score = 0.0

    try:
        with _lock, torch.inference_mode():
            for scale in SEARCH_SCALES:
                found = search_subject(image_path, bbox, scale)
                if found and found[1] > best_score:
                    subject, best_score = found
                if best_score >= SURE_SCORE:
                    break
    except OSError as error:
        # E.g. offline, before the model is downloaded.
        logger.warning(f"Can't find the subject of a box: {error}")
        return bbox

    top, left, bottom, right = (round(side) for side in subject)
    return [max(y0, top), max(x0, left), min(y1, bottom), min(x1, right)]
