"""Image generation."""

from collections.abc import Callable
from inspect import signature
from pathlib import Path
from random import randint
from shutil import rmtree

import gradio as gr
import torch
from diffusers.modular_pipelines.modular_pipeline import ModularPipeline
from diffusers.pipelines.pipeline_utils import DiffusionPipeline
from gradio_canvas import CanvasValue, Doc, Layer
from gradio_select_tools import selection_to_mask
from PIL import Image

from source.py.blocking_task import BlockingTask
from source.py.custom_logger import logger
from source.py.high_res_fix import (
    HIGH_RES_FIX_STRENGTH,
    high_res_fix,
    high_res_fix_steps,
)
from source.py.ideogram.prompt.caption import map_description
from source.py.ideogram.prompt.edit_boxes import get_edit_boxes
from source.py.image_model import ImageModel
from source.py.image_pipe import ImagePipeline, call_pipe
from source.py.image_segmentation import download_model as download_segmentation_model
from source.py.image_segmentation import find_subject
from source.py.output_image import OutputImage
from source.py.ref_images import has_ref_images, normalize_ref_image
from source.py.regional_edits import (
    get_inpaint_kwargs,
    get_inpaint_size,
    get_inpaint_source,
    get_inpaint_steps,
    keep_outside_boxes,
    keep_outside_region,
    suits_output,
)
from source.py.resolutions import parse_resolution


def generate(
    image_pipe: ImagePipeline,
    output_dir: Path,
    t: Callable[[str], str],
    model: ImageModel,
    prompt: str,
    reference_images: dict | None,
    ref_image_strength: float,
    resolution: str,
    seed: int,
    random_seed: bool,
    steps: int,
    cfg: float,
    canvas: CanvasValue,
    lora_name: str | None,
    trigger_words: list[str | None],
    lasso: list[list[tuple[int, int]]] | None,
    inpaint_steps: int,
    high_res_fix_factor: float,
) -> tuple[CanvasValue, int]:
    """Generate an image and possibly a seed, and add it to canvas.

    Args:
        image_pipe: Image pipeline holding the loaded model.
        output_dir: The folder where generated images are saved.
        t: Translation function.
        model: Loaded image model.
        prompt: Prompt, possibly empty.
        reference_images: List of reference images.
        ref_image_strength: How much of the reference image to keep.
        resolution: Resolution string (e.g. "1024x1024").
        seed: Seed value for reproducibility.
        random_seed: Ignore seed argument and generate a seed?
        steps: Number of inference (denoising) steps.
        cfg: Classifier-free guidance scale.
        canvas: Canvas documents, the generated image is added to.
        lora_name: Name of loaded LoRA (e.g. "Retro_Anime").
        trigger_words: List of [previous, current] LoRA trigger words.
        lasso: Lasso drawn over displayed document around region to edit, if any.
        inpaint_steps: Steps to regenerate the region to edit with, out of steps.
        high_res_fix_factor: How much to upscale the region to edit, to denoise
            it a second time, or 0 not to.
    Returns:
        Tuple of (updated canvas, used seed).

    Raises:
        gr.Error
    """
    pipe = image_pipe.instance

    if pipe is None:
        raise gr.Error(
            t("Please wait, a model is being loaded."),
            duration=4,
        )

    prompt = prompt.strip()

    if model.family == "Anima" and not prompt:
        # Anima models can produce NSFW images even if not asked for.
        raise gr.Error(
            t("Please enter a prompt to generate an image."),
            duration=4,
        )

    width, height = parse_resolution(resolution)
    used_seed = randint(1, 1000000) if random_seed else int(seed)

    ref_images = []

    if has_ref_images(reference_images):
        ref_images = [
            normalize_ref_image(file, width, height)
            for file in reference_images["files"]
        ]

    # Regenerate drawn region of displayed image.
    inpaint_source = get_inpaint_source(image_pipe, lasso, canvas.doc)

    # References inpaint pipeline appends to the stream, if any.
    inpaint_references = 0

    if inpaint_source:
        # Can't be None: `get_inpaint_source` checked it exists, just above. Only a
        # model swap running in between could drop it, which doesn't happen in practice.
        pipe: ModularPipeline | DiffusionPipeline = image_pipe.inpaint_instance  # ty: ignore[invalid-assignment]
        inpaint_references = image_pipe.inpaint_references
        width, height = get_inpaint_size(image_pipe, inpaint_source, model.family)
        ref_images = []

    # Strength-based pipelines (e.g. Anima, Z-Image) condition on a single
    # reference image via the batch dimension.
    uses_strength = image_pipe.supports_strength()

    if uses_strength and len(ref_images) >= 2:
        logger.warning("This pipeline doesn't support multiple ref images.")
        ref_images = ref_images[:1]

    # Boxes the edit stays in, if any. Outside, the first reference image is
    # restored once generated, as boxes are drawn over it.
    edit_boxes = []

    if (
        ref_images
        and has_ref_images(reference_images)
        and model.prompt_schema == "ideogram"
        and suits_output(ref_images[0], (width, height))
    ):
        # The trigger word is no instruction, though it is where one goes.
        # The spaces it may have around are gone from a prompt holding it alone.
        trigger_word = (trigger_words[1] or "").strip()
        user_prompt = map_description(
            prompt, lambda d: d.strip().removeprefix(trigger_word).lstrip()
        )

        def find_ref_subject(bbox: list[int]) -> list[int]:
            download_segmentation_model(t)
            return find_subject(reference_images["files"][0], bbox)

        edit_boxes = get_edit_boxes(user_prompt, find_ref_subject)

    if edit_boxes:
        # Ideogram redraws the reference image at its own size, floored to whole
        # tokens, from the top left. So a 1920x1080 one is redrawn as 1920x1056 in a
        # 1920x1088 output, and wouldn't line up once restored.
        ref_images[0] = ref_images[0].resize((width, height), Image.Resampling.LANCZOS)

    # A reference costs the run only where the denoiser reads it: the pipelines
    # above pour it into the latents it starts from and denoise the picture
    # alone, while the others append it to the stream, at a size the image
    # pipeline reads as they encode it. Inpainting takes no reference image,
    # but some inpaint pipelines append the source image to the stream.
    references = (0 if uses_strength else len(ref_images)) + inpaint_references

    image_pipe.fit_to_resolution(
        width,
        height,
        references,
        input_name="inpaint source" if inpaint_source else "reference",
    )

    pipe_kwargs = {
        "prompt": prompt,
        "height": height,
        "width": width,
        "num_inference_steps": int(steps),
        "generator": torch.manual_seed(used_seed),
    }

    # Asked of the pipeline in hand rather than of the model, which answers for
    # the family and not for what the load ended up building.
    if isinstance(pipe, ModularPipeline):
        if "guider" in pipe.component_names:
            guider_spec = pipe.get_component_spec("guider")
            pipe.update_components(
                guider=guider_spec.create(guidance_scale=max(float(cfg), 1.0))
            )
    else:
        # Standard pipelines take CFG as a call argument, named after what the
        # family scales, and refuse the one they don't declare.
        # Some models declare both, but were distilled to scale `guidance_scale`.
        call_params = signature(type(pipe).__call__).parameters
        cfg_argument = (
            "guidance_scale" if "guidance_scale" in call_params else "true_cfg_scale"
        )
        pipe_kwargs[cfg_argument] = float(cfg)

    if ref_images:
        if uses_strength:
            pipe_kwargs["image"] = ref_images[0]
            pipe_kwargs["strength"] = 1 - ref_image_strength
        else:
            pipe_kwargs[image_pipe.reference_input_name()] = ref_images

    if inpaint_source and lasso:
        mask = selection_to_mask(lasso, inpaint_source.size)
        pipe_kwargs.update(
            get_inpaint_kwargs(
                inpaint_source, mask, (width, height), int(inpaint_steps), int(steps)
            )
        )
    elif image_pipe.requires_mask_image():
        # Repaints everything, from the reference image or else from nothing.
        pipe_kwargs.setdefault("image", Image.new("RGB", (width, height)))
        pipe_kwargs["mask_image"] = Image.new("L", (width, height), 255)

    with BlockingTask.run(t("Please try again shortly, an image is being generated.")):
        try:
            image = call_pipe(pipe, pipe_kwargs)
        except UnicodeDecodeError:
            # A corrupted Triton cache can cause an UnicodeDecodeError.
            rmtree(Path.home() / ".triton", ignore_errors=True)
            image_pipe.forget_compiled()
            gr.Warning(t("Cleared Triton cache as it may be corrupted."), duration=6)

            gr.Info(t("Regenerating same image..."), duration=8)
            image = call_pipe(pipe, pipe_kwargs)

        image_pipe.remember_compiled()

        if inpaint_source and lasso:
            image = keep_outside_region(inpaint_source, image, lasso, mask)
        elif edit_boxes:
            image = keep_outside_boxes(ref_images[0], image, edit_boxes)

        if inpaint_source and high_res_fix_factor:

            def denoise(region: Image.Image, region_mask: Image.Image) -> Image.Image:
                size = get_inpaint_size(image_pipe, region, model.family)
                image_pipe.fit_to_resolution(
                    *size, inpaint_references, input_name="inpaint source"
                )
                region_steps = high_res_fix_steps(int(steps))
                region_kwargs = get_inpaint_kwargs(
                    region,
                    region_mask,
                    size,
                    get_inpaint_steps(HIGH_RES_FIX_STRENGTH, region_steps),
                    region_steps,
                )
                region_kwargs["num_inference_steps"] = region_steps
                region_image = call_pipe(pipe, pipe_kwargs | region_kwargs)
                image_pipe.remember_compiled()

                return region_image

            image = high_res_fix(image, mask, high_res_fix_factor, denoise)

    output_image = OutputImage(image, output_dir, lora_name)
    output_image.embed_settings(model, prompt, used_seed, steps, cfg)
    output_image.save()

    # Opened from output file, for canvas to serve it as is.
    canvas.add(
        Doc([Layer(Image.open(output_image.path), source_file=output_image.path)])
    )

    return canvas, used_seed
