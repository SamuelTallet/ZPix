"""Ideogram 4.6 inpainting, assembled from the Diffusers Ideogram 4.6 modular
blocks.

Diffusers ships Ideogram 4.6 as text-to-image and edit only. Inpainting here is
an edit conditioned on the source image, so the model sees the region's context
clean, started from the source image, noised as much as strength spares, whose
latents outside the mask are reset, after each step, to the source image noised
to the next step's level, as Diffusers does for Qwen-Image. The transformer
never sees the mask.

The edit's snapback is left out: it guesses the region from what changed past a
threshold, keeping any change outside the lasso and undoing subtle ones inside,
where an inpaint knows its region. Pasting the source image back outside the
lasso restores what lies there, and only that.
"""

from typing import Any  # noqa: TID251 (see TODO below)

import torch
import torch.nn.functional as F
from diffusers.image_processor import VaeImageProcessor
from diffusers.modular_pipelines.ideogram4_6.before_denoise import (
    Ideogram46ImageConditionedPrepareAdditionalInputsStep,
    Ideogram46ImageConditionedPrepareLatentsStep,
    Ideogram46SetTimestepsStep,
    Ideogram46TextInputsStep,
)
from diffusers.modular_pipelines.ideogram4_6.decoders import Ideogram46DecodeStep
from diffusers.modular_pipelines.ideogram4_6.denoise import (
    Ideogram46AfterDenoiseStep,
    Ideogram46DenoiseStep,
    Ideogram46LoopAfterDenoiser,
    Ideogram46LoopBeforeDenoiser,
    Ideogram46LoopDenoiser,
)
from diffusers.modular_pipelines.ideogram4_6.encoders import (
    Ideogram46ImageConditionedTextEncoderStep,
    Ideogram46ReferenceImageEncoderStep,
)
from diffusers.modular_pipelines.modular_pipeline import (
    BlockState,
    ModularPipeline,
    ModularPipelineBlocks,
    PipelineState,
    SequentialPipelineBlocks,
)
from diffusers.modular_pipelines.modular_pipeline_utils import InputParam, OutputParam
from diffusers.modular_pipelines.qwenimage.before_denoise import get_timesteps
from diffusers.pipelines.pipeline_utils import DiffusionPipeline
from PIL import Image

from source.py.ideogram46_text import Ideogram46KeepTextRowsStep

# Block states below are typed `Any`: Diffusers sets their attributes at runtime,
# after the block's inputs and outputs, and types them as `dict`.
# TODO: type block states without `Any`, e.g. with a Protocol per block.


def pack_latents(latents: torch.Tensor, patch_size: int) -> torch.Tensor:
    """Pack latents, shaped (B, C, H, W), into image tokens, as the transformer
    reads them: the inverse of `Ideogram46AfterDenoiseStep`."""
    batch, channels, height, width = latents.shape
    grid_h, grid_w = height // patch_size, width // patch_size
    latents = latents.view(batch, channels, grid_h, patch_size, grid_w, patch_size)

    return latents.permute(0, 2, 4, 3, 5, 1).reshape(
        batch, grid_h * grid_w, channels * patch_size**2
    )


class Ideogram46InpaintPrepareLatentsStep(ModularPipelineBlocks):
    """Encode the source image at the generated image size, once, as both the
    reference the model reads and the latents it starts from, bring the mask
    image down to the image tokens, then skip the first steps, as much as
    strength spares, and noise the source image to the level of the first
    remaining one.
    """

    model_name = "ideogram4_6"

    @property
    def description(self) -> str:
        return (
            "Encode the source image as Ideogram 4.6 reference and image tokens,"
            " the mask as image tokens, truncate the schedule by strength and"
            " noise the source image."
        )

    @property
    def inputs(self) -> list[InputParam]:
        return [
            InputParam.template("image"),
            InputParam.template("mask_image"),
            InputParam.template("height", required=True),
            InputParam.template("width", required=True),
            InputParam.template("strength"),
            InputParam.template("num_inference_steps", default=12),
            InputParam("timesteps", required=True, type_hint=torch.Tensor),
            InputParam("latents", required=True, type_hint=torch.Tensor),
        ]

    @property
    def intermediate_outputs(self) -> list[OutputParam]:
        return [
            OutputParam(
                "reference_latents",
                type_hint=list,
                description="Normalized latents of the source image, as reference.",
            ),
            OutputParam(
                "source_latents",
                type_hint=torch.Tensor,
                description="Packed latents of the source image.",
            ),
            OutputParam(
                "mask",
                type_hint=torch.Tensor,
                description="Packed mask, 1 where to regenerate, 0 where to keep.",
            ),
            OutputParam("timesteps", type_hint=torch.Tensor),
            OutputParam("num_inference_steps", type_hint=int),
            OutputParam(
                "latents",
                type_hint=torch.Tensor,
                description="Source image latents, noised to start from.",
            ),
            OutputParam(
                "initial_noise",
                type_hint=torch.Tensor,
                description="Noise to blend the source image latents with.",
            ),
        ]

    @torch.no_grad()
    def __call__(
        self, components: ModularPipeline, state: PipelineState
    ) -> tuple[ModularPipeline, PipelineState]:
        block_state: Any = self.get_block_state(state)
        height, width = block_state.height, block_state.width
        noise = block_state.latents
        patch_size = components.patch_size
        pixels_per_token = components.vae_scale_factor * patch_size
        # A reference is read in coarser tokens than the image it conditions.
        pixels_per_reference_token = (
            components.vae_scale_factor * components.reference_patch_size
        )

        if height % pixels_per_reference_token or width % pixels_per_reference_token:
            raise ValueError(
                f"`height` ({height}) and `width` ({width}) must both be divisible"
                f" by {pixels_per_reference_token}: the source image is read as a"
                " reference at the generated image size."
            )

        image = block_state.image.convert("RGB")

        if image.size != (width, height):
            image = image.resize((width, height), Image.Resampling.LANCZOS)

        # Normalized as the reference encoder does, so one pass serves both.
        source_latents = Ideogram46ReferenceImageEncoderStep._encode_reference_image(
            image,
            components.vae,
            components.image_processor,
            patch_size,
            components._execution_device,
        )
        block_state.reference_latents = [source_latents]
        block_state.source_latents = (
            pack_latents(source_latents, patch_size)
            .to(noise)
            .repeat(noise.shape[0], 1, 1)
        )

        # Same processing as the Qwen-Image inpaint pipeline, down to the tokens.
        mask_processor = VaeImageProcessor(
            vae_scale_factor=pixels_per_token,
            do_normalize=False,
            do_binarize=True,
            do_convert_grayscale=True,
        )
        mask = mask_processor.preprocess(
            block_state.mask_image, height=height, width=width
        )
        mask = F.interpolate(
            mask,
            size=(height // pixels_per_token, width // pixels_per_token),
            mode="nearest",
        )

        # One token per position, broadcast over the channels:
        # (1, 1, H, W) -> (1, H * W, 1).
        block_state.mask = mask.flatten(2).transpose(1, 2).to(noise)

        block_state.timesteps, block_state.num_inference_steps = get_timesteps(
            components.scheduler, block_state.num_inference_steps, block_state.strength
        )
        block_state.initial_noise = noise
        block_state.latents = components.scheduler.scale_noise(
            block_state.source_latents,
            block_state.timesteps[:1].repeat(noise.shape[0]),
            noise,
        )

        self.set_block_state(state, block_state)
        return components, state


class Ideogram46LoopAfterDenoiserInpaint(ModularPipelineBlocks):
    """Reset the latents outside the mask to the source image, noised to the
    level of the next step."""

    model_name = "ideogram4_6"

    @property
    def description(self) -> str:
        return (
            "Step within the denoising loop that keeps Ideogram 4.6 latents outside"
            " the mask."
        )

    @property
    def inputs(self) -> list[InputParam]:
        return [
            InputParam(
                "mask",
                required=True,
                type_hint=torch.Tensor,
                description="Packed mask, 1 where to regenerate, 0 where to keep.",
            ),
            InputParam(
                "source_latents",
                required=True,
                type_hint=torch.Tensor,
                description="Packed latents of the source image.",
            ),
            InputParam(
                "initial_noise",
                required=True,
                type_hint=torch.Tensor,
                description="Noise to blend the source image latents with.",
            ),
        ]

    @property
    def intermediate_outputs(self) -> list[OutputParam]:
        return [OutputParam.template("latents")]

    @torch.no_grad()
    def __call__(
        self, components: ModularPipeline, block_state: Any, i: int, t: torch.Tensor
    ) -> tuple[ModularPipeline, BlockState]:
        kept = block_state.source_latents

        # Past the last step, latents are clean: so is the source image.
        if i < len(block_state.timesteps) - 1:
            kept = components.scheduler.scale_noise(
                kept,
                torch.tensor([block_state.timesteps[i + 1]]),
                block_state.initial_noise,
            )

        mask = block_state.mask
        block_state.latents = (1 - mask) * kept + mask * block_state.latents

        return components, block_state


def create_ideogram46_inpaint_blocks() -> SequentialPipelineBlocks:
    """Create the Ideogram 4.6 edit blocks, plus the mask, minus the snapback."""
    denoise = Ideogram46DenoiseStep.from_blocks_dict(
        {
            "before_denoiser": Ideogram46LoopBeforeDenoiser(),
            "denoiser": Ideogram46LoopDenoiser(),
            "after_denoiser": Ideogram46LoopAfterDenoiser(),
            "inpaint": Ideogram46LoopAfterDenoiserInpaint(),
        }
    )

    return SequentialPipelineBlocks.from_blocks_dict(
        {
            # Without the assistant turn: the reference continues the user's.
            "text_encoder": Ideogram46ImageConditionedTextEncoderStep,
            "input": Ideogram46TextInputsStep,
            "prepare_latents": Ideogram46ImageConditionedPrepareLatentsStep,
            "set_timesteps": Ideogram46SetTimestepsStep,
            "prepare_inpaint_latents": Ideogram46InpaintPrepareLatentsStep,
            "prepare_additional_inputs": (
                Ideogram46ImageConditionedPrepareAdditionalInputsStep
            ),
            # The transformer, shared with the loaded pipeline, projects the text
            # rows alone since `project_text_rows` set it up.
            "keep_text_rows": Ideogram46KeepTextRowsStep,
            "denoise": denoise,
            "after_denoise": Ideogram46AfterDenoiseStep,
            "decode": Ideogram46DecodeStep,
        }
    )


def create_ideogram46_inpaint_pipe(
    pipe: DiffusionPipeline | ModularPipeline,
) -> ModularPipeline:
    """Create the Ideogram 4.6 inpaint pipeline from the loaded Ideogram 4.6
    pipeline.

    It shares the loaded components (LoRA included), so no weights load twice.
    Of the same class, for the patch sizes it declares.
    """
    # Built from modular blocks by `create_ideogram46_text_rows_pipe`.
    if not isinstance(pipe, ModularPipeline):
        raise TypeError(f"Expected a modular Ideogram 4.6 pipeline, got {pipe}.")

    blocks = create_ideogram46_inpaint_blocks()
    inpaint_pipe = type(pipe)(blocks=blocks)
    inpaint_pipe.update_components(**pipe.components)

    # The components don't carry the configuration, e.g. the schedule's: the
    # loaded pipeline read it from the checkpoint, this one doesn't.
    inpaint_pipe.update_components(
        **{
            spec.name: pipe.config[spec.name]
            for spec in blocks.expected_configs
            if spec.name in pipe.config
        }
    )

    return inpaint_pipe
