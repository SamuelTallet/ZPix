"""Ideogram 4.6 text conditioning, kept to the text tokens.

The pipeline pads the text features over the whole stream, image tokens
included, and the transformer masks, normalizes and projects all of them at
every step. Only the text rows are kept here, and the transformer projects
them before scattering them back into the stream.
"""

from functools import wraps
from typing import Any  # noqa: TID251 (see TODO below)

import torch
from diffusers.models.transformers.transformer_ideogram4_6 import (
    LLM_TOKEN_INDICATOR,
)
from diffusers.modular_pipelines.modular_pipeline import (
    ModularPipeline,
    ModularPipelineBlocks,
    PipelineState,
)
from diffusers.modular_pipelines.modular_pipeline_utils import (
    InputParam,
    OutputParam,
)
from torch import nn

# The block state below is typed `Any`: Diffusers sets its attributes at runtime,
# after the block's inputs and outputs, and types it as `dict`.
# TODO: type block states without `Any`, e.g. with a Protocol per block.


class Ideogram46KeepTextRowsStep(ModularPipelineBlocks):
    """Keep only the rows of the packed text features that carry text."""

    model_name = "ideogram4_6"

    @property
    def description(self) -> str:
        return "Keeps only the text rows of the packed text features."

    @property
    def inputs(self) -> list[InputParam]:
        return [
            InputParam("prompt_embeds", required=True, type_hint=torch.Tensor),
            InputParam("indicator", required=True, type_hint=torch.Tensor),
        ]

    @property
    def intermediate_outputs(self) -> list[OutputParam]:
        return [
            OutputParam(
                "prompt_embeds",
                type_hint=torch.Tensor,
                description="Text rows of the packed text features.",
            )
        ]

    @torch.no_grad()
    def __call__(
        self, components: ModularPipeline, state: PipelineState
    ) -> tuple[ModularPipeline, PipelineState]:
        block_state: Any = self.get_block_state(state)
        text_rows = block_state.indicator == LLM_TOKEN_INDICATOR
        block_state.prompt_embeds = block_state.prompt_embeds[text_rows]
        self.set_block_state(state, block_state)

        return components, state


def create_ideogram46_text_rows_pipe(pipe: ModularPipeline) -> ModularPipeline:
    """Create the Ideogram 4.6 pipeline handing its transformer the text rows alone,
    without the edit's snapback.

    It shares the loaded components, so no weights load twice. Before any
    offloading hook, which then wraps the forward defined here and brings the
    weights to the GPU before it runs.
    """
    # A copy: the pipeline never hands out its own blocks.
    blocks = pipe.blocks

    # Snapback guesses from a change threshold which pixels an edit left alone,
    # and only when the first reference is exactly the output's size, rarely the
    # case here, whereas our lasso says exactly which pixels to keep, every time.
    blocks.sub_blocks.pop("snapback")

    for core in blocks.sub_blocks["denoise"].sub_blocks.values():
        steps = core.sub_blocks
        steps.insert(
            "keep_text_rows", Ideogram46KeepTextRowsStep(), list(steps).index("denoise")
        )

    text_rows_pipe = type(pipe)(blocks=blocks)
    text_rows_pipe.update_components(**pipe.components)
    project_text_rows(pipe.transformer)

    return text_rows_pipe


def project_text_rows(transformer: nn.Module) -> None:
    """Have the transformer project the text rows it is handed, then scatter them."""
    norm = transformer.get_submodule("llm_cond_norm")
    proj = transformer.get_submodule("llm_cond_proj")

    # Kept registered, so offloading still moves them.
    transformer.text_norm = norm
    transformer.text_proj = proj
    transformer.llm_cond_norm = nn.Identity()
    transformer.llm_cond_proj = nn.Identity()
    forward = transformer.forward

    # Wrapped, so the pipeline still reads the transformer's own arguments.
    @wraps(forward)
    def forward_text_rows(*args, encoder_hidden_states, indicator, **kwargs):
        text_rows = indicator == LLM_TOKEN_INDICATOR
        projected = proj(norm(encoder_hidden_states))
        scattered = projected.new_zeros(*text_rows.shape, projected.shape[-1])
        scattered[text_rows] = projected

        return forward(
            *args, encoder_hidden_states=scattered, indicator=indicator, **kwargs
        )

    transformer.forward = forward_text_rows
