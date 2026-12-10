"""Ideogram 4.6 text conditioning, projected on the text tokens alone."""

import torch
from diffusers.modular_pipelines.modular_pipeline import ModularPipeline
from diffusers.pipelines.pipeline_utils import DiffusionPipeline
from torch import nn


class TextRowsProjection(nn.Module):
    """Normalize and project only the rows of the stream that carry text.

    The transformer is handed the text features padded over the whole stream,
    53248 wide per token, image tokens included. It zeroes the non-text rows,
    normalizes everything in float32 and projects it: at 2.4MP those copies
    peak at 5.6GB, for rows it multiplies by a zero mask right after.

    Rows left out stay zero, which the mask makes them anyway.
    """

    def __init__(self, norm: nn.Module, proj: nn.Module):
        super().__init__()
        self.norm = norm
        self.proj = proj

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        rows = features.any(dim=-1)
        projected = self.proj(self.norm(features[rows]))
        out = features.new_zeros(*features.shape[:-1], projected.shape[-1])
        out[rows] = projected

        return out


def install_ideogram46_text_rows(pipe: DiffusionPipeline | ModularPipeline) -> None:
    """Project the text features of the Ideogram 4.6 transformer row by row."""
    transformer = pipe.transformer
    transformer.llm_cond_proj = TextRowsProjection(
        transformer.llm_cond_norm, transformer.llm_cond_proj
    )
    transformer.llm_cond_norm = nn.Identity()
