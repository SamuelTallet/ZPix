"""Ideogram 4 LoRA key format conversion."""

import re

from torch import Tensor

IDEOGRAM4_KOHYA_KEY = re.compile(
    r"lora_unet_layers_(?P<index>\d+)_"
    r"(?P<layer>attention_qkv|attention_o|feed_forward_w[123]|adaln_modulation)\."
)
"""Start of a Kohya Ideogram 4 LoRA key, its module path flattened."""

IDEOGRAM4_LAYERS = {
    "attention_qkv": "attention.qkv",
    "attention_o": "attention.o",
    "feed_forward_w1": "feed_forward.w1",
    "feed_forward_w2": "feed_forward.w2",
    "feed_forward_w3": "feed_forward.w3",
    "adaln_modulation": "adaln_modulation",
}
"""Ideogram 4 layers, mapped from their Kohya names to their original ones."""


def ideogram4_to_diffusers(state: dict[str, Tensor]) -> dict[str, Tensor]:
    """Spell a Kohya Ideogram 4 LoRA the way the Diffusers converter reads it.

    Diffusers converts Ideogram 4 LoRAs in the original model's dotted names,
    but leaves Kohya's flattened ones unmatched, so none of their layers load.
    Ideogram 4.6 keeps the layer names of Ideogram 4, so its LoRAs load too.

    Args:
        state: State dict of a LoRA.

    Returns:
        The same tensors, under dotted keys where they were flattened.
    """
    return {
        IDEOGRAM4_KOHYA_KEY.sub(
            lambda match: (
                f"diffusion_model.layers.{match['index']}."
                f"{IDEOGRAM4_LAYERS[match['layer']]}."
            ),
            key,
            count=1,
        ): tensor
        for key, tensor in state.items()
    }
