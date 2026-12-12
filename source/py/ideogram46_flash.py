"""Custom Ideogram 4.6 self-attention on the FlashAttention-2 (FA2) kernel."""

import weakref

import torch
import torch.nn.functional as F
from diffusers.models.transformers.transformer_ideogram4_6 import (
    Ideogram46Attention,
    Ideogram46AttnProcessor,
    _rotate_half,
)
from diffusers.modular_pipelines.modular_pipeline import ModularPipeline
from diffusers.pipelines.pipeline_utils import DiffusionPipeline


class KeepLayout:
    """Where a key-padding mask keeps the tokens, laid out for the varlen kernel."""

    def __init__(self, keep: torch.Tensor):
        lengths = keep.sum(dim=1, dtype=torch.int32)

        self.indices = keep.flatten().nonzero().flatten()
        self.cu_seqlens = F.pad(lengths.cumsum(0, dtype=torch.int32), (1, 0))
        self.max_seqlen = int(lengths.max())


class Ideogram46FlashAttnProcessor:
    """A custom Ideogram 4.6 self-attention processor built on the FA2 kernel.

    Diffusers' `flash` backend refuses any attn_mask, so we bypass the dispatcher.
    The transformer's mask is block-diagonal over segment ids, and its pipelines
    give each sample a single segment, left-padded with -1: the valid tokens attend
    to one another, the padding only to itself. So it is read as a key-padding mask:
    with no padding, plain flash; otherwise varlen, which unpads the valid tokens
    and leaves the padding at zero. The padding never reaches a valid token and its
    output is dropped, so the image tokens match SDPA (bf16 rounding only). Any
    other mask, or a dtype the kernel can't take, falls back to the stock processor.
    """

    # Read by `set_attention_backend()`, which walks every attention module: the
    # backend it sets reaches the stock processor below, the kernel here having no
    # use for it.
    _attention_backend = None
    _parallel_config = None

    def __init__(self, flash_attn_func, flash_attn_varlen_func, pad_input):
        self.flash_attn_func = flash_attn_func
        self.flash_attn_varlen_func = flash_attn_varlen_func
        self.pad_input = pad_input
        self.stock = Ideogram46AttnProcessor()

        # Every block of a pass shares one mask, so it is read once: the reading
        # serves for as long as that mask lives, the reference not keeping it
        # alive.
        self.mask_ref: weakref.ref[torch.Tensor] | None = None
        self.layout: KeepLayout | bool | None = None

    def read_mask(self, attention_mask: torch.Tensor) -> KeepLayout | bool:
        """Read the mask as a key-padding one: `True` if it keeps every token,
        a layout if it keeps some, `False` if it isn't one."""
        if self.mask_ref is not None and self.mask_ref() is attention_mask:
            assert self.layout is not None
            return self.layout

        # (B, 1, S, S). The image tokens come last, so the last token's segment
        # is the sample.
        keep = attention_mask[:, 0, -1, :] if attention_mask.ndim == 4 else None

        if keep is None or not torch.equal(
            attention_mask[:, 0], keep[:, :, None] == keep[:, None, :]
        ):
            layout = False
        elif bool(keep.all()):
            layout = True
        else:
            layout = KeepLayout(keep)

        self.mask_ref = weakref.ref(attention_mask)
        self.layout = layout

        return layout

    def __call__(
        self,
        attn: Ideogram46Attention,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor,
        image_rotary_emb: tuple[torch.Tensor, torch.Tensor],
    ) -> torch.Tensor:
        layout = self.read_mask(attention_mask)

        if layout is False or hidden_states.dtype not in (
            torch.float16,
            torch.bfloat16,
        ):
            self.stock._attention_backend = self._attention_backend
            self.stock._parallel_config = self._parallel_config

            return self.stock(attn, hidden_states, attention_mask, image_rotary_emb)

        heads = (attn.num_heads, attn.head_dim)
        query = attn.to_q(hidden_states).unflatten(-1, heads)
        key = attn.to_k(hidden_states).unflatten(-1, heads)
        value = attn.to_v(hidden_states).unflatten(-1, heads)

        query = attn.norm_q(query)
        key = attn.norm_k(key)

        # MRoPE in (B, S, H, D); cos/sin broadcast over the heads.
        cos, sin = image_rotary_emb
        cos = cos.unsqueeze(2)
        sin = sin.unsqueeze(2)
        query = (query * cos) + (_rotate_half(query) * sin)
        key = (key * cos) + (_rotate_half(key) * sin)

        # Norm weights kept in fp32 would widen the queries and keys, while the
        # kernel wants all three in the projections' dtype.
        query = query.to(value.dtype)
        key = key.to(value.dtype)

        # No softmax_scale: the kernel's default, head_dim**-0.5, is the stock
        # processor's.
        if layout is True:
            out = self.flash_attn_func(query, key, value, causal=False)
        else:
            # The same tokens are kept on both sides, so queries and keys share
            # their cumulated lengths.
            batch, seq_len = query.shape[:2]

            def unpad(x: torch.Tensor) -> torch.Tensor:
                return x.flatten(0, 1).index_select(0, layout.indices)

            out_u = self.flash_attn_varlen_func(
                unpad(query),
                unpad(key),
                unpad(value),
                layout.cu_seqlens,
                layout.cu_seqlens,
                layout.max_seqlen,
                layout.max_seqlen,
                causal=False,
            )
            out = self.pad_input(out_u, layout.indices, batch, seq_len)

        out = out.flatten(2, 3)

        return attn.to_out[0](out)


def install_ideogram46_flash_attn(
    pipe: DiffusionPipeline | ModularPipeline,
) -> None:
    """Install a custom FA2 processor onto every Ideogram 4.6 attention module.

    Raises:
        ImportError: If the `flash-attn` package is not installed, the
            caller is expected to fall back to stock SDPA processor.
    """
    from flash_attn import flash_attn_func, flash_attn_varlen_func
    from flash_attn.bert_padding import pad_input

    proc = Ideogram46FlashAttnProcessor(
        flash_attn_func, flash_attn_varlen_func, pad_input
    )

    for module in pipe.transformer.modules():
        if isinstance(module, Ideogram46Attention):
            module.set_processor(proc)
