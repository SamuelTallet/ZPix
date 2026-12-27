"""Trigger word helpers.

A raw caption gets the trigger word at the start of its description, or of its
high-level instruction.
"""

from collections.abc import Callable

import gradio as gr

from source.py.ideogram.prompt.caption import map_description
from source.py.prompt_modes import (
    IDEOGRAM_I2I,
    PromptSlot,
    PromptState,
    store_prompt,
)


def _map_prompts(
    prompt: str,
    prompt_state: PromptState,
    slot: PromptSlot,
    update: Callable[[str], str],
) -> tuple[str | dict, PromptState]:
    """Update the description of the shown prompt and of the stored ones of its
    schema. Those of other schemas are of other models.

    Empty ones are skipped, except the high-level instruction of Ideogram: user can
    leave it empty and only draw edits on the canvas, which need the trigger word.
    """
    for mode, content in prompt_state[slot.schema].items():
        stored_slot = PromptSlot(slot.schema, mode)

        if content["prompt"] or stored_slot == IDEOGRAM_I2I:
            prompt_state = store_prompt(
                prompt_state,
                stored_slot,
                {"prompt": map_description(content["prompt"], update)},
            )

    if not prompt and slot != IDEOGRAM_I2I:
        return gr.skip(), prompt_state

    return map_description(prompt, update), prompt_state


def update_trigger_word(
    trigger_words: list, prompt: str, prompt_state: PromptState, slot: PromptSlot
) -> tuple:
    """Update the trigger word in the prompts.

    Args:
        trigger_words: List of [previous, current] trigger words.
        prompt: Shown prompt.
        prompt_state: Prompts by schema, then mode.
        slot: Slot of the shown prompt.

    Returns:
        Tuple of (prompt, prompt state).
    """
    previous_tw, current_tw = trigger_words

    def update(description: str) -> str:
        # Removes the previous trigger word from start of the description.
        if previous_tw and description.startswith(previous_tw):
            description = description[len(previous_tw) :].lstrip()

        # Adds the current trigger word to start of the description.
        if current_tw:
            description = f"{current_tw} {description}"

        return description

    return _map_prompts(prompt, prompt_state, slot, update)


def remove_trigger_word(
    trigger_words: list, prompt: str, prompt_state: PromptState, slot: PromptSlot
) -> tuple:
    """Remove the current trigger word from the prompts.

    Args:
        trigger_words: List of [previous, current] trigger words.
        prompt: Shown prompt.
        prompt_state: Prompts by schema, then mode.
        slot: Slot of the shown prompt.

    Returns:
        Tuple of (empty trigger words list, prompt, prompt state).
    """
    _, current_tw = trigger_words

    def remove(description: str) -> str:
        # Removes the current trigger word from start of the description.
        if current_tw and description.startswith(current_tw):
            description = description[len(current_tw) :].lstrip()

        return description

    return [None, None], *_map_prompts(prompt, prompt_state, slot, remove)
