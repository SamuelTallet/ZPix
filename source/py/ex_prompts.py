import json
from pathlib import Path

import gradio as gr

from source.py.image_model import ImageModel
from source.py.prompt_modes import PromptSchema

type ExamplePrompts = dict[PromptSchema, list[str]]
"""Example prompts by schema."""


def get_example_prompts(json_file: Path) -> ExamplePrompts:
    """Get example prompts from a JSON file."""
    prompts_by_schema = json.loads(
        json_file.read_text(encoding="utf-8"),
    )

    return {
        schema: [prompt["text"] for prompt in prompts]
        for schema, prompts in prompts_by_schema.items()
    }


def show_example_prompts(model: ImageModel, example_prompts: ExamplePrompts) -> dict:
    """Show the example prompts for the schema of a model, if any."""
    prompts = example_prompts.get(model.prompt_schema or "no_schema", [])

    return gr.update(samples=[[prompt] for prompt in prompts], visible=bool(prompts))
