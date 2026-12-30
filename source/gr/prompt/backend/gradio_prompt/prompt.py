"""Prompt Gradio custom component."""

from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Literal, NotRequired, Self, TypedDict

from gradio.blocks import Block
from gradio.components.base import Component, server
from gradio.context import Context
from gradio.data_classes import GradioRootModel
from gradio.events import EventData, Events
from gradio_canvas import Canvas


class PromptData(GradioRootModel):
    """The prompt."""

    root: str


class Element(TypedDict, total=False):
    """Element of an Ideogram composition: an object or a text."""

    type: str
    bbox: list[int]
    """`[y_min, x_min, y_max, x_max]`, from 0 to 1000, from the top left."""
    text: str
    desc: str
    color_palette: list[str]


class Composition(TypedDict):
    """Compositional deconstruction of an Ideogram caption."""

    background: str
    elements: list[Element]


ElementType = Literal["obj", "text"]
"""Type of an element: an object or a text."""


class PromptTool:
    """Tool of a canvas, whose button and overlay are the prompt's: it is no
    component, only what a canvas knows of its tools."""

    def __init__(self, canvas_id: int | None):
        # Canvas tells its tools apart by ID: unique among blocks.
        self._id = Context.id
        Context.id += 1
        self.canvas_id = canvas_id


class CompositionElementTool(PromptTool):
    """Tool drawing the elements of one type of a composition."""

    def __init__(self, canvas_id: int | None, element_type: ElementType):
        super().__init__(canvas_id)
        self.element_type: ElementType = element_type


class ElementToolLabels(TypedDict):
    """Labels of a tool."""

    enable: str
    """Tooltip of the tool button, while the tool isn't selected."""
    disable: str
    """Tooltip of the tool button, while the tool is selected."""
    draw: str
    """Shown over the image, e.g. to tell user how to frame an element."""


class ElementToolsLabels(TypedDict):
    """Labels of the composition element tools, and of the element editor."""

    obj_tool: ElementToolLabels
    """Of the tool drawing objects."""
    text_tool: ElementToolLabels
    """Of the tool drawing texts."""
    desc: str
    """Placeholder of the element description."""
    text: str
    """Placeholder of the text a text element renders."""
    add_color: str
    """Tooltip of the button adding a color to the palette of the element."""
    edit_color: str
    """Tooltip of a color of it."""
    pick_color: str
    """Tooltip of the button picking a color from an image."""
    remove_color: str
    """Tooltip of the button removing a color from it."""
    hex_color: str
    """Tooltip of the button showing a color as hex."""
    rgb_color: str
    """Tooltip of the button showing a color as RGB."""
    rgb_label: str
    """Text of this button while a color shows as RGB."""
    red: str
    """Tooltip of the red field of a color."""
    green: str
    """Tooltip of the green field of a color."""
    blue: str
    """Tooltip of the blue field of a color."""
    edit: str
    """Tooltip of the box of an element, telling a click edits it."""
    delete: str
    """Tooltip of the button deleting the element."""


DEFAULT_ELEMENT_TOOL_LABELS: ElementToolsLabels = {
    "obj_tool": {
        "enable": "Enable object boxes",
        "disable": "Disable object boxes",
        "draw": "Draw a box the size of the object",
    },
    "text_tool": {
        "enable": "Enable text boxes",
        "disable": "Disable text boxes",
        "draw": "Draw a box the size of the text",
    },
    "desc": "Detailed description...",
    "text": "Text to render...",
    "add_color": "Add a color",
    "edit_color": "Edit or remove this color",
    "pick_color": "Pick a color from an image",
    "remove_color": "Remove this color",
    "hex_color": "Switch to hexadecimal",
    "rgb_color": "Switch to RGB",
    "rgb_label": "RGB",
    "red": "Red",
    "green": "Green",
    "blue": "Blue",
    "edit": "Click to edit",
    "delete": "Remove this element",
}


class CompositionEvent(EventData):
    """Data of the `composition_edit` event."""

    def __init__(self, target: Block | None, data: Composition):
        super().__init__(target, data)
        self.composition: Composition = data
        """Composition as user edited it."""


class InstructionEntry(TypedDict):
    """Entry of a list of an Ideogram instruction.

    The official schema has no box here, yet the model follows them. Boxes in
    the other reference images, e.g. `reference_bbox_2`, may be there too.
    """

    type: str
    """Kind of change or of what is kept. The schema takes any."""
    desc: str
    bbox: NotRequired[list[int]]
    """Place in the image to generate, as the one of a composition element."""
    reference_bbox_1: NotRequired[list[int]]
    """Place in the first reference image, as well."""


class Instruction(TypedDict):
    """Lists of an Ideogram instruction caption, which describes an edit of
    reference images. Its high-level instruction is the value of the prompt."""

    content_change_instructions: list[InstructionEntry]
    content_that_stay_the_same: list[InstructionEntry]
    style_change_instructions: list[InstructionEntry]
    style_that_stay_the_same: list[InstructionEntry]


InstructionToolName = Literal[
    "object_add",
    "object_modify",
    "object_remove",
    "object_move",
    "character_add",
    "character_modify",
    "character_remove",
    "character_move",
    "text_add",
    "text_modify",
    "text_remove",
]
"""Name of an instruction tool: what it edits, and how."""


INSTRUCTION_TOOL_GROUPS: tuple[tuple[InstructionToolName, ...], ...] = (
    ("object_add", "object_modify", "object_remove", "object_move"),
    ("character_add", "character_modify", "character_remove", "character_move"),
    ("text_add", "text_modify", "text_remove"),
)
"""Instruction tools, by group in the canvas toolbar."""


class InstructionTool(PromptTool):
    """Tool drawing the entries of one type of an instruction."""

    def __init__(self, canvas_id: int | None, name: InstructionToolName):
        super().__init__(canvas_id)
        self.name: InstructionToolName = name


class InstructionLabels(TypedDict):
    """Labels of the instruction tools, and of the entry editor."""

    tools: dict[InstructionToolName, ElementToolLabels]
    desc: str
    """Placeholder of the text of an entry."""
    reference: str
    """Shown over the first reference image, to tell it from the displayed one."""
    edit: str
    """Tooltip of the box of an entry, telling a click edits it."""
    delete: str
    """Tooltip of the button deleting the entry."""


DEFAULT_INSTRUCTION_LABELS: InstructionLabels = {
    "tools": {
        "object_add": {
            "enable": "Add an object",
            "disable": "Disable tool",
            "draw": "Draw a box the size of the object to add",
        },
        "object_modify": {
            "enable": "Modify an object",
            "disable": "Disable tool",
            "draw": "Draw a box around the object to modify",
        },
        "object_remove": {
            "enable": "Remove an object",
            "disable": "Disable tool",
            "draw": "Draw a box around the object to remove",
        },
        "object_move": {
            "enable": "Move an object",
            "disable": "Disable tool",
            "draw": "Draw a box around the object to move and its shadow, then drag it to its new place",
        },
        "character_add": {
            "enable": "Add a character",
            "disable": "Disable tool",
            "draw": "Draw a box the size of the character to add",
        },
        "character_modify": {
            "enable": "Modify a character",
            "disable": "Disable tool",
            "draw": "Draw a box around the character to modify",
        },
        "character_remove": {
            "enable": "Remove a character",
            "disable": "Disable tool",
            "draw": "Draw a box around the character to remove",
        },
        "character_move": {
            "enable": "Move a character",
            "disable": "Disable tool",
            "draw": "Draw a box around the character to move and its shadow, then drag it to its new place",
        },
        "text_add": {
            "enable": "Add a text",
            "disable": "Disable tool",
            "draw": "Draw a box the size of the text to add",
        },
        "text_modify": {
            "enable": "Modify a text",
            "disable": "Disable tool",
            "draw": "Draw a box around the text to modify",
        },
        "text_remove": {
            "enable": "Remove a text",
            "disable": "Disable tool",
            "draw": "Draw a box around the text to remove",
        },
    },
    "desc": "Detailed description...",
    "reference": "Reference Image",
    "edit": "Click to edit",
    "delete": "Delete",
}


class InstructionEvent(EventData):
    """Data of the `instruction_edit` event."""

    def __init__(self, target: Block | None, data: Instruction):
        super().__init__(target, data)
        self.instruction: Instruction = data
        """Instruction as user edited it."""


class Prompt(Component):
    """
    Textbox to enter a prompt in, growing with its text. User recovers the
    prompt of an image ZPix generated by dropping the image onto it.

    A structured prompt has two representations: as fields, the textbox being
    one of them, or raw, in the textbox. A toggle button switches between them.

    Tools of a canvas, one per element type, edit the elements of an Ideogram
    composition: their bounding boxes over the image, description, text and
    palette. In edit mode, others edit the lists of an Ideogram instruction: the
    boxes of what to add, modify, remove and move, and their text.
    """

    EVENTS = [  # noqa: RUF012 (Gradio API)
        Events.change,
        Events.input,
        Events.clear,
        "repr_toggle",
        "composition_edit",
        "instruction_edit",
        "subject_search",
        "palette_closed",
    ]

    data_model = PromptData

    def __init__(
        self,
        value: str | None = None,
        *,
        label: str | None = None,
        placeholder: str | None = None,
        drop_tooltip: str | None = None,
        drop_elem_id: str | None = None,
        repr_toggle_label: str | None = None,
        show_raw_repr: bool = False,
        clear_label: str | None = None,
        bbox_tools: Sequence[ElementType] = (),
        edit_mode: bool = False,
        composition: Composition | None = None,
        canvas: Canvas | None = None,
        element_tool_labels: ElementToolsLabels = DEFAULT_ELEMENT_TOOL_LABELS,
        instruction: Instruction | None = None,
        reference_image: str | Path | None = None,
        subject_finder: Callable[[str, list[int]], list[int]] | None = None,
        instruction_labels: InstructionLabels = DEFAULT_INSTRUCTION_LABELS,
        elem_id: str | None = None,
        render: bool = True,
    ):
        """
        Parameters:
            value: prompt shown in the textbox.
            label: shown above the textbox.
            placeholder: shown in the textbox while it's empty.
            drop_tooltip: tooltip telling user they can drop an image, hidden over the textbox not to get in the way of typing.
            drop_elem_id: HTML ID of an element out of the prompt taking its drops too, with the same tooltip, e.g. a column of the fields the app fills from the prompt.
            repr_toggle_label: tooltip of the button switching between the prompt shown as fields and its value raw, which triggers the `repr_toggle` event. None hides the button.
            show_raw_repr: does the textbox show the value raw? Otherwise, while the toggle button is shown, it shows one field among others.
            clear_label: tooltip of the button clearing the prompt, which only triggers the `clear` event: the app tells what goes. None hides the button.
            bbox_tools: element types whose tool shows in the canvas toolbar. None in edit mode: an instruction has no composition.
            edit_mode: is the prompt an Ideogram instruction, which describes an edit of reference images? If so, the instruction tools show in the canvas toolbar.
            composition: composition the element tools edit while the textbox doesn't show the value raw. Raw, they edit the one of the caption in the textbox.
            canvas: canvas hosting the element tools, in a tool group of their own, and the instruction tools, in one per kind of what they edit.
            element_tool_labels: labels of the element tools and editor.
            instruction: instruction lists the instruction tools edit while the textbox, which holds the high-level instruction, doesn't show the value raw. Raw, they edit those of the caption in the textbox.
            reference_image: path of the first reference image, which the canvas shows while an instruction tool is active, stretched to the size of the image to generate.
            subject_finder: finds the subject a box frames, given the path of the reference image and the box, for the preview of a move to zoom on it. Returns a box. None previews all the box frames.
            instruction_labels: labels of the instruction tools and entry editor.
            elem_id: An optional string that is assigned as the id of this component in the HTML DOM.
            render: If False, component will not be rendered in the Blocks context. Gradio passes False to rebuild the component on a `gr.update`.

        Raises:
            ValueError: If there are bounding box tools in edit mode.
        """
        if edit_mode and bbox_tools:
            raise ValueError("bbox_tools must be empty in edit mode")

        self.placeholder = placeholder
        self.drop_tooltip = drop_tooltip
        self.drop_elem_id = drop_elem_id
        self.repr_toggle_label = repr_toggle_label
        self.show_raw_repr = show_raw_repr
        self.clear_label = clear_label
        self.bbox_tools = bbox_tools
        self.edit_mode = edit_mode
        self.composition = composition
        self.element_tool_labels = element_tool_labels
        self.instruction = instruction
        self.instruction_labels = instruction_labels
        self._subject_finder = subject_finder

        # Tools of the canvas, which the frontend finds by its ID.
        self._canvas = canvas
        self.canvas_id = canvas._id if canvas else None
        self.element_tools = [
            CompositionElementTool(self.canvas_id, "obj"),
            CompositionElementTool(self.canvas_id, "text"),
        ]
        self.instruction_tools = [
            [InstructionTool(self.canvas_id, name) for name in group]
            for group in INSTRUCTION_TOOL_GROUPS
        ]

        # Renders, hence after what the canvas needs.
        super().__init__(value=value, label=label, elem_id=elem_id, render=render)

        # Needs the cache of the component, hence after its init.
        self.reference_image = self.serve_static_file(reference_image)

    def render(self) -> Self:
        """Add the tools to the canvas along with the prompt. Not on init, which Gradio calls again on each update to rebuild the prompt."""
        super().render()

        if self._canvas:
            self._canvas.tools.append([*self.element_tools])
            self._canvas.tools.extend([*group] for group in self.instruction_tools)

        return self

    def get_config(self, cls: type[Block] | None = None) -> dict[str, object]:
        config = super().get_config(cls)
        config["canvas_id"] = self.canvas_id
        config["element_tool_ids"] = {
            tool.element_type: tool._id for tool in self.element_tools
        }
        config["instruction_tool_ids"] = {
            tool.name: tool._id for group in self.instruction_tools for tool in group
        }
        return config

    @server
    def find_subject(self, bbox: list[int]) -> list[int]:
        """Find the subject a box frames in the reference image."""
        if not self.reference_image or not self._subject_finder:
            return bbox

        return self._subject_finder(self.reference_image["path"], bbox)

    def preprocess(self, payload: PromptData | None) -> str:
        """
        Parameters:
            payload: the prompt.
        Returns:
            It as a {str}, empty if none.
        """
        return payload.root if payload else ""

    def postprocess(self, value: str | None) -> PromptData | None:
        """
        Parameters:
            value: Expects a prompt as a {str}.
        Returns:
            It, to show in the textbox.
        """
        return None if value is None else PromptData(value)

    def example_payload(self) -> str:
        return "A cat sleeping in the sun"

    def example_value(self) -> str:
        return "A cat sleeping in the sun"
