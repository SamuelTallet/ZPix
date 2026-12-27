"""Palette Gradio custom component."""

from typing import Literal

from gradio.components.base import Component
from gradio.data_classes import GradioRootModel
from gradio.events import Events


class PaletteData(GradioRootModel):
    """Colors of the palette, as `#RRGGBB`."""

    root: list[str]


class Palette(Component):
    """
    Colors, as swatches: a click on one opens a picker of its saturation and
    value, hue, or hex or RGB code, with an eyedropper to take it from an image.
    It applies once closed. A "+" button adds one.
    """

    EVENTS = [Events.change, Events.input]  # noqa: RUF012 (Gradio API)

    data_model = PaletteData

    def __init__(
        self,
        value: list[str] | None = None,
        *,
        max_colors: int = 16,
        label: str | None = None,
        show_label: bool | None = None,
        add_tooltip: str = "Add a color",
        edit_tooltip: str = "Edit or remove this color",
        pick_tooltip: str = "Pick a color from an image",
        remove_tooltip: str = "Remove this color",
        hex_tooltip: str = "Switch to hexadecimal",
        rgb_tooltip: str = "Switch to RGB",
        rgb_label: str = "RGB",
        red_tooltip: str = "Red",
        green_tooltip: str = "Green",
        blue_tooltip: str = "Blue",
        visible: bool | Literal["hidden"] = True,
        elem_id: str | None = None,
        elem_classes: list[str] | str | None = None,
        render: bool = True,
    ):
        """
        Parameters:
            value: colors, as `#RRGGBB`.
            max_colors: most colors user can add.
            label: shown above the colors.
            show_label: if True, will display label.
            add_tooltip: tooltip of the "+" button adding a color.
            edit_tooltip: tooltip of a color, telling a click opens its picker.
            pick_tooltip: tooltip of the button of the picker taking its color from an image.
            remove_tooltip: tooltip of the button of the picker removing its color.
            hex_tooltip: tooltip of the button of the picker switching to a hex field.
            rgb_tooltip: tooltip of the button of the picker switching to RGB fields.
            rgb_label: text of this button while the picker shows RGB fields.
            red_tooltip: tooltip of the red field.
            green_tooltip: tooltip of the green field.
            blue_tooltip: tooltip of the blue field.
            visible: If False, component will be hidden. If "hidden", component will be visually hidden and not take up space in the layout but still exist in the DOM.
            elem_id: An optional string that is assigned as the id of this component in the HTML DOM.
            elem_classes: An optional list of strings that are assigned as the classes of this component in the HTML DOM.
            render: If False, component will not be rendered in the Blocks context. Gradio passes False to rebuild the component on a `gr.update`.
        """
        self.max_colors = max_colors
        self.add_tooltip = add_tooltip
        self.edit_tooltip = edit_tooltip
        self.pick_tooltip = pick_tooltip
        self.remove_tooltip = remove_tooltip
        self.hex_tooltip = hex_tooltip
        self.rgb_tooltip = rgb_tooltip
        self.rgb_label = rgb_label
        self.red_tooltip = red_tooltip
        self.green_tooltip = green_tooltip
        self.blue_tooltip = blue_tooltip

        super().__init__(
            value=value,
            label=label,
            show_label=show_label,
            visible=visible,
            elem_id=elem_id,
            elem_classes=elem_classes,
            render=render,
        )

    def preprocess(self, payload: PaletteData | None) -> list[str]:
        """
        Parameters:
            payload: the colors.
        Returns:
            Them as a {list} of `#RRGGBB` strings, empty if none.
        """
        return payload.root if payload else []

    def postprocess(self, value: list[str] | None) -> PaletteData:
        """
        Parameters:
            value: Expects colors as a {list} of `#RRGGBB` strings.
        Returns:
            Them, to show as swatches.
        """
        return PaletteData(value or [])

    def example_payload(self) -> list[str]:
        return ["#1B1B2F", "#E43F5A"]

    def example_value(self) -> list[str]:
        return ["#1B1B2F", "#E43F5A"]
