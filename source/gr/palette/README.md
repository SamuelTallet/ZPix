# Gradio Palette

Custom component showing colors as swatches, each edited with a picker.

```python
from gradio_palette import Palette

palette = Palette(
    ["#1B1B2F", "#E43F5A"],
    max_colors=16,
    label="Palette",
    add_tooltip="Add a color",
    edit_tooltip="Edit or remove this color",
    pick_tooltip="Pick a color from an image",
    remove_tooltip="Remove this color",
    hex_tooltip="Switch to hexadecimal",
    rgb_tooltip="Switch to RGB",
    rgb_label="RGB",
    red_tooltip="Red",
    green_tooltip="Green",
    blue_tooltip="Blue",
)
```

Value is the list of colors, as `#RRGGBB` (uppercase).

Events: `change` (whatever changed the colors), `input` (user changed them).

`PaletteEditor.svelte`, the swatches and their picker, is exported for other components, e.g. the prompt edits the palette of a composition element with it. They depend on this frontend as `file:../../palette/frontend`.

## Development

Requires Node.js 24.

- `build.ps1 -Target whl -Component palette` (at project root) builds the wheel ZPix installs from `wheels` directory. Rebuild after any component change. The prompt bundles `PaletteEditor.svelte`: rebuild it too, with `-Component palette,prompt`.
- `npm run check --prefix source\gr\palette\frontend` checks the frontend with svelte-check, Oxlint and Oxfmt.
- `npm run format --prefix source\gr\palette\frontend` formats it with Oxfmt.

On Gradio update, pin `svelte` in `frontend/package.json` to the version Gradio's frontend uses, then rebuild the wheel.
