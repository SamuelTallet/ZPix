# Gradio Canvas

A custom component displaying documents one at a time, with thumbnails of all of them, and hosting tools to edit the displayed one, e.g. [select tools](../select_tools/README.md).

```python
from gradio_canvas import Canvas, CanvasValue, DocEvent

canvas = Canvas(
    [image],  # PIL images or documents
    tools=[[lasso]],
    placeholder="Drop an image",
    height="80vh",
)

next_btn.click(lambda c: c.select_next_doc(), canvas, canvas)
canvas.doc_deleted(lambda e: print(f"Deleted {e.path}"), None, None)
```

## Value

A document (`Doc`) is a stack of layers (`Layer`), from the base one up. A layer holds a PIL image, and is `imported` if it comes from outside the session, e.g. dropped by user.

Listeners get a `CanvasValue`, holding the documents (`docs`) and the index of the displayed one (`index`). Its methods add, delete or display documents. Listeners may return it, or a list of documents or images, the last one displayed.

## Events

- `change` (by user or by a listener), `input` (by user only).
- `select`, `doc_added`, `doc_deleted`, `doc_dropped`, `thumb_click`: pass a `DocEvent`, with the `index` and `path` of the document.
- `tool_selected`: passes a `ToolEvent`, whose `tool` is None if user unselected it.
- `empty` (last document deleted), `filled` (first one added).

## Tools

`tools` is a list of tool groups, e.g. `[[lasso, brush], [eraser]]`. User selects one tool at a time, the first one at start. To write a tool, see [`host.ts`](frontend/host.ts).

## Development

Requires Node.js 24.

- `build.ps1 -Target whl -Component canvas` (at project root) builds the wheel ZPix installs from `wheels` directory. Rebuild after any component change.
- `npm run check --prefix source\gr\canvas\frontend` checks the frontend. `npm run format`, with the same prefix, formats it.
- The hot reload demo runs from project root, in PowerShell:

  ```powershell
  $env:GRADIO_ANALYTICS_ENABLED = "False"
  .venv\Scripts\gradio.exe cc dev source\gr\canvas\demo\app.py --component-directory source\gr\canvas
  ```

On Gradio update, pin `svelte` in `frontend/package.json` to the version Gradio's frontend uses, then rebuild the wheel.
