/**
 * Tool host a canvas gives its tools, as gradio_canvas defines it (see its
 * `host.ts`): this component asks for it on window, or waits for it to mount.
 */

export const HOST_EVENT = "canvas-host";
export const REQUEST_EVENT = "canvas-host-request";

/** Part of an element in view: its top, left, bottom and right, in fractions of the element size. */
export type View = readonly [number, number, number, number];

/**
 * Emits "tool-change" as user selects a tool, "thumb-click" as user clicks a
 * thumbnail, even the one of the displayed document, and "view-change" as `view`
 * changes.
 */
export interface CanvasHost extends EventTarget {
  readonly id: number;
  /** Element holding the displayed document, sized to its image: overlays go in it. */
  readonly doc_el: HTMLElement;
  /** Base layer of the displayed document. */
  readonly image: HTMLImageElement;
  /** Canvas area, toolbars included. */
  readonly area: HTMLElement;
  /** Part of `doc_el` in view, once zoomed: overlays keep their controls in it. */
  readonly view: View;
  tool: number | null;
  /** Whether the active tool covers the displayed document, e.g. with another image. */
  covered: boolean;
  /** A `blank` tool edits a blank document, the displayed image fitted in it. */
  add_tool(id: number, button: HTMLElement, blank?: boolean): void;
}

/** Call `attach` with the host of a canvas, once it's mounted. */
export function find_host(canvas_id: number, attach: (host: CanvasHost) => void): () => void {
  const on_host = (event: Event): void => {
    const host = (event as CustomEvent<CanvasHost>).detail;
    if (host.id === canvas_id) attach(host);
  };

  window.addEventListener(HOST_EVENT, on_host);
  window.dispatchEvent(new CustomEvent(REQUEST_EVENT, { detail: { canvas_id, resolve: attach } }));

  return () => window.removeEventListener(HOST_EVENT, on_host);
}
