<!--
	Boxes over the displayed document of a canvas: a drag draws a new one, or
	moves or resizes one, which selects it. A click on a box shows its editor,
	whose fields are of the overlay using this layer, and a button to delete it.
	Chevrons flow to a box from where what moves to it was, which has a box too.
-->
<script lang="ts">
  import { IconButton } from "@gradio/atoms";
  import TrashIcon from "gradio_palette/TrashIcon.svelte";
  import { tick } from "svelte";
  import { BBOX_SCALE, percent, type Bbox } from "./composition";
  import MoveFlow from "./MoveFlow.svelte";
  import type { Box, BoxLayerProps, BoxPart, Gesture, Handle } from "./types";

  /** Edges resize with no visible handle: their cursor shows it. */
  const EDGES: Handle[] = ["n", "e", "s", "w"];
  const CORNERS: Handle[] = ["nw", "ne", "se", "sw"];

  /** Cursors of what moves or resizes a box, on hover and as it's dragged. */
  const CURSORS: Record<Gesture["kind"], string> = {
    move: "move",
    n: "ns-resize",
    s: "ns-resize",
    e: "ew-resize",
    w: "ew-resize",
    nw: "nwse-resize",
    se: "nwse-resize",
    ne: "nesw-resize",
    sw: "nesw-resize",
  };

  /** Pointer travel, in pixels, past which a press drags rather than clicks. */
  const DRAG_THRESHOLD = 4;

  /** Share of the view an editor takes at most: it goes where it's left below a box, else above. */
  const EDITOR_SHARE = 0.25;

  /** Height of a box caption, in pixels. */
  const CAPTION_HEIGHT = 18;

  let {
    boxes,
    ghosts = [],
    moved_image = null,
    locked,
    captions_inside,
    click_to_type = false,
    draw_tooltip,
    edit_tooltip,
    delete_tooltip,
    area,
    view,
    ondraw,
    onresize,
    ondelete,
    onswitch,
    fields,
    row,
  }: BoxLayerProps = $props();

  let overlay: HTMLElement;
  let overlay_height = $state(0);
  let editor: HTMLElement | undefined = $state();
  /** Index of the box pressed or drawn last, which Delete deletes. */
  let selected: number | null = $state(null);
  /** Does the editor of the selected box show? Not if it was only moved or resized. */
  let editing = $state(false);
  let gesture = $state<Gesture | null>(null);

  /** The overlay captures the pointer, so its cursor shows during a gesture. None if it draws. */
  const gesture_cursor = $derived(
    gesture && gesture.index !== null ? CURSORS[gesture.kind] : undefined,
  );

  /** Boxes, as a gesture moves or resizes one. */
  const shown_boxes: Box[] = $derived(boxes.map(as_dragged));

  /** Smallest last, so over the others: a click reaches each. */
  const stacked_ghosts = $derived(ghosts.toSorted((a, b) => surface(b.bbox) - surface(a.bbox)));

  // Gone once its box is, e.g. as user edits the raw caption.
  const selected_box = $derived(shown_boxes.find((box) => box.index === selected));

  function as_dragged(box: Box): Box {
    if (gesture?.index !== box.index || !gesture.moved) return box;

    const { part, bbox } = gesture;
    return part === "start" ? { ...box, start: bbox, subject: undefined } : { ...box, bbox };
  }

  /** Does the caption of a box go inside it, if only as the image has no room above? */
  function caption_inside([y0]: Bbox): boolean {
    return captions_inside || (y0 / BBOX_SCALE) * overlay_height < CAPTION_HEIGHT;
  }

  function inset([y0, x0, y1, x1]: Bbox): string {
    return [y0, BBOX_SCALE - x1, BBOX_SCALE - y1, x0].map(percent).join(" ");
  }

  /** Position of an image as the background of a box, to show there what another one frames of it. */
  function preview([y0, x0, y1, x1]: Bbox): string {
    const [height, width] = [y1 - y0, x1 - x0];
    // Percents of what the image exceeds the box by: none if it frames a whole side.
    const position = (offset: number, side: number): string =>
      `${(offset / (BBOX_SCALE - side || 1)) * 100}%`;
    const size = (side: number): string => `${(BBOX_SCALE / side) * 100}%`;

    return `${position(x0, width)} ${position(y0, height)} / ${size(width)} ${size(height)}`;
  }

  function surface([y0, x0, y1, x1]: Bbox): number {
    return (y1 - y0) * (x1 - x0);
  }

  /** Is there something in a box? One resized may be flat. */
  function has_area([y0, x0, y1, x1]: Bbox): boolean {
    return y0 < y1 && x0 < x1;
  }

  function clamp(value: number, min: number, max: number): number {
    return Math.min(Math.max(value, min), max);
  }

  /** Pointer as `[y, x]` in bbox scale, clamped to the image. */
  function point_at(event: PointerEvent): [number, number] {
    const rect = overlay.getBoundingClientRect();
    const scale = (offset: number, size: number): number =>
      clamp(Math.round((offset / size) * BBOX_SCALE), 0, BBOX_SCALE);

    return [
      scale(event.clientY - rect.top, rect.height),
      scale(event.clientX - rect.left, rect.width),
    ];
  }

  /** Box a gesture makes of the box at press, as pointer goes from `start` to `[y, x]`. */
  function dragged(kind: Gesture["kind"], bbox: Bbox, [sy, sx]: number[], [y, x]: number[]): Bbox {
    let [y0, x0, y1, x1] = bbox;

    if (kind === "move") {
      const dy = clamp(y - sy, -y0, BBOX_SCALE - y1);
      const dx = clamp(x - sx, -x0, BBOX_SCALE - x1);
      return [y0 + dy, x0 + dx, y1 + dy, x1 + dx];
    }

    if (kind.includes("n")) y0 = y;
    if (kind.includes("s")) y1 = y;
    if (kind.includes("w")) x0 = x;
    if (kind.includes("e")) x1 = x;

    // Dragged past the opposite side, it flips.
    return [Math.min(y0, y1), Math.min(x0, x1), Math.max(y0, y1), Math.max(x0, x1)];
  }

  /** Start drawing a box, or moving or resizing the one pressed. */
  function press(
    event: PointerEvent,
    kind: Gesture["kind"],
    box: Box | null,
    part: BoxPart = "end",
    ghost: number | null = null,
  ): void {
    if (event.button !== 0 || locked || gesture) return;

    // No focus change, text selection or image drag.
    event.preventDefault();
    event.stopPropagation();

    const start = point_at(event);
    const pressed = part === "start" ? box?.start : box?.bbox;
    const bbox = pressed ?? [start[0], start[1], start[0], start[1]];

    overlay.setPointerCapture(event.pointerId);
    // Its editor, if open, comes back once the gesture ends. The one of another box closes.
    if (box?.index !== selected) editing = false;
    selected = box?.index ?? null;
    gesture = {
      pointer: event.pointerId,
      kind,
      index: box?.index ?? null,
      part,
      ghost,
      client: [event.clientX, event.clientY],
      start,
      start_bbox: bbox,
      bbox,
      moved: false,
    };
  }

  function on_pointermove(event: PointerEvent): void {
    if (event.pointerId !== gesture?.pointer) return;

    const [cx, cy] = gesture.client;
    gesture.moved ||= Math.hypot(event.clientX - cx, event.clientY - cy) >= DRAG_THRESHOLD;
    if (gesture.moved) {
      gesture.bbox = dragged(gesture.kind, gesture.start_bbox, gesture.start, point_at(event));
    }
  }

  /**
		Apply the box drawn, moved or resized, or edit the box or ghost clicked. A
		box drawn empty adds nothing.
	*/
  function on_pointerup(event: PointerEvent): void {
    if (event.pointerId !== gesture?.pointer) return;

    const { index, part, ghost, bbox, moved } = gesture;
    gesture = null;
    if (locked) return;

    if (!moved) {
      selected = ghost ?? index;
      editing = true;
      if (ghost !== null) onswitch?.(ghost);
      if (click_to_type) focus_editor();
    } else if (index !== null) {
      onresize(index, bbox, part);
    } else if (has_area(bbox)) {
      selected = ondraw(bbox);
      editing = true;
      focus_editor();
    }
  }

  /** Focus the first field of the editor, if shown, to describe the element right away or go on. */
  async function focus_editor(): Promise<void> {
    await tick();
    const field = editor?.querySelector("textarea");
    field?.focus();
    field?.setSelectionRange(field.value.length, field.value.length);
  }

  function delete_selected(): void {
    if (locked || selected === null) return;

    ondelete(selected);
    selected = null;
  }

  function is_text_field(target: EventTarget | null): boolean {
    return (
      target instanceof HTMLElement &&
      (target.isContentEditable || ["INPUT", "TEXTAREA", "SELECT"].includes(target.tagName))
    );
  }

  /**
		Esc cancels the gesture, else unselects. Delete (or Backspace) deletes the
		selected element, if shown: not one of the other tool. On document, as Esc
		goes no further if it did something: on window, the canvas would leave
		fullscreen too.
	*/
  function on_document_keydown(event: KeyboardEvent): void {
    if (event.defaultPrevented || is_text_field(event.target)) return;

    if (event.key === "Escape") {
      if (gesture || selected_box) event.stopPropagation();
      if (gesture) gesture = null;
      else selected = null;
    } else if ((event.key === "Delete" || event.key === "Backspace") && selected_box) {
      event.preventDefault();
      // Else the gesture would go on, and apply to the element which takes the index.
      if (!gesture) delete_selected();
    }
  }

  /*
		A press in the canvas out of the overlay unselects, as Esc. Its target is
		tested: Svelte delegates `onpointerdown` to the app root, so a
		`stopPropagation` in the overlay or the editor comes too late for this
		listener.
	*/
  $effect(() => {
    const unselect = (event: PointerEvent): void => {
      if (!overlay.contains(event.target as Node)) selected = null;
    };
    area.addEventListener("pointerdown", unselect);
    return () => area.removeEventListener("pointerdown", unselect);
  });

  /**
		Keys typed in the editor stay in it, out of canvas and tool shortcuts, e.g.
		Space or F. Esc leaves it. Delete still deletes the box, if a click on it
		focused its text.
	*/
  function on_editor_keydown(event: KeyboardEvent): void {
    event.stopPropagation();

    if (click_to_type && event.key === "Delete") {
      event.preventDefault();
      delete_selected();
      return;
    }
    if (event.key !== "Escape") return;

    (event.target as HTMLElement).blur();
    selected = null;
  }

  /** Below the box, else above it, else inside it at its bottom, and within what is in view. */
  function editor_position([y0, x0, y1]: Bbox): Record<"top" | "bottom" | "left", string | null> {
    const [top, left, bottom, right] = view;
    const room = (bottom - top) * EDITOR_SHARE;
    const below = y1 <= bottom - room;
    const above = !below && y0 >= top + room;

    return {
      top: below ? percent(Math.max(top, y1)) : null,
      bottom: below ? null : percent(BBOX_SCALE - Math.min(bottom, above ? y0 : y1)),
      left: `max(${percent(left)}, min(${percent(x0)}, ${percent(right)} - var(--editor-width)))`,
    };
  }
</script>

<svelte:document onkeydown={on_document_keydown} />

<!-- svelte-ignore a11y_no_static_element_interactions -->
<div
  class="overlay"
  class:locked
  title={draw_tooltip}
  style:cursor={gesture_cursor}
  style:--caption-height="{CAPTION_HEIGHT}px"
  style:--view-width={percent(view[3] - view[1])}
  bind:this={overlay}
  bind:clientHeight={overlay_height}
  onpointerdown={(event) => press(event, "se", null)}
  onpointermove={on_pointermove}
  onpointerup={on_pointerup}
  onpointercancel={() => (gesture = null)}
>
  {#snippet handles(box: Box, part: BoxPart)}
    <!-- Corners last, over the ends of edges. -->
    {#each EDGES as edge (edge)}
      <div
        class="edge {edge}"
        style:cursor={CURSORS[edge]}
        onpointerdown={(event) => press(event, edge, box, part)}
      ></div>
    {/each}
    {#each CORNERS as corner (corner)}
      <div
        class="handle {corner}"
        style:cursor={CURSORS[corner]}
        onpointerdown={(event) => press(event, corner, box, part)}
      ></div>
    {/each}
  {/snippet}

  {#snippet caption_in(text: string, bbox: Bbox)}
    {#if text}
      <span class="caption" class:inside={caption_inside(bbox)}>{text}</span>
    {/if}
  {/snippet}

  <!-- What moves to a box, if anything, once user moves or resizes it. -->
  {#snippet moved_preview({ bbox, start, subject = start }: Box)}
    {#if moved_image && subject && `${bbox}` !== `${start}` && has_area(subject)}
      <div
        class="preview"
        style:background="url({JSON.stringify(moved_image.url)}) {preview(subject)} white"
      ></div>
    {/if}
  {/snippet}

  <!--
		Under the boxes edited. Those which ignore clicks have no caption, not to
		clutter the image next to the ones edited.
	-->
  {#each stacked_ghosts as box (box.index)}
    {@const { index, bbox, caption } = box}
    <div
      class="box ghost"
      class:faint={!onswitch}
      class:clickable={onswitch}
      style:inset={inset(bbox)}
      title={edit_tooltip}
      onpointerdown={(event) => press(event, "se", null, "end", index)}
    >
      {@render moved_preview(box)}
      {#if caption && onswitch}
        <span class="caption inside">{caption}</span>
      {/if}
    </div>
  {/each}

  {#each shown_boxes as { index, bbox, start } (index)}
    {#if start}
      <MoveFlow {start} end={bbox} />
    {/if}
  {/each}

  {#each shown_boxes as box (box.index)}
    {#if box.start}
      <div
        class="box start"
        class:selected={box.index === selected}
        style:inset={inset(box.start)}
        title={editing && box.index === selected ? "" : edit_tooltip}
        onpointerdown={(event) => press(event, "move", box, "start")}
      >
        {@render caption_in(box.caption, box.start)}
        {@render handles(box, "start")}
      </div>
    {/if}
    <!-- As its editor shows, empty title hides the edit and draw tooltips. -->
    <div
      class="box"
      class:selected={box.index === selected}
      style:inset={inset(box.bbox)}
      title={editing && box.index === selected ? "" : edit_tooltip}
      onpointerdown={(event) => press(event, "move", box)}
    >
      {@render moved_preview(box)}
      <!-- The one of a move is on what it describes, where it starts. -->
      {#if !box.start}
        {@render caption_in(box.caption, box.bbox)}
      {/if}
      {@render handles(box, "end")}
    </div>
  {/each}

  {#if gesture && gesture.index === null && gesture.moved}
    <div class="box draft" style:inset={inset(gesture.bbox)}></div>
  {/if}

  {#if selected_box && editing && !gesture}
    {@const { index, bbox } = selected_box}
    {@const position = editor_position(bbox)}
    <!-- Empty title hides the draw tooltip. Wheel scrolls its text, not zooms the canvas. -->
    <div
      class="editor"
      bind:this={editor}
      title=""
      style:top={position.top}
      style:bottom={position.bottom}
      style:left={position.left}
      onpointerdown={(event) => event.stopPropagation()}
      onwheel={(event) => event.stopPropagation()}
      onkeydown={on_editor_keydown}
    >
      {@render fields?.(index)}
      <div class="row">
        {@render row(index)}
        <div class="delete">
          <IconButton Icon={TrashIcon} label={delete_tooltip} onclick={delete_selected} />
        </div>
      </div>
    </div>
  {/if}
</div>

<style>
  .overlay {
    /* Lines of about 60 characters, comfortable to read and write, within the view. */
    --editor-width: min(28rem, var(--view-width));
    --handle-size: 8px;
    position: absolute;
    inset: 0;
    /* Over the selection of select tools. */
    z-index: 2;
    cursor: crosshair;
    touch-action: none;
    user-select: none;
  }

  .overlay.locked {
    pointer-events: none;
  }

  /*
		Neutral, so the image comes first. Dark edges keep the border visible
		on light images, at a 3:1 contrast at least.
	*/
  .box {
    --border-width: 2px;
    --box-color: #f4f4f5;
    --box-text-color: #18181b;
    --edge-shadow: rgb(0 0 0 / 0.5);
    position: absolute;
    box-sizing: border-box;
    border: var(--border-width) solid var(--box-color);
    box-shadow:
      0 0 0 1px var(--edge-shadow),
      inset 0 0 0 1px var(--edge-shadow);
    cursor: move;
  }

  /* Darker, as what is hovered elsewhere, but what user describes stays clear. */
  .box:is(:hover, .selected) {
    background: rgb(0 0 0 / 0.1);
  }

  /* A press through it draws. */
  .box.ghost {
    pointer-events: none;
  }

  /* A drag from it still draws. Inherited, as a locked overlay gets no press. */
  .box.clickable {
    cursor: pointer;
    pointer-events: inherit;
  }

  .box.faint {
    opacity: 0.7;
  }

  /* Dashed, as not yet added: solid once it is. */
  .box.draft {
    border-style: dashed;
    pointer-events: none;
  }

  /* Under every box, and see-through: user sees what it will cover, and that it's no result. */
  .preview {
    position: absolute;
    inset: calc(-1 * var(--border-width));
    z-index: -1;
    opacity: 0.85;
    pointer-events: none;
  }

  /*
		On the box, as its tab: it hides none of the text the box frames. It
		overlaps the border and shares its dark edges, so no seam shows as
		fractional box positions round, e.g. once zoomed. Its edges stop at the
		border, so none crosses it.
	*/
  .caption {
    position: absolute;
    bottom: 100%;
    left: calc(-1 * var(--border-width));
    box-sizing: border-box;
    /*
			Half the box at most, so the caption of a box next to it shows too,
			but about 13 characters at least to tell it apart, and 40 at most.
		*/
    max-width: clamp(8em, calc(50% + var(--border-width)), 20em);
    height: calc(var(--caption-height) + var(--border-width));
    overflow: hidden;
    border-radius: var(--radius-xs) var(--radius-xs) 0 0;
    padding: 0 var(--spacing-xs);
    background: var(--box-color);
    box-shadow: 0 0 0 1px var(--edge-shadow);
    color: var(--box-text-color);
    font-size: var(--text-xs);
    line-height: var(--caption-height);
    white-space: nowrap;
    text-overflow: ellipsis;
    clip-path: polygon(
      -1px -1px,
      calc(100% + 1px) -1px,
      calc(100% + 1px) calc(100% - var(--border-width)),
      100% calc(100% - var(--border-width)),
      100% 100%,
      0 100%,
      0 calc(100% - var(--border-width)),
      -1px calc(100% - var(--border-width))
    );
  }

  /*
		In the top left corner of the box, against the border: they look as one, so
		only its right and bottom have a dark edge.
	*/
  .caption.inside {
    bottom: auto;
    top: 0;
    left: 0;
    height: var(--caption-height);
    border-radius: 0 0 var(--radius-xs) 0;
    padding-left: 0;
    box-shadow: 1px 1px 0 var(--edge-shadow);
    clip-path: none;
  }

  /* Centered on the border, whichever sides it's set from. */
  .edge,
  .handle {
    position: absolute;
    margin: calc(var(--handle-size) / -2 - 1px);
    /* Over every caption, of their box or another: a press on a border resizes. */
    z-index: 1;
  }

  .handle {
    width: var(--handle-size);
    height: var(--handle-size);
  }

  /* Shown on the box hovered or selected: any box resizes. Neutral as the box. */
  .box:is(:hover, .selected) > .handle {
    border: 1px solid var(--edge-shadow);
    border-radius: 50%;
    background: white;
    box-shadow: 0 1px 2px rgb(0 0 0 / 0.4);
  }

  .nw,
  .n,
  .ne {
    top: 0;
  }

  .sw,
  .s,
  .se {
    bottom: 0;
  }

  .nw,
  .w,
  .sw {
    left: 0;
  }

  .ne,
  .e,
  .se {
    right: 0;
  }

  .n,
  .s {
    left: 0;
    right: 0;
    height: var(--handle-size);
  }

  .w,
  .e {
    top: 0;
    bottom: 0;
    width: var(--handle-size);
  }

  /* As the color picker it opens. */
  .editor {
    position: absolute;
    /* Over the edges and handles of every box: a press in it edits, never resizes. */
    z-index: 2;
    display: flex;
    flex-direction: column;
    box-sizing: border-box;
    width: var(--editor-width);
    margin-block: var(--spacing-md);
    border: 1px solid var(--border-color-primary);
    border-radius: var(--radius-md);
    background: var(--block-background-fill);
    box-shadow: var(--shadow-drop-lg);
    /* Added to the padding of its fields and row, the same all around. */
    padding: var(--spacing-sm) var(--spacing-xl);
    cursor: auto;
    user-select: text;
    animation: appear 0.12s ease-out;
  }

  @keyframes appear {
    from {
      opacity: 0;
      translate: 0 var(--spacing-xs);
    }
  }

  @media (prefers-reduced-motion: reduce) {
    .editor {
      animation: none;
    }
  }

  .row {
    display: flex;
    align-items: center;
    gap: var(--spacing-sm);
    padding-block: var(--spacing-md);
  }

  /* The field of an editor in one row is padded already. */
  .row:has(> :global(textarea)) {
    padding-block: 0;
  }

  .delete {
    margin-left: auto;
  }

  /* As large as the "+" of the palette, its icon as the canvas toolbar ones. */
  .delete :global(.icon-button) {
    box-sizing: border-box;
    width: var(--size-6);
    height: var(--size-6);
  }

  .delete :global(.icon-button > div) {
    width: 18px;
    height: 18px;
  }
</style>
