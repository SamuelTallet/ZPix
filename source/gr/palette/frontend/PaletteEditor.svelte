<!--
	Colors of a palette, as swatches: a click on one opens a picker, which
	applies the color once closed. A "+" button adds one, up to `max`, and opens
	its picker.

	The picker is a popover, in the top layer: no overflow clips it, e.g. a
	canvas around an element editor.
-->
<script lang="ts">
  import { onDestroy, onMount, tick } from "svelte";
  import { on_close_picker } from "./close_picker";
  import { hex_to_hsv, hsv_to_hex, is_near_white, type Hsv } from "./color";
  import ColorPicker from "./ColorPicker.svelte";
  import type { PaletteEditorProps } from "./types";

  /** Color a "+" adds, until user picks another one. Vivid: the hue slider changes it. */
  const NEW_COLOR = "#3B82F6";

  /** Gap between the picker and the swatches, and the viewport edge. */
  const MARGIN = 6;

  let { colors, max, onchange, labels }: PaletteEditorProps = $props();

  let palette: HTMLElement;
  let popover: HTMLElement;
  /** Index of the color being picked. */
  let picking: number | null = $state(null);
  let draft: Hsv = $state([0, 0, 1]);
  let canceled = false;

  // The color being picked shows as picked so far.
  const shown = $derived(
    picking === null || picking >= colors.length ? colors : colors.with(picking, hsv_to_hex(draft)),
  );

  /** Open the picker of a color, above all the swatches, else below them, within the viewport. */
  async function open(index: number): Promise<void> {
    apply();
    picking = index;
    draft = hex_to_hsv(colors[index]);
    canceled = false;
    popover.togglePopover(true);
    // Sized once the picker renders.
    await tick();

    const { left } = palette.children[index].getBoundingClientRect();
    const { top: palette_top, bottom: palette_bottom } = palette.getBoundingClientRect();
    const { offsetWidth: width, offsetHeight: height } = popover;
    const above = palette_top - MARGIN - height;
    const top = above >= MARGIN ? above : palette_bottom + MARGIN;

    popover.style.top = `${Math.max(MARGIN, Math.min(top, innerHeight - MARGIN - height))}px`;
    popover.style.left = `${Math.max(MARGIN, Math.min(left, innerWidth - MARGIN - width))}px`;
  }

  async function add(): Promise<void> {
    onchange([...colors, NEW_COLOR]);
    await tick();
    open(colors.length - 1);
  }

  /** Apply the color picked, unless canceled, and stop picking it. */
  function apply(): void {
    if (picking === null) return;

    const index = picking;
    picking = null;
    // Gone if an event shortened the palette meanwhile.
    if (canceled || index >= colors.length) return;

    const color = hsv_to_hex(draft);
    if (color !== colors[index]) onchange(colors.with(index, color));
  }

  // Gone with its picker open, e.g. as a canvas press closes an element editor: no
  // toggle event, yet closed as well.
  onDestroy(apply);

  // Before new colors come, e.g. of a prompt recovered: the draft would replace one of them.
  onMount(() =>
    on_close_picker(() => {
      if (picking === null) return false;

      canceled = true;
      popover.hidePopover();
      return true;
    }),
  );

  /** As the picker closes: before a click that closed it opens another one. */
  function on_beforetoggle(event: ToggleEvent): void {
    if (event.newState === "closed") apply();
  }

  function remove(): void {
    if (picking === null) return;

    const index = picking;
    picking = null;
    popover.hidePopover();
    onchange(colors.toSpliced(index, 1));
  }

  /**
   * Esc closes the picker, natively, and goes no further, e.g. to an editor it
   * would close. Captured on document: a press between the controls of the
   * picker leaves none focused.
   */
  function on_document_keydown(event: KeyboardEvent): void {
    if (event.key === "Escape" && picking !== null) event.stopPropagation();
  }
</script>

<svelte:document onkeydowncapture={on_document_keydown} />

<div class="palette" bind:this={palette}>
  {#each shown as color, i (i)}
    <button
      class="swatch"
      class:picking={i === picking}
      class:near-white={is_near_white(color)}
      style:background={color}
      title={labels.edit}
      aria-label={color}
      onclick={() => open(i)}
    ></button>
  {/each}
  {#if colors.length < max}
    <!-- Drawn, not typed: same "+" whatever the system font. -->
    <button class="swatch add" title={labels.add} aria-label={labels.add} onclick={add}>
      <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
        <line x1="12" y1="5" x2="12" y2="19" />
        <line x1="5" y1="12" x2="19" y2="12" />
      </svg>
    </button>
  {/if}
</div>

<div class="popover" popover="auto" bind:this={popover} onbeforetoggle={on_beforetoggle}>
  {#if picking !== null}
    <ColorPicker color={draft} oninput={(color) => (draft = color)} onremove={remove} {labels} />
  {/if}
</div>

<style>
  .palette {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: var(--spacing-sm);
  }

  .swatch {
    width: var(--size-6);
    height: var(--size-6);
    border: none;
    border-radius: var(--radius-xs);
    padding: 0;
    cursor: pointer;
  }

  .swatch:focus-visible {
    outline: 2px solid var(--color-accent);
    outline-offset: 1px;
  }

  /* Told apart from the white block of the light theme. */
  :global(body:not(.dark)) .swatch.near-white {
    box-shadow: inset 0 0 0 1px var(--border-color-primary);
  }

  /* As a selected thumbnail of the canvas. */
  .swatch.picking {
    outline: 2px solid var(--body-text-color);
    outline-offset: 0;
  }

  /* A color wheel: adds a color, whatever the palette holds. */
  .add {
    background: conic-gradient(#dd5054, #e9d016, #4ba25b, #0e9cb9, #4667d5, #cf479d, #dd5054);
    color: white;
  }

  /* Darker, as the other buttons: a shade over the wheel, under the "+". */
  .add:hover {
    box-shadow: inset 0 0 0 100vmax rgb(0 0 0 / 0.15);
  }

  .add svg {
    display: block;
    width: 100%;
    height: 100%;
    filter: drop-shadow(0 0 1.5px rgb(0 0 0 / 0.9));
  }

  /* Placed by `open`, over the popover defaults centering it. Padded, for a press
	   aimed at a color of the edge not to reach what is around, e.g. a bounding box. */
  .popover {
    position: fixed;
    inset: auto;
    box-sizing: border-box;
    width: 17rem;
    margin: 0;
    border: 1px solid var(--border-color-primary);
    border-radius: var(--radius-md);
    background: var(--block-background-fill);
    box-shadow: var(--shadow-drop-lg);
    padding: var(--spacing-md);
    color: var(--body-text-color);
  }
</style>
