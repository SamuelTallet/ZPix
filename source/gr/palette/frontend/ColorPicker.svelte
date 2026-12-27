<!--
	Picks a color: saturation and value in an area, hue on a slider, as hex or RGB,
	or from an image with an eyedropper. Arrow keys move the focused handle, or
	change the focused RGB channel, Shift by larger steps. The hex field, or the red
	one, has the focus once shown: a cue it can be typed in.

	No preview: the swatch the picker opens from shows the color.
-->
<script module lang="ts">
  /** Shows RGB fields in place of the hex one: kept from a picker to the next. */
  let as_rgb = $state(false);
</script>

<script lang="ts">
  import { IconButton } from "@gradio/atoms";
  import {
    hex_to_hsv,
    hex_to_rgb,
    hsv_to_hex,
    normalized_hex,
    parsed_rgb,
    rgb_to_hex,
  } from "./color";
  import EyeDropper from "./EyeDropper.svelte";
  import PipetteIcon from "./PipetteIcon.svelte";
  import TrashIcon from "./TrashIcon.svelte";
  import type { ColorPickerProps } from "./types";

  let { color, oninput, onremove, labels }: ColorPickerProps = $props();

  const [hue, saturation, value] = $derived(color);
  const hex = $derived(hsv_to_hex(color));
  const rgb = $derived(hex_to_rgb(hex));

  let eyedropping = $state(false);

  function clamp(n: number, min = 0, max = 1): number {
    return Math.min(Math.max(n, min), max);
  }

  /** Pointer position in an element, from 0 to 1 along each axis. */
  function fractions(event: PointerEvent): [number, number] {
    const rect = (event.currentTarget as HTMLElement).getBoundingClientRect();
    return [
      clamp((event.clientX - rect.left) / rect.width),
      clamp((event.clientY - rect.top) / rect.height),
    ];
  }

  /** Follow pointer while pressed, from the press on. */
  function drag(event: PointerEvent, pick: (x: number, y: number) => void): void {
    if (event.type === "pointerdown") {
      if (event.button !== 0) return;
      (event.currentTarget as HTMLElement).setPointerCapture(event.pointerId);
    } else if (!(event.currentTarget as HTMLElement).hasPointerCapture(event.pointerId)) {
      return;
    }

    pick(...fractions(event));
  }

  const pick_sv = (x: number, y: number): void => oninput([hue, x, 1 - y]);
  const pick_hue = (x: number): void => oninput([x * 360, saturation, value]);

  /** Follow arrow keys, by steps of 1 %, or 10 % with Shift. */
  function step(event: KeyboardEvent, move: (dx: number, dy: number) => void): void {
    const size = event.shiftKey ? 0.1 : 0.01;
    const steps: Record<string, [number, number]> = {
      ArrowLeft: [-size, 0],
      ArrowRight: [size, 0],
      ArrowUp: [0, size],
      ArrowDown: [0, -size],
    };
    const delta = steps[event.key];
    if (!delta) return;

    event.preventDefault();
    move(...delta);
  }

  const move_sv = (dx: number, dy: number): void =>
    oninput([hue, clamp(saturation + dx), clamp(value + dy)]);
  const move_hue = (dx: number, dy: number): void =>
    oninput([clamp(hue + (dx + dy) * 360, 0, 360), saturation, value]);

  /**
   * Refuse text with a character a field doesn't take, typed, pasted or dropped.
   * Spaces around are let in, e.g. of a spreadsheet cell: the field drops them.
   */
  function refuse(event: InputEvent, character: RegExp): void {
    if (event.data && character.test(event.data.trim())) event.preventDefault();
  }

  /**
   * Keep the `#` first, and only hex digits after it, whatever user types or
   * deletes, with the caret in place: an accent key can't be refused. Apply the
   * code once whole.
   */
  function on_hex_input({ currentTarget: input }: { currentTarget: HTMLInputElement }): void {
    const as_code = (text: string): string => `#${text.replace(/[^\da-f]/gi, "").toUpperCase()}`;
    const code = as_code(input.value).slice(0, input.maxLength);

    if (code !== input.value) {
      const caret = as_code(input.value.slice(0, input.selectionStart ?? undefined)).length;
      input.value = code;
      input.setSelectionRange(caret, caret);
    }

    if (normalized_hex(code)) oninput(hex_to_hsv(code));
  }

  /** Apply a hex code pasted, that the length limit of the field could cut. */
  function on_hex_paste(event: ClipboardEvent & { currentTarget: HTMLInputElement }): void {
    const pasted = normalized_hex(event.clipboardData?.getData("text") ?? "");
    if (!pasted) return;

    event.preventDefault();
    oninput(hex_to_hsv(pasted));
    event.currentTarget.value = pasted;
  }

  /** Apply all the levels pasted in an RGB field, e.g. `217, 87, 108`, each to its channel. */
  function on_rgb_paste(
    event: ClipboardEvent & { currentTarget: HTMLInputElement },
    channel: number,
  ): void {
    const pasted = parsed_rgb(event.clipboardData?.getData("text") ?? "");
    if (!pasted) return;

    event.preventDefault();
    oninput(hex_to_hsv(rgb_to_hex(pasted)));
    event.currentTarget.value = String(pasted[channel]);
  }

  /** Apply the text of an RGB field, plus a step: a level of its channel. */
  function apply_channel(input: HTMLInputElement, channel: number, delta = 0): void {
    const text = input.value.trim();
    const level = /^\d+$/.test(text) ? clamp(Number(text) + delta, 0, 255) : null;

    if (level !== null) oninput(hex_to_hsv(rgb_to_hex(rgb.with(channel, level))));
    // Shown as the color is, e.g. back to it if the text isn't a level, as an accent.
    input.value = String(level ?? rgb[channel]);
  }

  /** Apply a level as user types it. Not once emptied: they are about to type another one. */
  function on_channel_input(input: HTMLInputElement, channel: number): void {
    if (input.value) apply_channel(input, channel);
  }

  function on_channel_keydown(event: KeyboardEvent, channel: number): void {
    const input = event.currentTarget as HTMLInputElement;
    if (event.key !== "ArrowUp" && event.key !== "ArrowDown") return;

    event.preventDefault();
    const size = event.shiftKey ? 10 : 1;
    apply_channel(input, channel, event.key === "ArrowUp" ? size : -size);
  }

  /** Again once the eyedropper closes, a press having blurred it. */
  function focus(input: HTMLInputElement): void {
    if (!eyedropping) input.focus({ preventScroll: true });
  }

  /** Press the eyedropper button while in use, as the canvas does: IconButton has no prop for it. */
  function mark_pressed(wrapper: HTMLElement): void {
    wrapper.querySelector("button")?.setAttribute("aria-pressed", String(eyedropping));
  }

  function on_eye_dropper_close(picked: string | null): void {
    eyedropping = false;
    if (picked) oninput(hex_to_hsv(picked));
  }
</script>

{#if eyedropping}
  <EyeDropper onclose={on_eye_dropper_close} />
{/if}

<div class="picker" style:--hue={hue} style:--color={hex}>
  <div
    class="sv"
    role="slider"
    tabindex="0"
    aria-valuenow={Math.round(saturation * 100)}
    aria-valuetext={hex}
    onpointerdown={(event) => drag(event, pick_sv)}
    onpointermove={(event) => drag(event, pick_sv)}
    onkeydown={(event) => step(event, move_sv)}
  >
    <div class="thumb" style:--x={saturation} style:--y={1 - value}></div>
  </div>

  <div
    class="hue"
    role="slider"
    tabindex="0"
    aria-valuemin={0}
    aria-valuemax={360}
    aria-valuenow={Math.round(hue)}
    onpointerdown={(event) => drag(event, pick_hue)}
    onpointermove={(event) => drag(event, pick_hue)}
    onkeydown={(event) => step(event, move_hue)}
  >
    <div class="thumb" style:--x={hue / 360}></div>
  </div>

  <!-- Trash apart, after the fields: no click on it meant for another button. -->
  <div class="row">
    <div {@attach mark_pressed}>
      <IconButton
        Icon={PipetteIcon}
        label={labels.pick}
        onclick={() => (eyedropping = !eyedropping)}
      />
    </div>
    <button
      class="mode"
      title={as_rgb ? labels.hex : labels.rgb}
      aria-label={as_rgb ? labels.hex : labels.rgb}
      onclick={() => (as_rgb = !as_rgb)}
    >
      {as_rgb ? labels.rgb_label : "HEX"}
    </button>
    <div class="code">
      {#if as_rgb}
        {#each [labels.red, labels.green, labels.blue] as label, channel (channel)}
          <input
            value={rgb[channel]}
            maxlength={3}
            inputmode="numeric"
            title={label}
            aria-label={label}
            {@attach channel === 0 && focus}
            onbeforeinput={(event) => refuse(event, /\D/)}
            oninput={(event) => on_channel_input(event.currentTarget, channel)}
            onblur={(event) => (event.currentTarget.value = String(rgb[channel]))}
            onpaste={(event) => on_rgb_paste(event, channel)}
            onkeydown={(event) => on_channel_keydown(event, channel)}
          />
        {/each}
      {:else}
        <input
          class="hex"
          value={hex}
          maxlength={7}
          spellcheck="false"
          aria-label="Hex"
          {@attach focus}
          onbeforeinput={(event) => refuse(event, /[^#\da-f]/i)}
          oninput={on_hex_input}
          onblur={(event) => (event.currentTarget.value = hex)}
          onpaste={on_hex_paste}
        />
      {/if}
    </div>
    <IconButton Icon={TrashIcon} label={labels.remove} onclick={onremove} />
  </div>
</div>

<style>
  /* Over the eyedropper, for its button to close it. */
  .picker {
    position: relative;
    z-index: 1;
    display: flex;
    flex-direction: column;
    gap: var(--size-3);
    touch-action: none;
    user-select: none;
  }

  .sv,
  .hue {
    position: relative;
    cursor: crosshair;
  }

  .sv:focus-visible,
  .hue:focus-visible,
  input:focus-visible {
    outline: 2px solid var(--color-accent);
    outline-offset: 1px;
  }

  /* White to the hue across, then black downwards. */
  .sv {
    aspect-ratio: 12 / 7;
    border-radius: var(--radius-xs);
    background:
      linear-gradient(to top, #000, transparent),
      linear-gradient(to right, #fff, hsl(var(--hue) 100% 50%));
  }

  .hue {
    height: var(--size-3);
    border-radius: var(--radius-full);
    background: linear-gradient(to right, #f00, #ff0, #0f0, #0ff, #00f, #f0f, #f00);
  }

  /* Ring of both colors, visible on any background, around the color picked.
	   Stops short of the edges, not to stick out of the popover. */
  .thumb {
    --inset: 4px;
    position: absolute;
    top: clamp(var(--inset), var(--y) * 100%, 100% - var(--inset));
    left: clamp(var(--inset), var(--x) * 100%, 100% - var(--inset));
    box-sizing: border-box;
    width: 18px;
    height: 18px;
    transform: translate(-50%, -50%);
    border: 2px solid white;
    border-radius: 50%;
    background: var(--color);
    box-shadow: 0 0 0 1px rgb(0 0 0 / 0.5);
    pointer-events: none;
  }

  .hue .thumb {
    top: 50%;
    background: hsl(var(--hue) 100% 50%);
  }

  .row {
    display: flex;
    align-items: center;
    gap: var(--spacing-lg);
  }

  /* Roomier than IconButton default, the same for all. */
  .row :global(button) {
    padding: var(--spacing-sm);
  }

  /* As the tools of the canvas. */
  .row :global(.icon-button > div) {
    width: 18px;
    height: 18px;
  }

  .row :global(.icon-button[aria-pressed="true"]) {
    background-color: color-mix(in srgb, var(--color-accent) 90%, var(--block-background-fill));
  }

  /* On the icon wrapper, as IconButton sets its own color inline. */
  .row :global(.icon-button[aria-pressed="true"] > div) {
    color: white;
  }

  /* As high as the icon buttons, whose look it takes. As wide in both modes. */
  .mode {
    width: var(--size-10);
    border: 1px solid transparent;
    border-radius: var(--radius-xs);
    background: var(--block-background-fill);
    color: var(--block-label-text-color);
    font-size: var(--text-sm);
    line-height: 18px;
    cursor: pointer;
  }

  .mode:hover {
    background: var(--background-fill-secondary);
  }

  /* All the room left, in both modes: the buttons around stay in place. Trash set apart. */
  .code {
    display: flex;
    flex: 1;
    gap: var(--spacing-md);
    min-width: 0;
    margin-right: var(--size-6);
  }

  input {
    flex: 1;
    box-sizing: border-box;
    min-width: 0;
    height: var(--size-8);
    border: none;
    border-radius: var(--radius-sm);
    background: var(--input-background-fill);
    padding: 0;
    color: var(--body-text-color);
    font-family: var(--font-mono);
    font-size: var(--input-text-size);
    text-align: center;
    user-select: text;
  }

  /* As wide as its code, with about the room the RGB fields leave around theirs. */
  .hex {
    flex: 0 1 auto;
    padding-inline: var(--spacing-lg);
    field-sizing: content;
  }
</style>
