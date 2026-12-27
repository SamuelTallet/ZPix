<!--
	Picks a color from an image of the page, magnified under the pointer. Covers
	the page meanwhile: a click picks, or cancels where there is no color, as Esc
	does, whatever has the focus. The magnifier looks as the one of Chromium. It's
	laid out in whole device pixels, else its pixels and grid would blur.
-->
<script lang="ts">
  import { sample, SAMPLE_SIZE } from "./eye_dropper";
  import type { EyeDropperProps } from "./types";

  let { onclose }: EyeDropperProps = $props();

  /** Size of a device pixel, in CSS pixels. */
  const device_pixel = 1 / devicePixelRatio;
  /** Size an image pixel is magnified to. */
  const pixel_size = snap(10);
  const radius = (SAMPLE_SIZE * pixel_size) / 2;

  let canvas: HTMLCanvasElement;
  /** Top left corner of the magnifier, null where there is no color to pick. */
  let target: [number, number] | null = $state(null);

  /** Round a length to whole device pixels. */
  function snap(length: number): number {
    return Math.round(length / device_pixel) * device_pixel;
  }

  /** Magnify what is under the pointer, and get its color, if any. */
  function magnify({ clientX, clientY }: MouseEvent): string | null {
    // Read back on each move: kept out of the GPU.
    const context = canvas.getContext("2d", { willReadFrequently: true });
    const color = context && sample(context, clientX, clientY);
    target = color ? [snap(clientX - radius), snap(clientY - radius)] : null;
    return color;
  }

  /** Captured: Esc goes no further, e.g. to the popover it would close. */
  function on_keydown(event: KeyboardEvent): void {
    if (event.key !== "Escape") return;

    event.preventDefault();
    event.stopPropagation();
    onclose(null);
  }
</script>

<svelte:window onkeydowncapture={on_keydown} />

<!-- svelte-ignore a11y_click_events_have_key_events, a11y_no_static_element_interactions -->
<div
  class="eye-dropper"
  class:on-image={target}
  onpointermove={magnify}
  onpointerleave={() => (target = null)}
  onclick={(event) => onclose(magnify(event))}
>
  <div
    class="magnifier"
    style:--pixels={SAMPLE_SIZE}
    style:--pixel-size="{pixel_size}px"
    style:--device-pixel="{device_pixel}px"
    style:left={target && `${target[0]}px`}
    style:top={target && `${target[1]}px`}
  >
    <canvas width={SAMPLE_SIZE} height={SAMPLE_SIZE} bind:this={canvas}></canvas>
    <div class="pixel"></div>
  </div>
</div>

<style>
  .eye-dropper {
    position: fixed;
    inset: 0;
    cursor: crosshair;
  }

  /* The magnifier shows the pixel aimed at. */
  .eye-dropper.on-image {
    cursor: none;
  }

  .magnifier {
    position: absolute;
    visibility: hidden;
    width: calc(var(--pixels) * var(--pixel-size));
    height: calc(var(--pixels) * var(--pixel-size));
    border-radius: 50%;
    background: var(--block-background-fill);
    overflow: clip;
    outline: 1px solid #444;
  }

  /* Grid, its lines on the top and left edges of the pixels. */
  .magnifier::after {
    position: absolute;
    inset: 0;
    background:
      linear-gradient(to right, #888 var(--device-pixel), transparent var(--device-pixel)),
      linear-gradient(to bottom, #888 var(--device-pixel), transparent var(--device-pixel));
    background-size: var(--pixel-size) var(--pixel-size);
    content: "";
  }

  .on-image .magnifier {
    visibility: visible;
  }

  canvas {
    width: 100%;
    height: 100%;
    image-rendering: pixelated;
  }

  /* Over the grid lines around the pixel aimed at. */
  .pixel {
    --center: calc((var(--pixels) - 1) / 2 * var(--pixel-size));
    position: absolute;
    top: var(--center);
    left: var(--center);
    z-index: 1;
    box-sizing: border-box;
    width: calc(var(--pixel-size) + var(--device-pixel));
    height: calc(var(--pixel-size) + var(--device-pixel));
    border: var(--device-pixel) solid black;
    outline: 1px solid white;
  }
</style>
