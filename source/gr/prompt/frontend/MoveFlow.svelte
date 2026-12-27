<!-- Chevrons flowing from the box something leaves to the one it goes to, pointing at it. -->
<script lang="ts">
  import { BBOX_SCALE, type Bbox } from "./composition";
  import type { FlowPath, MoveFlowProps } from "./types";

  let { start, end }: MoveFlowProps = $props();

  let width = $state(0);
  let height = $state(0);

  const path = $derived(path_between(start, end));

  /** Path from the center of a box to the one of another, out of them. Null if none shows. */
  function path_between(from: Bbox, to: Bbox): FlowPath | null {
    const [x0, y0] = center(from);
    const [x1, y1] = center(to);
    const [dx, dy] = [x1 - x0, y1 - y0];
    const leaves = share_inside(from, dx, dy);
    const enters = 1 - share_inside(to, dx, dy);
    if (leaves >= enters) return null;

    return {
      x: x0 + dx * leaves,
      y: y0 + dy * leaves,
      length: Math.hypot(dx, dy) * (enters - leaves),
      angle: Math.atan2(dy, dx),
    };
  }

  /** Center of a box, in pixels as its sides: an angle depends on the shape of the image. */
  function center([y0, x0, y1, x1]: Bbox): [number, number] {
    return [((x0 + x1) / 2 / BBOX_SCALE) * width, ((y0 + y1) / 2 / BBOX_SCALE) * height];
  }

  /** Share of a path inside the box it starts, or ends, at the center of. */
  function share_inside([y0, x0, y1, x1]: Bbox, dx: number, dy: number): number {
    return Math.min(
      dx ? ((x1 - x0) / 2 / BBOX_SCALE) * (width / Math.abs(dx)) : Infinity,
      dy ? ((y1 - y0) / 2 / BBOX_SCALE) * (height / Math.abs(dy)) : Infinity,
    );
  }
</script>

<div class="space" bind:clientWidth={width} bind:clientHeight={height}>
  {#if path}
    <div
      class="flow"
      style:left="{path.x}px"
      style:top="{path.y}px"
      style:width="{path.length}px"
      style:rotate="{path.angle}rad"
    ></div>
  {/if}
</div>

<style>
  .space {
    position: absolute;
    inset: 0;
    pointer-events: none;
  }

  /* White chevrons with dark edges, as the boxes: seen on any image. */
  .flow {
    --chevron-size: 14px;
    position: absolute;
    height: var(--chevron-size);
    margin-top: calc(var(--chevron-size) / -2);
    transform-origin: left center;
    background: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 14 14' fill='none' stroke-linecap='round' stroke-linejoin='round'%3E%3Cpath d='m5 3 4 4-4 4' stroke='black' stroke-opacity='.6' stroke-width='4'/%3E%3Cpath d='m5 3 4 4-4 4' stroke='white' stroke-width='2'/%3E%3C/svg%3E")
      0 0 / var(--chevron-size) var(--chevron-size) repeat-x;
    animation: flow 1.2s linear infinite;
  }

  @keyframes flow {
    to {
      background-position-x: var(--chevron-size);
    }
  }

  /* Still, they point at the end of the move anyway. */
  @media (prefers-reduced-motion: reduce) {
    .flow {
      animation: none;
    }
  }
</style>
