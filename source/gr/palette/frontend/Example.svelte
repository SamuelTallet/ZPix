<script lang="ts">
  import type { ExampleProps } from "./types";

  let { value }: ExampleProps = $props();
</script>

<div>
  {#each value ?? [] as color, i (i)}
    <span style:background={color} title={color}></span>
  {/each}
</div>

<style>
  div {
    display: flex;
    gap: var(--size-1);
    padding: var(--size-1) var(--size-2);
  }

  span {
    width: var(--size-4);
    height: var(--size-4);
    border-radius: var(--radius-xs);
  }
</style>
