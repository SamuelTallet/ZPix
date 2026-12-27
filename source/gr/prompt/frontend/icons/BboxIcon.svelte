<!-- Bounding box: a frame with round handles at its corners, of a text with a "T" in it. -->
<script lang="ts">
  let { text = false }: { text?: boolean } = $props();
</script>

<svg
  xmlns="http://www.w3.org/2000/svg"
  width="100%"
  height="100%"
  viewBox="0 0 24 24"
  fill="none"
  stroke="currentColor"
  stroke-width="1.75"
  stroke-linecap="round"
  stroke-linejoin="round"
>
  <circle cx="4" cy="4" r="2" />
  <circle cx="20" cy="4" r="2" />
  <circle cx="4" cy="20" r="2" />
  <circle cx="20" cy="20" r="2" />
  <path d="M6 4h12" />
  <path d="M6 20h12" />
  <path d="M4 6v12" />
  <path d="M20 6v12" />
  {#if text}
    <path d="M9 9h6" />
    <path d="M12 9v7" />
  {/if}
</svg>
