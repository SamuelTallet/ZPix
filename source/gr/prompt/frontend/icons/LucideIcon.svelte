<!--
	Icon from Lucide (https://lucide.dev), given its shapes.

	Copyright (c) 2026 Lucide Icons and Contributors. ISC License: permission
	to use, copy, modify, and/or distribute this software for any purpose with
	or without fee is hereby granted, provided that the above copyright notice
	and this permission notice appear in all copies.
-->
<script lang="ts">
  import type { LucideIconProps } from "../types";

  let { children }: LucideIconProps = $props();
</script>

<svg
  xmlns="http://www.w3.org/2000/svg"
  width="100%"
  height="100%"
  viewBox="0 0 24 24"
  fill="none"
  stroke="currentColor"
  stroke-width="2"
  stroke-linecap="round"
  stroke-linejoin="round"
>
  {@render children()}
</svg>
