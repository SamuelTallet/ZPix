<script lang="ts">
  import { IconButton } from "@gradio/atoms";
  import { Maximize, Minimize } from "@gradio/icons";
  import type { FullscreenButtonProps } from "./types";

  let { fullscreen, onclick, label, exit_label, hovered }: FullscreenButtonProps = $props();

  function is_text_field(target: EventTarget | null): boolean {
    return (
      target instanceof HTMLElement &&
      (target.isContentEditable || ["INPUT", "TEXTAREA", "SELECT"].includes(target.tagName))
    );
  }

  /**
   * F toggles fullscreen, unless user types text with pointer away from the
   * area.
   */
  function on_keydown(event: KeyboardEvent): void {
    if (
      event.key.toLowerCase() !== "f" ||
      event.repeat ||
      event.defaultPrevented ||
      event.altKey ||
      event.ctrlKey ||
      event.metaKey ||
      (is_text_field(event.target) && !hovered())
    ) {
      return;
    }

    event.preventDefault();
    onclick(!fullscreen);
  }
</script>

<svelte:window onkeydown={on_keydown} />

{#if fullscreen}
  <IconButton Icon={Minimize} label={exit_label} onclick={() => onclick(false)} />
{:else}
  <IconButton Icon={Maximize} {label} onclick={() => onclick(true)} />
{/if}
