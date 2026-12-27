<script lang="ts">
  import { Block, BlockTitle } from "@gradio/atoms";
  import { Gradio } from "@gradio/utils";
  import { tick } from "svelte";
  import PaletteEditor from "./PaletteEditor.svelte";
  import type { PaletteEvents, PaletteProps } from "./types";

  const props = $props();
  const gradio = new Gradio<PaletteEvents, PaletteProps>(props);

  // Dispatch change whatever changed the colors: user or an event.
  let old_value = gradio.props.value;
  $effect(() => {
    if (gradio.props.value === old_value) return;

    old_value = gradio.props.value;
    tick().then(() => gradio.dispatch("change"));
  });

  function on_change(colors: string[]): void {
    gradio.props.value = colors;
    tick().then(() => gradio.dispatch("input"));
  }
</script>

<Block
  visible={gradio.shared.visible}
  elem_id={gradio.shared.elem_id}
  elem_classes={gradio.shared.elem_classes}
>
  <BlockTitle show_label={gradio.shared.show_label}>{gradio.shared.label}</BlockTitle>
  <div class="plain">
    <PaletteEditor
      colors={gradio.props.value ?? []}
      max={gradio.props.max_colors}
      onchange={on_change}
      labels={{
        add: gradio.props.add_tooltip,
        edit: gradio.props.edit_tooltip,
        pick: gradio.props.pick_tooltip,
        remove: gradio.props.remove_tooltip,
        hex: gradio.props.hex_tooltip,
        rgb: gradio.props.rgb_tooltip,
        rgb_label: gradio.props.rgb_label,
        red: gradio.props.red_tooltip,
        green: gradio.props.green_tooltip,
        blue: gradio.props.blue_tooltip,
      }}
    />
  </div>
</Block>

<style>
  /* Swatches and "+" button as the thumbnails of Gradio's MultimodalTextbox,
	   e.g. of reference images. */
  .plain :global(.palette) {
    gap: var(--spacing-md);
  }

  .plain :global(.swatch) {
    width: var(--size-9);
    height: var(--size-9);
    border-radius: var(--radius-md);
  }
</style>
