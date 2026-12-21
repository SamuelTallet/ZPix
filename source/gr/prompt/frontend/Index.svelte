<script lang="ts">
  import { Block, BlockTitle } from "@gradio/atoms";
  import { Gradio } from "@gradio/utils";
  import { tick } from "svelte";
  import { read_prompt } from "./png_text";
  import type { PromptEvents, PromptProps } from "./types";

  const props = $props();
  const gradio = new Gradio<PromptEvents, PromptProps>(props);

  // Dispatch change whatever changed the prompt: user, an event, or a dropped image.
  let old_value = gradio.props.value;
  $effect(() => {
    if (gradio.props.value === old_value) return;

    old_value = gradio.props.value;
    tick().then(() => gradio.dispatch("change"));
  });

  let dragging = $state(false);
  let container: HTMLElement;

  function on_dragover(event: DragEvent): void {
    event.preventDefault();
    dragging = true;
  }

  function on_dragleave(event: DragEvent): void {
    if (!container.contains(event.relatedTarget as Node | null)) dragging = false;
  }

  function on_drop(event: DragEvent): void {
    dragging = false;
    const transfer = event.dataTransfer!;

    if (transfer.files.length) {
      event.preventDefault(); // Browser would open the file.
      recover_prompt(transfer.files[0]);
      return;
    }

    // Firefox drops a canvas image as its URL.
    const url = URL.parse(transfer.getData("text/uri-list"), location.href);
    if (url?.origin !== location.origin) return; // E.g. text, which the textarea inserts.

    event.preventDefault(); // Firefox would write the URL in the prompt.
    fetch(url)
      .then((response) => response.blob())
      .then(recover_prompt);
  }

  /** Set prompt to the one ZPix embedded in image, if any. */
  async function recover_prompt(image: Blob): Promise<void> {
    const prompt = await read_prompt(image);
    if (!prompt) return;

    gradio.props.value = prompt;
    await tick();
    gradio.dispatch("input");
  }
</script>

<Block
  visible={gradio.shared.visible}
  elem_id={gradio.shared.elem_id}
  padding={false}
  border_mode={dragging ? "focus" : "base"}
>
  <label
    class:dragging
    title={gradio.props.drop_tooltip}
    bind:this={container}
    ondragover={on_dragover}
    ondragleave={on_dragleave}
    ondrop={on_drop}
  >
    <BlockTitle>{gradio.shared.label}</BlockTitle>

    <!-- Empty title hides the drop tooltip over the textarea, not to get in the way of typing. -->
    <textarea
      bind:value={gradio.props.value}
      title=""
      rows="1"
      placeholder={gradio.props.placeholder}
      spellcheck="false"
      oninput={() => tick().then(() => gradio.dispatch("input"))}
    ></textarea>
  </label>
</Block>

<style>
  /* Same as Gradio's MultimodalTextbox. */
  label {
    display: block;
    padding: var(--block-padding);
    border: 1px solid transparent;
  }

  label.dragging {
    border-color: var(--color-accent);
    border-radius: calc(var(--radius-sm) - var(--size-px));
  }

  textarea {
    display: block;
    width: 100%;
    padding: var(--spacing-sm) 0;
    border: none;
    outline: none !important;
    background: transparent;
    color: var(--body-text-color);
    font-weight: var(--input-text-weight);
    font-size: var(--input-text-size);
    resize: none;
  }

  textarea::placeholder {
    color: var(--input-placeholder-color);
  }

  /* Grow with text. */
  @supports (field-sizing: content) {
    textarea {
      field-sizing: content;
      overflow-y: hidden;
    }
  }
</style>
