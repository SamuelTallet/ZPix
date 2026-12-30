<script lang="ts">
  import { Block, BlockTitle, IconButton, IconButtonWrapper } from "@gradio/atoms";
  import { Gradio } from "@gradio/utils";
  import { close_picker } from "gradio_palette/close_picker.ts";
  import { onDestroy, onMount, tick, type Component } from "svelte";
  import { SvelteMap } from "svelte/reactivity";
  import { autosize } from "./autosize";
  import BboxOverlay from "./BboxOverlay.svelte";
  import BracesIcon from "./icons/BracesIcon.svelte";
  import ClearIcon from "./icons/ClearIcon.svelte";
  import { find_host, type CanvasHost } from "./canvas_host";
  import {
    BBOX_SCALE,
    ELEMENT_TYPES,
    raw_elements,
    with_raw_elements,
    type Bbox,
    type Element,
    type ElementType,
  } from "./composition";
  import BboxIcon from "./icons/BboxIcon.svelte";
  import {
    EMPTY_INSTRUCTION,
    INSTRUCTION_TOOLS,
    raw_instruction,
    with_raw_instruction,
    type Instruction,
    type InstructionToolName,
  } from "./instruction";
  import { INSTRUCTION_ICONS } from "./instruction_icons";
  import InstructionOverlay from "./InstructionOverlay.svelte";
  import TextBboxIcon from "./icons/TextBboxIcon.svelte";
  import { read_prompt } from "./png_text";
  import SlidersIcon from "./icons/SlidersIcon.svelte";
  import type { ElementToolLabels, PromptEvents, PromptProps } from "./types";

  const props = $props();
  // svelte-ignore state_referenced_locally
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

  /** Element out of the prompt taking its drops too, while it's in the page. */
  function outer_zone(): HTMLElement | null {
    const id = gradio.props.drop_elem_id;
    return id ? document.getElementById(id) : null;
  }

  function takes_drop(target: EventTarget | null): boolean {
    const node = target as Node | null;
    return container.contains(node) || !!outer_zone()?.contains(node);
  }

  // Both zones light up, whichever user drags over: the drop fills both.
  $effect(() => {
    const lit = dragging; // Read even without outer zone, for the effect to depend on it.
    outer_zone()?.classList.toggle("prompt-dragging", lit);
  });

  /** Show the drop tooltip over the outer zone, but over its text, as in the prompt. */
  function on_mouseover(event: MouseEvent): void {
    const zone = outer_zone();
    const target = event.target as HTMLElement;
    if (!zone?.contains(target)) return;

    zone.title = target.matches("input, textarea") ? "" : (gradio.props.drop_tooltip ?? "");
  }

  function on_dragover(event: DragEvent): void {
    if (!takes_drop(event.target)) return;

    event.preventDefault();
    dragging = true;
  }

  function on_dragleave(event: DragEvent): void {
    if (!takes_drop(event.relatedTarget)) dragging = false;
  }

  function on_drop(event: DragEvent): void {
    if (!takes_drop(event.target)) return;

    dragging = false;
    const transfer = event.dataTransfer!;

    if (transfer.files.length) {
      event.preventDefault(); // Browser would open the file.
      recover_prompt(transfer.files[0]);
      return;
    }

    // Firefox drops a canvas image as its URL.
    const url = URL.parse(transfer.getData("text/uri-list"), location.href);
    if (url?.origin !== location.origin) return; // E.g. text, which the field under inserts.

    event.preventDefault(); // Firefox would write the URL in the prompt.
    fetch(url)
      .then((response) => response.blob())
      .then(recover_prompt);
  }

  /** Set prompt to the one ZPix embedded in image, if any. */
  async function recover_prompt(image: Blob): Promise<void> {
    const prompt = await read_prompt(image);
    if (!prompt) return;

    // Its color would go to a palette of the prompt recovered.
    if (close_picker()) gradio.dispatch("palette_closed");

    gradio.props.value = prompt;
    await tick();
    gradio.dispatch("input");
  }

  // Tools, one per type of what they draw: their buttons go to the canvas
  // toolbar, and the overlay of the active one over the displayed document.
  type ToolName = ElementType | InstructionToolName;

  const TOOLS: ToolName[] = [...ELEMENT_TYPES, ...INSTRUCTION_TOOLS];
  const TOOL_ICONS: Record<ToolName, Component> = {
    obj: BboxIcon,
    text: TextBboxIcon,
    ...INSTRUCTION_ICONS,
  };

  const tool_buttons = {} as Record<ToolName, HTMLElement>;
  let overlay: HTMLElement;
  let host: CanvasHost | null = $state(null);
  /** Tool user selected in the canvas, if any. */
  let active: ToolName | null = $state(null);
  /** Part of the displayed document in view, in bbox scale. */
  let view: Bbox = $state([0, 0, BBOX_SCALE, BBOX_SCALE]);
  let forget_host: (() => void) | null = null;

  const tool_ids: Record<ToolName, number> = $derived({
    ...gradio.props.element_tool_ids,
    ...gradio.props.instruction_tool_ids,
  });
  const shown_tools: ToolName[] = $derived(
    gradio.props.edit_mode ? INSTRUCTION_TOOLS : gradio.props.bbox_tools,
  );
  const element_tool = $derived(ELEMENT_TYPES.find((type) => type === active));
  const instruction_tool = $derived(INSTRUCTION_TOOLS.find((name) => name === active));

  const tool_labels: Record<ToolName, ElementToolLabels> = $derived({
    obj: gradio.props.element_tool_labels.obj_tool,
    text: gradio.props.element_tool_labels.text_tool,
    ...gradio.props.instruction_labels.tools,
  });

  // Elements of the raw caption, else of the composition prop.
  const elements: Element[] | null = $derived(
    gradio.props.show_raw_repr
      ? raw_elements(gradio.props.value ?? "")
      : (gradio.props.composition?.elements ?? []),
  );

  /** Write elements user edited where they come from. */
  function edit_elements(elements: Element[]): void {
    if (gradio.props.show_raw_repr) {
      gradio.props.value = with_raw_elements(gradio.props.value ?? "", elements);
      tick().then(() => gradio.dispatch("input"));
      return;
    }

    const composition = { background: "", ...gradio.props.composition, elements };
    gradio.props.composition = composition;
    gradio.dispatch("composition_edit", composition);
  }

  // Lists of the raw caption, else the instruction prop.
  const instruction: Instruction | null = $derived(
    gradio.props.show_raw_repr
      ? raw_instruction(gradio.props.value ?? "")
      : (gradio.props.instruction ?? EMPTY_INSTRUCTION),
  );

  /** Write the lists user edited where they come from. */
  function edit_instruction(instruction: Instruction): void {
    if (gradio.props.show_raw_repr) {
      gradio.props.value = with_raw_instruction(gradio.props.value ?? "", instruction);
      tick().then(() => gradio.dispatch("input"));
      return;
    }

    gradio.props.instruction = instruction;
    gradio.dispatch("instruction_edit", instruction);
  }

  /** Kept here, as the overlay goes with its tool: its previews show at once when user comes back. */
  const subjects = new SvelteMap<string, Bbox>();

  /** Find the subject a box frames, telling the app: it may have a model to download first. */
  function find_subject(bbox: Bbox): Promise<Bbox> {
    gradio.dispatch("subject_search");
    return gradio.shared.server.find_subject(bbox);
  }

  function select_tool(tool: ToolName | null): void {
    if (host) host.tool = tool && tool_ids[tool];
  }

  function attach(canvas: CanvasHost): void {
    if (host) return;

    host = canvas;
    // Lays out the image to generate on a blank document of its size. The displayed
    // image only shows behind, as Ideogram doesn't take it as a background, or under
    // the reference image user edits.
    for (const tool of TOOLS) canvas.add_tool(tool_ids[tool], tool_buttons[tool], true);
    canvas.doc_el.append(overlay);

    const update = (): void => {
      active = TOOLS.find((tool) => canvas.tool === tool_ids[tool]) ?? null;
    };
    canvas.addEventListener("tool-change", update);
    update();

    const update_view = (): void => {
      view = canvas.view.map((side) => side * BBOX_SCALE) as Bbox;
    };
    canvas.addEventListener("view-change", update_view);
    update_view();

    // The reference image would hide the document user asks to see, or another one
    // which shows, e.g. the image generated.
    const show_document = (): void => {
      if (instruction_tool) canvas.tool = null;
    };
    canvas.image.addEventListener("load", show_document);
    canvas.addEventListener("thumb-click", show_document);
  }

  // The reference image covers the displayed one.
  $effect(() => {
    if (host) host.covered = !!instruction_tool && !!gradio.props.reference_image;
  });

  // Active tool hidden, e.g. as a model without bounding boxes loads: unselected.
  $effect(() => {
    if (host && active && !shown_tools.includes(active)) host.tool = null;
  });

  onMount(() => {
    const canvas_id = gradio.props.canvas_id;
    if (canvas_id !== null) forget_host = find_host(canvas_id, attach);
  });

  onDestroy(() => forget_host?.());
</script>

<!-- On document, as the outer zone comes and goes. -->
<svelte:document
  onmouseover={on_mouseover}
  ondragover={on_dragover}
  ondragleave={on_dragleave}
  ondrop={on_drop}
/>

<Block visible={gradio.shared.visible} elem_id={gradio.shared.elem_id} padding={false}>
  <div class="drop-zone" class:dragging bind:this={container}>
    <label title={gradio.props.drop_tooltip}>
      <BlockTitle>{gradio.shared.label}</BlockTitle>

      <!-- Empty title hides the drop tooltip over the textarea, not to get in the way of typing. -->
      <textarea
        {@attach autosize(() => [gradio.props.value, gradio.props.placeholder])}
        bind:value={gradio.props.value}
        title=""
        rows="1"
        placeholder={gradio.props.placeholder}
        spellcheck="false"
        oninput={() => tick().then(() => gradio.dispatch("input"))}
      ></textarea>
    </label>
  </div>

  <!-- At the top right, as the buttons of Gradio's Textbox. Out of the label,
	which would forward its clicks to a button. -->
  {#if gradio.props.repr_toggle_label != null || gradio.props.clear_label != null}
    <IconButtonWrapper>
      {#if gradio.props.repr_toggle_label != null}
        <IconButton
          Icon={gradio.props.show_raw_repr ? SlidersIcon : BracesIcon}
          label={gradio.props.repr_toggle_label}
          onclick={() => gradio.dispatch("repr_toggle")}
        />
      {/if}
      {#if gradio.props.clear_label != null}
        <IconButton
          Icon={ClearIcon}
          label={gradio.props.clear_label}
          onclick={() => gradio.dispatch("clear")}
        />
      {/if}
    </IconButtonWrapper>
  {/if}
</Block>

<!-- Moved into the canvas toolbar once attached. -->
{#each TOOLS as tool (tool)}
  {@const labels = tool_labels[tool]}
  <div bind:this={tool_buttons[tool]} hidden={!host || !shown_tools.includes(tool)}>
    <IconButton
      Icon={TOOL_ICONS[tool]}
      label={active === tool ? labels.disable : labels.enable}
      onclick={() => select_tool(active === tool ? null : tool)}
    />
  </div>
{/each}

<!-- Moved over the displayed document once attached. -->
<div bind:this={overlay}>
  {#if host && element_tool && shown_tools.includes(element_tool)}
    <BboxOverlay
      {elements}
      onedit={edit_elements}
      draw_type={element_tool}
      labels={gradio.props.element_tool_labels}
      area={host.area}
      {view}
    />
  {:else if host && instruction_tool && shown_tools.includes(instruction_tool)}
    <InstructionOverlay
      {instruction}
      onedit={edit_instruction}
      tool={instruction_tool}
      onswitch={select_tool}
      reference_image={gradio.props.reference_image}
      {subjects}
      {find_subject}
      labels={gradio.props.instruction_labels}
      area={host.area}
      {view}
    />
  {/if}
</div>

<style>
  /* Same as Gradio's MultimodalTextbox. */
  .drop-zone {
    border: 1px solid transparent;
  }

  .drop-zone.dragging {
    border-color: var(--color-accent);
    border-radius: calc(var(--radius-sm) - var(--size-px));
  }

  /* Same border, over the blocks of the outer zone, not to move their content. */
  :global(.prompt-dragging .block::after) {
    content: "";
    position: absolute;
    inset: 0;
    border: 1px solid var(--color-accent);
    border-radius: calc(var(--radius-sm) - var(--size-px));
    pointer-events: none;
  }

  label {
    display: block;
    padding: var(--block-padding);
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
    line-height: var(--line-sm);
    resize: none;
    overflow-y: hidden;
  }

  textarea::placeholder {
    color: var(--input-placeholder-color);
  }

  /* Grow with text. Where not supported, `autosize` does it. */
  @supports (field-sizing: content) {
    textarea {
      field-sizing: content;
    }
  }
</style>
