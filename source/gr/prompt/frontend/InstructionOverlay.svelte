<!--
	Edits of an instruction with a box, over a blank document of a canvas showing
	the first reference image. The active tool edits its own, and shows the others:
	a click on one activates its tool. The one clicked shows an editor of its text.
-->
<script lang="ts">
  import BoxLayer from "./BoxLayer.svelte";
  import { as_text, BBOX_SCALE, percent, type Bbox } from "./composition";
  import EditorField from "./EditorField.svelte";
  import {
    box_of,
    listed_entries,
    new_entry,
    start_of,
    to_instruction,
    tool_of,
    with_box,
    with_start,
    type InstructionEntry,
  } from "./instruction";
  import type { Box, BoxPart, InstructionOverlayProps } from "./types";

  let {
    instruction,
    onedit,
    tool,
    onswitch,
    reference_image,
    subjects,
    find_subject,
    labels,
    area,
    view,
  }: InstructionOverlayProps = $props();

  /** Entries of all lists, those of the first one first. */
  const entries = $derived(instruction ? listed_entries(instruction) : []);

  /** Boxes of all tools. */
  const boxes: Box[] = $derived(
    entries.flatMap(({ entry }, index) => {
      const bbox = box_of(entry);
      const start = start_of(entry) ?? undefined;
      const subject = start && subjects.get(subject_key(start));
      return bbox ? [{ index, bbox, caption: as_text(entry.desc), start, subject }] : [];
    }),
  );

  /** Boxes of the other tools: shown, for user to see all they ask, not edited until clicked. */
  const ghosts = $derived(boxes.filter((box) => !is_edited(box)));

  // Until its subject is found, a move previews all its box frames.
  $effect(() => {
    for (const { start } of boxes) {
      if (!start) continue;

      const key = subject_key(start);
      if (subjects.has(key)) continue;

      subjects.set(key, start);
      find_subject(start).then((subject) => subjects.set(key, subject));
    }
  });

  /** A box frames something else in another image. */
  function subject_key(start: Bbox): string {
    return `${reference_image?.url} ${start}`;
  }

  /** Does the active tool edit a box? Its own, or one of no tool. */
  function is_edited({ index }: Box): boolean {
    const name = tool_of(entries[index].entry);
    return name === null || name === tool;
  }

  /** Add what the tool does to the content to change, and tell its index among all entries. */
  function add(bbox: Bbox): number {
    const list = "content_change_instructions";
    const index = instruction![list].length;
    onedit(to_instruction([...entries, { list, entry: new_entry(tool, bbox) }]));
    return index;
  }

  /** Move or resize a box of an entry. */
  function resize(index: number, bbox: Bbox, part: BoxPart): void {
    edit(index, (entry) => (part === "start" ? with_start(entry, bbox) : with_box(entry, bbox)));
  }

  function edit(index: number, change: (entry: InstructionEntry) => InstructionEntry): void {
    onedit(
      to_instruction(
        entries.map((listed, i) =>
          i === index ? { ...listed, entry: change(listed.entry) } : listed,
        ),
      ),
    );
  }
</script>

<!--
	Stretched to the size of the image to generate, as the model takes the places
	in the reference in proportion of it: one scale does for all tools, and a box
	drawn has the shape it will have.
-->
{#if reference_image}
  <img class="reference" src={reference_image.url} alt="" />
  <div class="label" style:--top={percent(view[0])} style:--right={percent(BBOX_SCALE - view[3])}>
    {labels.reference}
  </div>
{/if}

<BoxLayer
  boxes={boxes.filter(is_edited)}
  {ghosts}
  moved_image={reference_image}
  locked={!instruction}
  captions_inside
  click_to_type
  draw_tooltip={labels.tools[tool].draw}
  edit_tooltip={labels.edit}
  delete_tooltip={labels.delete}
  {area}
  {view}
  ondraw={add}
  onresize={resize}
  ondelete={(index) => onedit(to_instruction(entries.filter((_entry, i) => i !== index)))}
  onswitch={(index) => onswitch(tool_of(entries[index].entry)!)}
>
  {#snippet row(index)}
    {@const entry = entries[index]?.entry ?? {}}
    <EditorField
      placeholder={labels.desc}
      value={as_text(entry.desc)}
      onedit={(desc) => edit(index, (e) => ({ ...e, desc }))}
    />
  {/snippet}
</BoxLayer>

<style>
  /* Over the displayed document, on white as ZPix flattens it. */
  .reference {
    position: absolute;
    inset: 0;
    z-index: 2;
    width: 100%;
    height: 100%;
    object-fit: fill;
    background: white;
  }

  /*
		Discreet, but readable on any image. Under the boxes, and a press through it
		draws. In the corner of what is in view.
	*/
  .label {
    position: absolute;
    top: calc(var(--top) + var(--spacing-lg));
    right: calc(var(--right) + var(--spacing-lg));
    z-index: 2;
    border-radius: var(--radius-sm);
    background: rgb(0 0 0 / 0.6);
    backdrop-filter: blur(6px);
    padding: 7px;
    color: white;
    font-size: var(--text-sm);
    line-height: 1;
    /* Else font ascent and descent offset text vertically. */
    text-box: trim-both cap alphabetic;
    white-space: nowrap;
    pointer-events: none;
  }
</style>
