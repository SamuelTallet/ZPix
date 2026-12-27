<!--
	Bounding boxes of the elements of a composition of the type of the active
	tool, over the displayed document of a canvas. The text tool shows objects
	faint, without caption, not edited. The element clicked shows an editor of
	its text, if a text element, description and palette.
-->
<script lang="ts">
  import PaletteEditor from "gradio_palette/PaletteEditor.svelte";
  import BoxLayer from "./BoxLayer.svelte";
  import {
    as_text,
    colors_of,
    is_bbox,
    MAX_ELEMENT_COLORS,
    new_element,
    type_of,
    with_bbox,
    with_colors,
    with_desc,
    with_text,
    type Bbox,
    type Element,
    type ElementType,
  } from "./composition";
  import EditorField from "./EditorField.svelte";
  import type { BboxOverlayProps, Box } from "./types";

  let { elements, onedit, draw_type, labels, area, view }: BboxOverlayProps = $props();

  // Each tool edits the elements of its type only.
  const boxes = $derived(boxes_of(draw_type));

  /** Boxes of the objects, as the text tool draws: shown, to place texts on them, not edited. */
  const ghosts = $derived(draw_type === "text" ? boxes_of("obj") : []);

  /** Elements of a type with a box. */
  function boxes_of(type: ElementType): Box[] {
    return (elements ?? []).flatMap((element, index) =>
      type_of(element) === type && is_bbox(element.bbox)
        ? [{ index, bbox: element.bbox, caption: caption(element) }]
        : [],
    );
  }

  /** Text the element renders, quoted, else its description. */
  function caption(element: Element): string {
    const text = as_text(element.text);
    return text ? `"${text}"` : as_text(element.desc);
  }

  /** Add an element, and tell its index. */
  function add(bbox: Bbox): number {
    const index = elements!.length;
    onedit([...elements!, new_element(draw_type, bbox)]);
    return index;
  }

  function edit(index: number, change: (element: Element) => Element): void {
    onedit(elements!.map((element, i) => (i === index ? change(element) : element)));
  }
</script>

<!--
	The caption of an object goes inside its box, not to cover the objects next to
	it, e.g. panels of a grid. The one of a text goes above, as texts rendered may
	overlap.
-->
<BoxLayer
  {boxes}
  {ghosts}
  locked={!elements}
  captions_inside={draw_type === "obj"}
  draw_tooltip={labels[`${draw_type}_tool`].draw}
  edit_tooltip={labels.edit}
  delete_tooltip={labels.delete}
  {area}
  {view}
  ondraw={add}
  onresize={(index, bbox) => edit(index, (element) => with_bbox(element, bbox))}
  ondelete={(index) => onedit(elements!.filter((_element, i) => i !== index))}
>
  <!-- In schema key order. -->
  {#snippet fields(index)}
    {@const element = elements?.[index] ?? {}}
    {#if type_of(element) === "text"}
      <!-- Multiline: the text may break lines. -->
      <EditorField
        heading
        placeholder={labels.text}
        value={as_text(element.text)}
        onedit={(text) => edit(index, (e) => with_text(e, text))}
      />
    {/if}
    <EditorField
      placeholder={labels.desc}
      value={as_text(element.desc)}
      onedit={(desc) => edit(index, (e) => with_desc(e, desc))}
    />
  {/snippet}

  <!-- Colors, as many as the schema allows. -->
  {#snippet row(index)}
    <PaletteEditor
      colors={colors_of(elements?.[index] ?? {})}
      max={MAX_ELEMENT_COLORS}
      onchange={(colors) => edit(index, (e) => with_colors(e, colors))}
      labels={{
        add: labels.add_color,
        edit: labels.edit_color,
        pick: labels.pick_color,
        remove: labels.remove_color,
        hex: labels.hex_color,
        rgb: labels.rgb_color,
        rgb_label: labels.rgb_label,
        red: labels.red,
        green: labels.green,
        blue: labels.blue,
      }}
    />
  {/snippet}
</BoxLayer>
