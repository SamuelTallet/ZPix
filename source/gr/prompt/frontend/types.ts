import type { Snippet } from "svelte";
import type { SvelteMap } from "svelte/reactivity";
import type { Bbox, Composition, Element, ElementType } from "./composition";
import type { Instruction, InstructionToolName } from "./instruction";

/** File the app serves. */
export interface ServedFile {
  url: string;
}

export interface ElementToolLabels {
  enable: string;
  disable: string;
  draw: string;
}

export interface ElementToolsLabels {
  obj_tool: ElementToolLabels;
  text_tool: ElementToolLabels;
  desc: string;
  text: string;
  add_color: string;
  edit_color: string;
  pick_color: string;
  remove_color: string;
  hex_color: string;
  rgb_color: string;
  rgb_label: string;
  red: string;
  green: string;
  blue: string;
  edit: string;
  delete: string;
}

export interface InstructionLabels {
  tools: Record<InstructionToolName, ElementToolLabels>;
  desc: string;
  reference: string;
  edit: string;
  delete: string;
}

export interface PromptProps {
  value: string | null;
  placeholder: string | null;
  drop_tooltip: string | null;
  /** HTML ID of an element out of the prompt taking its drops too. */
  drop_elem_id: string | null;
  repr_toggle_label: string | null;
  show_raw_repr: boolean;
  clear_label: string | null;
  /** Element types whose tool shows in the canvas toolbar. */
  bbox_tools: ElementType[];
  /** Whether the prompt is an instruction, which describes an edit of reference images. */
  edit_mode: boolean;
  composition: Composition | null;
  canvas_id: number | null;
  /** Canvas tool ID of each element tool. */
  element_tool_ids: Record<ElementType, number>;
  element_tool_labels: ElementToolsLabels;
  instruction: Instruction | null;
  /** First reference image, which the instruction tools show. */
  reference_image: ServedFile | null;
  /** Canvas tool ID of each instruction tool. */
  instruction_tool_ids: Record<InstructionToolName, number>;
  instruction_labels: InstructionLabels;
}

export interface PromptEvents {
  change: never;
  input: never;
  clear: never;
  repr_toggle: never;
  composition_edit: Composition;
  instruction_edit: Instruction;
  subject_search: never;
  palette_closed: never;
}

export interface ExampleProps {
  value: string | null;
}

export interface LucideIconProps {
  /** Shapes of the icon. */
  children: Snippet;
}

export interface EditorFieldProps {
  value: string;
  placeholder: string;
  /** Whether it stands out, on one line until its text needs more. */
  heading?: boolean;
  onedit: (value: string) => void;
}

export interface BboxOverlayProps {
  /** Elements of the composition, null while the raw caption is broken. */
  elements: Element[] | null;
  /** Edited elements, all of them. */
  onedit: (elements: Element[]) => void;
  /** Type of the elements a drag draws: of the active tool. */
  draw_type: ElementType;
  labels: ElementToolsLabels;
  /** Canvas area: a press in it out of the overlay unselects. */
  area: HTMLElement;
  /** Part of the displayed document in view, once zoomed. */
  view: Bbox;
}

export interface InstructionOverlayProps {
  /** Lists of the instruction, null while the raw caption is broken. */
  instruction: Instruction | null;
  /** Edited lists, all of them. */
  onedit: (instruction: Instruction) => void;
  /** Active tool: of the entries a drag draws. */
  tool: InstructionToolName;
  /** Activate another tool. */
  onswitch: (tool: InstructionToolName) => void;
  reference_image: ServedFile | null;
  /** Subjects found in the boxes moves start from, by image and box. Reactive. */
  subjects: SvelteMap<string, Bbox>;
  /** Find the subject a box frames in the reference image. */
  find_subject: (bbox: Bbox) => Promise<Bbox>;
  labels: InstructionLabels;
  /** Canvas area: a press in it out of the overlay unselects. */
  area: HTMLElement;
  /** Part of the displayed document in view, once zoomed. */
  view: Bbox;
}

/** Box shown: its index among what the overlay edits, and its caption. */
export interface Box {
  index: number;
  bbox: Bbox;
  caption: string;
  /** Where what moves to it comes from. */
  start?: Bbox;
  /** Subject `start` frames, once found: the preview zooms on it. */
  subject?: Bbox;
}

/** Which box of a move: where it starts or ends. Any other box is an end. */
export type BoxPart = "start" | "end";

export interface MoveFlowProps {
  start: Bbox;
  end: Bbox;
}

/** Straight path from a point, in pixels, and its angle, in radians. */
export interface FlowPath {
  x: number;
  y: number;
  length: number;
  angle: number;
}

export interface BoxLayerProps {
  /** Boxes edited. */
  boxes: Box[];
  /** Boxes shown but not edited, faint and without caption if they ignore clicks. */
  ghosts?: Box[];
  /** Image things move in, previewed where they go. */
  moved_image?: ServedFile | null;
  /** Whether nothing can be edited. */
  locked: boolean;
  /** Whether captions go inside boxes, rather than above. */
  captions_inside: boolean;
  /** Whether a click on a box focuses its text, where Delete still deletes the box. */
  click_to_type?: boolean;
  draw_tooltip: string;
  edit_tooltip: string;
  delete_tooltip: string;
  /** Canvas area: a press in it out of the layer unselects. */
  area: HTMLElement;
  /** Part of the displayed document in view, once zoomed. */
  view: Bbox;
  /** Add what user drew a box for, and tell its index. */
  ondraw: (bbox: Bbox) => number;
  /** Move or resize a box. */
  onresize: (index: number, bbox: Bbox, part: BoxPart) => void;
  ondelete: (index: number) => void;
  /** Make a ghost clicked one of the boxes edited. Without it, ghosts ignore clicks. */
  onswitch?: (index: number) => void;
  /** Fields of the editor of a box, one above the other. */
  fields?: Snippet<[number]>;
  /** Last row of the editor, before the delete button. */
  row: Snippet<[number]>;
}

/** Edge or corner a handle resizes: sides of the bbox it moves. */
export type Handle = "n" | "s" | "w" | "e" | "nw" | "ne" | "sw" | "se";

/**
 * Ongoing gesture: drawing a box, or moving or resizing the one of an
 * element. Drawing resizes from the bottom right a box empty at press.
 */
export interface Gesture {
  pointer: number;
  kind: Handle | "move";
  /** Index of the element moved or resized, null while drawing. */
  index: number | null;
  part: BoxPart;
  /** Index of the ghost pressed, null if none: a drag draws over it, a click edits it. */
  ghost: number | null;
  /** Pointer at press: in client pixels, and as `[y, x]` in bbox scale. */
  client: [number, number];
  start: [number, number];
  /** Box at press, and as it is now. */
  start_bbox: Bbox;
  bbox: Bbox;
  /** Whether pointer went past the drag threshold: else it's a click. */
  moved: boolean;
}
