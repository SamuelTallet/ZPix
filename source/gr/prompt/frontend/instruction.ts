/**
 * Lists of an Ideogram instruction caption: what to change and to keep of the
 * reference images. The instruction tools edit the entries with a box: in the
 * instruction prop, or in the caption of a raw prompt.
 *
 * See https://github.com/ideogram-oss/ideogram4.6/blob/main/docs/prompting.md#instruction-caption-schema
 */

import { is_bbox, is_object, parse_caption, type Bbox, type Json } from "./composition";

export type InstructionListKey =
  | "content_change_instructions"
  | "content_that_stay_the_same"
  | "style_change_instructions"
  | "style_that_stay_the_same";

/**
 * Entry of a list. A raw caption may hold any key.
 *
 * The official schema has no box here, yet the model follows them, as `[y_min,
 * x_min, y_max, x_max]` from 0 to 1000: `bbox` is a place in the image to
 * generate, and `reference_bbox_1` one in the first reference image.
 */
export interface InstructionEntry {
  type?: unknown;
  desc?: unknown;
  bbox?: unknown;
  reference_bbox_1?: unknown;
  [key: string]: unknown;
}

export type Instruction = Record<InstructionListKey, InstructionEntry[]>;

/** Entry and the list it is in. */
export interface ListedEntry {
  list: InstructionListKey;
  entry: InstructionEntry;
}

/** Keys of the lists, in schema order. */
const INSTRUCTION_LISTS: InstructionListKey[] = [
  "content_change_instructions",
  "content_that_stay_the_same",
  "style_change_instructions",
  "style_that_stay_the_same",
];

export const EMPTY_INSTRUCTION: Instruction = {
  content_change_instructions: [],
  content_that_stay_the_same: [],
  style_change_instructions: [],
  style_that_stay_the_same: [],
};

/** Tool drawing the entries of one type: see `ENTRY_TYPES`. */
export type InstructionToolName =
  | `${"object" | "character" | "text"}_${"add" | "modify" | "remove"}`
  | `${"object" | "character"}_move`;

/**
 * Type of the entries each tool adds, as named in
 * https://github.com/ideogram-oss/ideogram4.6/blob/main/src/ideogram4/magic_prompt_system_prompts/image_to_image_v1.txt
 */
const ENTRY_TYPES: Record<InstructionToolName, string> = {
  object_add: "object_add",
  object_modify: "object_reference:object_modify",
  object_remove: "object_remove",
  object_move: "object_reference:object_move",
  character_add: "character_add",
  character_modify: "character_reference:character_modify",
  character_remove: "character_remove",
  character_move: "character_reference:character_move",
  text_add: "text_add",
  text_modify: "text_reference:text_modify",
  text_remove: "text_remove",
};

export const INSTRUCTION_TOOLS = Object.keys(ENTRY_TYPES) as InstructionToolName[];

/** Entries of all lists, in schema order. */
export function listed_entries(instruction: Instruction): ListedEntry[] {
  return INSTRUCTION_LISTS.flatMap((list) => instruction[list].map((entry) => ({ list, entry })));
}

/** Instruction of entries: the reverse of `listed_entries`. */
export function to_instruction(entries: ListedEntry[]): Instruction {
  return Object.fromEntries(
    INSTRUCTION_LISTS.map((key) => [
      key,
      entries.filter(({ list }) => list === key).map(({ entry }) => entry),
    ]),
  ) as Instruction;
}

/**
 * Entry a tool adds, to describe. What it removes isn't in the image to generate:
 * with a `bbox`, the model draws it again there. What it moves goes nowhere yet:
 * user drags it from there.
 */
export function new_entry(tool: InstructionToolName, bbox: Bbox): InstructionEntry {
  const entry = { type: ENTRY_TYPES[tool], desc: "" };

  if (is_move(tool)) return { ...entry, reference_bbox_1: bbox, bbox };

  return { ...entry, [tool.endsWith("_remove") ? "reference_bbox_1" : "bbox"]: bbox };
}

function is_move(tool: InstructionToolName | null): boolean {
  return tool === "object_move" || tool === "character_move";
}

/** Tool of an entry, null if none adds its type. */
export function tool_of({ type }: InstructionEntry): InstructionToolName | null {
  if (typeof type !== "string") return null;

  const name = type.replace(/^.*:/, "");
  return INSTRUCTION_TOOLS.find((tool) => tool === name) ?? null;
}

/** Box of an entry the canvas shows, null if none. */
export function box_of({ bbox, reference_bbox_1 }: InstructionEntry): Bbox | null {
  if (is_bbox(bbox)) return bbox;
  return is_bbox(reference_bbox_1) ? reference_bbox_1 : null;
}

/** Entry with the box `box_of` tells replaced. */
export function with_box(entry: InstructionEntry, bbox: Bbox): InstructionEntry {
  return { ...entry, [is_bbox(entry.bbox) ? "bbox" : "reference_bbox_1"]: bbox };
}

/** Entry of a move with the box it starts from replaced. */
export function with_start(entry: InstructionEntry, bbox: Bbox): InstructionEntry {
  return { ...entry, reference_bbox_1: bbox };
}

/** Box a move starts from, null if the entry isn't one, or goes nowhere. */
export function start_of(entry: InstructionEntry): Bbox | null {
  const { bbox, reference_bbox_1: start } = entry;
  return is_move(tool_of(entry)) && is_bbox(bbox) && is_bbox(start) ? start : null;
}

/** Caption of a raw prompt, a plain text one being its high-level instruction. Null if broken. */
function parse_instruction_caption(value: string): Json | null {
  return parse_caption(value, (text) => ({
    instruction_caption: { high_level_instruction: text },
  }));
}

/** Lists of the caption of a raw prompt, null if they can't be edited, e.g. as user types it. */
export function raw_instruction(value: string): Instruction | null {
  const instruction = parse_instruction_caption(value)?.instruction_caption;
  if (!is_object(instruction)) return null;

  const lists = INSTRUCTION_LISTS.map((key) => [key, instruction[key] ?? []]);
  const are_valid = lists.every(([, list]) => Array.isArray(list) && list.every(is_object));
  return are_valid ? (Object.fromEntries(lists) as Instruction) : null;
}

/** Raw prompt with the lists of its caption replaced, as compact JSON. */
export function with_raw_instruction(value: string, lists: Instruction): string {
  const caption = parse_instruction_caption(value)!;
  caption.instruction_caption = { ...(caption.instruction_caption as Json), ...lists };

  return JSON.stringify(caption);
}
