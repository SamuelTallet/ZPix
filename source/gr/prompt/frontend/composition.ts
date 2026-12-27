/**
 * Elements of an Ideogram composition, which the bounding box tool edits: in
 * the composition prop, or in the caption of a raw prompt.
 *
 * See https://github.com/ideogram-oss/ideogram4.6/blob/main/docs/prompting.md#compositional_deconstruction
 */

import { normalized_hex } from "gradio_palette/color.ts";

/** `[y_min, x_min, y_max, x_max]`, from 0 to `BBOX_SCALE`, from the top left. */
export type Bbox = [number, number, number, number];

export const BBOX_SCALE = 1000;

/** Side of a bbox as a CSS length, in percent of the image. */
export function percent(side: number): string {
  return `${(side / BBOX_SCALE) * 100}%`;
}

/** Most colors the palette of an element holds. */
export const MAX_ELEMENT_COLORS = 5;

/** Type of an element: an object or a text. */
export type ElementType = "obj" | "text";

export const ELEMENT_TYPES: ElementType[] = ["obj", "text"];

/** Element: an object or a text. A raw caption may hold any key. */
export interface Element {
  type?: unknown;
  bbox?: unknown;
  text?: unknown;
  desc?: unknown;
  [key: string]: unknown;
}

export interface Composition {
  background: string;
  elements: Element[];
}

export type Json = Record<string, unknown>;

// Key order is strict: the model expects it.
const OBJ_KEYS = ["type", "bbox", "desc", "color_palette"];
const TEXT_KEYS = ["type", "bbox", "text", "desc", "color_palette"];

export function is_object(value: unknown): value is Json {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

export function is_bbox(value: unknown): value is Bbox {
  return (
    Array.isArray(value) &&
    value.length === 4 &&
    value.every((side) => Number.isInteger(side) && side >= 0 && side <= BBOX_SCALE) &&
    value[0] <= value[2] &&
    value[1] <= value[3]
  );
}

/** Text of a key of a raw caption, empty if it holds another type. */
export function as_text(value: unknown): string {
  return typeof value === "string" ? value : "";
}

/** Caption of a raw prompt, the one `from_text` makes of a plain text. Null if broken. */
export function parse_caption(value: string, from_text: (text: string) => Json): Json | null {
  if (!value.trimStart().startsWith("{")) return from_text(value.trim());

  try {
    const caption: unknown = JSON.parse(value);
    return is_object(caption) ? caption : null;
  } catch {
    return null;
  }
}

/** Caption of an image of a raw prompt, a plain text one being its description. */
function parse_image_caption(value: string): Json | null {
  return parse_caption(value, (text) => ({ high_level_description: text }));
}

/** Elements of the caption of a raw prompt, null if they can't be edited, e.g. as user types it. */
export function raw_elements(value: string): Element[] | null {
  const caption = parse_image_caption(value);
  // An instruction caption has no composition, nor takes one.
  if (caption && "instruction_caption" in caption) return null;

  const composition = caption?.compositional_deconstruction ?? {};
  if (!is_object(composition)) return null;

  const elements = composition.elements ?? [];
  return Array.isArray(elements) && elements.every(is_object) ? elements : null;
}

/** Raw prompt with the elements of its caption replaced, as compact JSON. */
export function with_raw_elements(value: string, elements: Element[]): string {
  const caption = parse_image_caption(value)!;
  const composition = caption.compositional_deconstruction;

  // Background comes first, and is required.
  caption.compositional_deconstruction = {
    background: "",
    ...(is_object(composition) ? composition : {}),
    elements,
  };

  return JSON.stringify(caption);
}

/** Type of an element: an object unless a text, e.g. if a raw caption lacks it. */
export function type_of(element: Element): ElementType {
  return element.type === "text" ? "text" : "obj";
}

/** Element with its keys in schema order, others after. */
function ordered(element: Element): Element {
  const keys = type_of(element) === "text" ? TEXT_KEYS : OBJ_KEYS;
  return {
    ...Object.fromEntries(keys.filter((key) => key in element).map((key) => [key, element[key]])),
    ...element,
  };
}

export function new_element(type: ElementType, bbox: Bbox): Element {
  return type === "text" ? { type, bbox, text: "", desc: "" } : { type, bbox, desc: "" };
}

export function with_bbox(element: Element, bbox: Bbox): Element {
  return ordered({ ...element, bbox });
}

export function with_desc(element: Element, desc: string): Element {
  return ordered({ ...element, desc });
}

/**
 * Colors of the palette of an element, as the schema writes them, `#RRGGBB`:
 * hex ones normalized, e.g. lowercase or without `#`, others black.
 */
export function colors_of(element: Element): string[] {
  const palette: unknown[] = Array.isArray(element.color_palette) ? element.color_palette : [];
  return palette.map((color) => (typeof color === "string" && normalized_hex(color)) || "#000000");
}

/** Element with this palette, or none if empty. */
export function with_colors(element: Element, colors: string[]): Element {
  const { color_palette: _, ...rest } = element;
  return ordered(colors.length ? { ...rest, color_palette: colors } : rest);
}

export function with_text(element: Element, text: string): Element {
  return ordered({ ...element, text });
}
