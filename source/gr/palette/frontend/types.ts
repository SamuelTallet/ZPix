import type { Hsv } from "./color";

export interface PaletteLabels {
  /** Tooltip of the button adding a color. */
  add: string;
  /** Tooltip of a color. */
  edit: string;
  /** Tooltip of the button picking a color from an image. */
  pick: string;
  /** Tooltip of the button removing the color being picked. */
  remove: string;
  /** Tooltip of the button of the picker switching to a hex field. */
  hex: string;
  /** Tooltip of the button of the picker switching to RGB fields. */
  rgb: string;
  /** Text of this button while the picker shows RGB fields. */
  rgb_label: string;
  /** Tooltips of the RGB fields. */
  red: string;
  green: string;
  blue: string;
}

export interface PaletteProps {
  value: string[] | null;
  max_colors: number;
  add_tooltip: string;
  edit_tooltip: string;
  pick_tooltip: string;
  remove_tooltip: string;
  hex_tooltip: string;
  rgb_tooltip: string;
  rgb_label: string;
  red_tooltip: string;
  green_tooltip: string;
  blue_tooltip: string;
}

export interface PaletteEvents {
  change: never;
  input: never;
}

export interface PaletteEditorProps {
  /** Colors, as `#RRGGBB`. */
  colors: string[];
  max: number;
  /** Colors user edited, all of them. */
  onchange: (colors: string[]) => void;
  labels: PaletteLabels;
}

export interface ColorPickerProps {
  color: Hsv;
  /** Color as user picks it, while dragging too. */
  oninput: (color: Hsv) => void;
  onremove: () => void;
  labels: PaletteLabels;
}

export interface EyeDropperProps {
  /** Takes the color picked, as `#RRGGBB`, null if canceled. */
  onclose: (color: string | null) => void;
}

export interface ExampleProps {
  value: string[] | null;
}
