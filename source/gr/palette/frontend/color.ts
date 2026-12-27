/** Colors as the Ideogram schema writes them, `#RRGGBB`, and as a picker edits them, in HSV. */

/** Hue from 0 to 360, saturation and value from 0 to 1. */
export type Hsv = [number, number, number];

const HEX_COLOR = /^#?([0-9a-f]{6})$/i;
const RGB_COLOR = /^(\d{1,3})[\s,]+(\d{1,3})[\s,]+(\d{1,3})$/;

/** `#RRGGBB` of a hex color, with or without `#`, in any case. Null if it isn't one. */
export function normalized_hex(text: string): string | null {
  const match = HEX_COLOR.exec(text.trim());
  return match ? `#${match[1].toUpperCase()}` : null;
}

/** Red, green and blue, integers from 0 to 255. */
export function hex_to_rgb(hex: string): number[] {
  return [1, 3, 5].map((i) => parseInt(hex.slice(i, i + 2), 16));
}

export function rgb_to_hex(rgb: number[]): string {
  return `#${rgb.map((level) => level.toString(16).padStart(2, "0")).join("")}`.toUpperCase();
}

/** Red, green and blue of a color written `R, G, B`. Null if it isn't one. */
export function parsed_rgb(text: string): number[] | null {
  const levels = RGB_COLOR.exec(text.trim())?.slice(1).map(Number);
  return levels?.every((level) => level <= 255) ? levels : null;
}

/** Whether a color is close to white: every channel above those of the border gray. */
export function is_near_white(hex: string): boolean {
  return Math.min(...hex_to_rgb(hex)) >= 232;
}

export function hex_to_hsv(hex: string): Hsv {
  const [r, g, b] = hex_to_rgb(hex).map((level) => level / 255);
  const max = Math.max(r, g, b);
  const delta = max - Math.min(r, g, b);

  let hue = 0;
  if (delta) {
    if (max === r) hue = (g - b) / delta;
    else if (max === g) hue = (b - r) / delta + 2;
    else hue = (r - g) / delta + 4;
  }

  return [(hue * 60 + 360) % 360, max ? delta / max : 0, max];
}

export function hsv_to_hex([hue, saturation, value]: Hsv): string {
  const channel = (n: number): number => {
    const k = (n + hue / 60) % 6;
    return Math.round((value - value * saturation * Math.max(0, Math.min(k, 4 - k, 1))) * 255);
  };

  return rgb_to_hex([channel(5), channel(3), channel(1)]);
}
