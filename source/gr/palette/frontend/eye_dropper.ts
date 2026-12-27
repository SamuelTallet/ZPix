/** Reads the images the page shows, pixel by pixel. */

import { rgb_to_hex } from "./color";

/** Side of a sample, in image pixels. Odd, for one of them to be its center. */
export const SAMPLE_SIZE = 9;

const CENTER = (SAMPLE_SIZE - 1) / 2;

/** Image pixel shown at a point of the viewport, as `object-fit` places it, centered. */
function pixel_at(image: HTMLImageElement, x: number, y: number): [number, number] {
  const { left, top, width, height } = image.getBoundingClientRect();
  const { naturalWidth, naturalHeight } = image;
  const { objectFit } = getComputedStyle(image);

  let scale_x = width / naturalWidth;
  let scale_y = height / naturalHeight;
  if (objectFit === "contain") scale_x = scale_y = Math.min(scale_x, scale_y);
  else if (objectFit === "cover") scale_x = scale_y = Math.max(scale_x, scale_y);

  return [
    Math.floor((x - left - width / 2) / scale_x + naturalWidth / 2),
    Math.floor((y - top - height / 2) / scale_y + naturalHeight / 2),
  ];
}

/**
 * Draw the pixels around a point of the viewport, of the topmost image there
 * and the layers it stacks with, whatever covers them, e.g. a tool overlay.
 *
 * Returns the color of the center one, as `#RRGGBB`. Null if there is none,
 * e.g. in the letterbox bands of an image, or if it's transparent.
 */
export function sample(context: CanvasRenderingContext2D, x: number, y: number): string | null {
  // Topmost first. No natural size: not loaded.
  const images = document
    .elementsFromPoint(x, y)
    .filter((el) => el instanceof HTMLImageElement)
    .filter((image) => image.naturalWidth && image.naturalHeight);
  const layers = images.filter((image) => image.parentElement === images[0].parentElement);

  context.clearRect(0, 0, SAMPLE_SIZE, SAMPLE_SIZE);
  // Pixels as is, even of an image whose natural size isn't the one of its file.
  context.imageSmoothingEnabled = false;
  for (const layer of layers.toReversed()) {
    const [px, py] = pixel_at(layer, x, y);
    context.drawImage(
      layer,
      px - CENTER,
      py - CENTER,
      SAMPLE_SIZE,
      SAMPLE_SIZE,
      0,
      0,
      SAMPLE_SIZE,
      SAMPLE_SIZE,
    );
  }

  const [r, g, b, alpha] = context.getImageData(CENTER, CENTER, 1, 1).data;
  return alpha ? rgb_to_hex([r, g, b]) : null;
}
