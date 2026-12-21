const PNG_SIGNATURE = [137, 80, 78, 71, 13, 10, 26, 10];

/**
 * Start of the iTXt chunk data ZPix writes with Pillow's `add_itxt("prompt", ...)`:
 * keyword, then null compression flag and method, empty language tag and
 * translated keyword, each string ending with a null byte.
 */
const PROMPT_HEADER = new TextEncoder().encode("prompt\0\0\0\0\0");

/** Read the prompt ZPix embedded into an image, or null if there is none. */
export async function read_prompt(image: Blob): Promise<string | null> {
  const bytes = new Uint8Array(await image.arrayBuffer());
  if (!PNG_SIGNATURE.every((byte, i) => bytes[i] === byte)) return null;

  const view = new DataView(bytes.buffer);
  const decoder = new TextDecoder();

  // Each chunk holds its data length, its type, its data and a CRC.
  for (let offset = PNG_SIGNATURE.length; offset + 8 <= bytes.length;) {
    const length = view.getUint32(offset);
    const type = decoder.decode(bytes.subarray(offset + 4, offset + 8));
    const data = bytes.subarray(offset + 8, offset + 8 + length);
    offset += 12 + length;

    // Pillow writes text chunks before image data.
    if (type === "IDAT") break;
    if (type === "iTXt" && PROMPT_HEADER.every((byte, i) => data[i] === byte)) {
      return decoder.decode(data.subarray(PROMPT_HEADER.length));
    }
  }

  return null;
}
