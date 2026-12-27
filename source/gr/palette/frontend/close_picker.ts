/**
 * Closes the picker open, if any, from a component which bundles its own copy
 * of this file: both sides only share an event on window.
 */

const CLOSE_EVENT = "palette-picker-close";

/** Close the picker open in the page, its color canceled. False if none was. */
export function close_picker(): boolean {
  // Canceled by the palette whose picker closes.
  return !window.dispatchEvent(new Event(CLOSE_EVENT, { cancelable: true }));
}

/** Call `close`, which tells whether it closed a picker, as `close_picker` is. */
export function on_close_picker(close: () => boolean): () => void {
  const on_close = (event: Event): void => {
    if (close()) event.preventDefault();
  };

  window.addEventListener(CLOSE_EVENT, on_close);
  return () => window.removeEventListener(CLOSE_EVENT, on_close);
}
