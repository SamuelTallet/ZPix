import type { Attachment } from "svelte/attachments";

/**
 * Attachment growing a textarea with its text, as Gradio's Textbox does. False
 * where the browser supports `field-sizing`, which the CSS rather uses.
 *
 * @param shown Reads the value and placeholder, to fit the height as they change.
 */
export function autosize(shown: () => unknown): Attachment<HTMLTextAreaElement> | false {
  if (CSS.supports("field-sizing", "content")) return false;

  return (textarea) => {
    const fit = (): void => {
      // Its margin takes its place while measured: a shorter page would scroll up.
      textarea.style.marginBottom = `${textarea.offsetHeight}px`;
      textarea.style.height = "0";
      textarea.style.height = `${textarea.scrollHeight}px`;
      textarea.style.marginBottom = "";
    };

    shown();
    fit();

    // Text wraps otherwise as the width changes, and has no height while hidden.
    // On next frame, as the observer can't report a resize it causes itself.
    const observer = new ResizeObserver(() => requestAnimationFrame(fit));
    observer.observe(textarea);

    return () => observer.disconnect();
  };
}
