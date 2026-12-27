<!-- Field of the editor of a box: text right on the popover, growing with it. -->
<script lang="ts">
  import type { EditorFieldProps } from "./types";

  let { value, placeholder, heading = false, onedit }: EditorFieldProps = $props();
</script>

<textarea
  class:heading
  rows={heading ? 1 : 2}
  {placeholder}
  spellcheck="false"
  {value}
  oninput={(event) => onedit(event.currentTarget.value)}
></textarea>

<style>
  /* As the prompt: text right on the block, no input box. */
  textarea {
    display: block;
    box-sizing: border-box;
    width: 100%;
    border: none;
    outline: none;
    background: transparent;
    padding: var(--spacing-md) 0;
    color: var(--body-text-color);
    font-weight: var(--input-text-weight);
    font-size: var(--input-text-size);
    resize: none;
    scrollbar-width: thin;
    scrollbar-color: var(--border-color-primary) transparent;
  }

  /* Grow with text, up to four lines, then scroll. */
  @supports (field-sizing: content) {
    textarea {
      field-sizing: content;
      box-sizing: content-box;
      min-height: 2lh;
      max-height: 4lh;
    }

    .heading {
      min-height: 1lh;
    }
  }

  /* Above the description, as what the element renders. */
  .heading {
    font-weight: 600;
    font-size: var(--text-lg);
  }

  textarea::placeholder {
    color: var(--input-placeholder-color);
  }
</style>
