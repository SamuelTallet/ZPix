/*
 * ZPix Gradio app custom JavaScript.
 */

// Delegate events to work with Gradio rendering.

// Capture phase to decide before Gradio handles the drop.
document.addEventListener("drop", uploadDroppedImage, true)

// On Windows, a file drop leaves focus to the file explorer:
// ZPix launcher takes it back. Capture as the above can stop it.
document.addEventListener("drop", () => {
    window.chrome?.webview?.postMessage("getWindowFocus")
}, true)

// Space would press a focused button or scroll the page: keep it for
// text fields, e.g. the prompt or a dropdown taking a custom value.
// Canvas still gets it to pan (see its window listener).
// Keyup too, since some browsers press a button on it.
for (const type of ["keydown", "keyup"]) {
    document.addEventListener(type, (event) => {
        const textField = "textarea, input:not([type]), input[type=text], [contenteditable]"
        if (event.code === "Space" && !event.target.matches?.(textField)) {
            event.preventDefault()
        }
    })
}

// Pointer events can't reach the app blurred behind the terms of use,
// but Tab could: send focus back to their accept button.
document.addEventListener("focusin", (event) => {
    if (event.target.closest?.(".blurred")) {
        document.querySelector("#tou-card button")?.focus()
    }
})

// A refresh can close the server (see app.unload)
// or disturb the app state.
if (performance.getEntriesByType("navigation")[0]?.type === "reload") {
    const notice = document.createElement("div")
    notice.className = "refresh-notice"
    notice.textContent = "Page reload broke app."
    notice.textContent += " Close this tab or window and run ZPix again."
    document.body.replaceChildren(notice)
}

/**
 * Upload an image dropped from the canvas, to add it as a reference,
 * since Gradio only reads dropped files.
 * @param {DragEvent} event
 */
async function uploadDroppedImage(event) {
    const zone = event.target.closest?.("#reference-images")
    if (!zone) return

    // Gradio uploads from this file input, which it removes from a single
    // reference image zone once one was added, then crashes on the next drop.
    const input = zone.querySelector("input[type=file]")
    if (!input) {
        event.preventDefault()
        event.stopPropagation()
        // Let Gradio clear the drag highlight of the drop we just stopped.
        event.target.dispatchEvent(new DragEvent("dragleave", { bubbles: true }))
        return
    }

    const imageUrl = event.dataTransfer.getData("text/uri-list")
    // Chrome drops a canvas image as a file, Firefox and select tools
    // as its URL.
    if (!imageUrl || event.dataTransfer.files.length) return

    event.preventDefault() // Firefox would write the URL in the hidden textarea.

    const response = await fetch(imageUrl)
    if (!response.ok) return // Image file was deleted meanwhile.

    const blob = await response.blob()
    const transfer = new DataTransfer()
    transfer.items.add(new File([blob], "image.png", { type: blob.type }))

    input.files = transfer.files
    input.dispatchEvent(new Event("change"))
}
