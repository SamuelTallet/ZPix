import type { FileData } from "@gradio/client";
import type { ILoadingStatus as LoadingStatus } from "@gradio/statustracker";

/** Size of an image, in pixels. */
export interface Size {
  width: number;
  height: number;
}

export interface LayerData {
  object: FileData;
  imported: boolean;
  source_file: string | null;
}

export interface DocData {
  layers: LayerData[];
}

export interface CanvasData {
  docs: DocData[];
  index: number | null;
}

/** Ongoing pan: its pointer, and where pointer and zoom center were at start. */
export interface Pan {
  id: number;
  client: [number, number];
  center: [number, number];
}

export interface FullscreenButtonProps {
  fullscreen: boolean;
  onclick: (fullscreen: boolean) => void;
  label: string;
  exit_label: string;
  /** Whether pointer is over the area of the shortcut. */
  hovered: () => boolean;
}

export interface CanvasProps {
  value: CanvasData | null;
  tools: number[][];
  buttons: "fullscreen"[];
  fullscreen_tooltip: string;
  exit_fullscreen_tooltip: string;
  result_tooltip: string;
  imported_tooltip: string;
  placeholder: string | null;
  max_zoom_levels: number;
  pan_tooltip: string;
  height: number | string | null;
  /** Width and height of the blank document. */
  blank_size: [number, number] | null;
}

export interface DocEventData {
  index: number;
  path: string;
}

export interface ToolEventData {
  tool: number | null;
}

export interface CanvasEvents {
  change: never;
  input: never;
  select: DocEventData;
  doc_added: DocEventData;
  doc_deleted: DocEventData;
  doc_dropped: DocEventData;
  thumb_click: DocEventData;
  tool_selected: ToolEventData;
  empty: never;
  filled: never;
  error: string;
  clear_status: LoadingStatus;
}
