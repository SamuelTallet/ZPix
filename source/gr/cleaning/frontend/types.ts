export interface CleaningItem {
  id: string;
  label: string;
  /** Bytes freed by cleaning it, or null while being measured. */
  size: number | null;
}

export interface CleaningValue {
  items: CleaningItem[];
  selected: string[];
}

export interface CleaningProps {
  value: CleaningValue | null;
  title: string | null;
  clean_label: string;
  cancel_label: string;
  /** Bytes in a kilobyte when showing sizes. */
  size_base: 1000 | 1024;
}

export interface CleaningEvents {
  clean: never;
  close: never;
}
