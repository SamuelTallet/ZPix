export interface PromptProps {
  value: string | null;
  placeholder: string | null;
  drop_tooltip: string | null;
}

export interface PromptEvents {
  change: never;
  input: never;
}

export interface ExampleProps {
  value: string | null;
}
