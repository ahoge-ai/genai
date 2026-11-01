/** Presentation hints carried by `.meta()` on input fields and exported into JSON Schema. */
export interface FieldMeta {
  label?: string;
  description?: string;
  control?: "text" | "textarea" | "number" | "slider" | "select" | "seed" | "toggle";
  /** Choice options are entries of a host catalog, e.g. "scheduler". */
  catalog?: string;
  step?: number;
  group?: string;
  order?: number;
}

/** Presentation hints on an action's output schema. */
export interface OutputMeta {
  kind: "image" | "video";
}
