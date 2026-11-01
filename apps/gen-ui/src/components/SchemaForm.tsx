import { ActionIcon, Group, NumberInput, Select, Slider, Stack, Switch, Text, TextInput, Textarea } from "@mantine/core";
import type { CatalogEntry, FieldMeta, JsonSchema } from "@ahoge/genai/protocol";

/** JSON Schema node as exported by hosts (subset), with FieldMeta keys. */
export interface FieldSchema extends FieldMeta {
  type?: string;
  enum?: (string | number)[];
  const?: unknown;
  default?: unknown;
  minimum?: number;
  maximum?: number;
  multipleOf?: number;
  minLength?: number;
}

interface ObjectSchema {
  properties?: Record<string, FieldSchema>;
  required?: string[];
}

export type FormValues = Record<string, unknown>;

export function initialValues(schema: JsonSchema): FormValues {
  const values: FormValues = {};
  for (const [key, field] of fields(schema)) {
    if (field.default !== undefined) values[key] = field.default;
    else if (field.const !== undefined) values[key] = field.const;
    else if (field.control === "seed") values[key] = randomSeed();
  }
  return values;
}

/** Client-side validation of the supported subset; the host validates again. */
export function validate(schema: JsonSchema, values: FormValues): Record<string, string> {
  const errors: Record<string, string> = {};
  const required = new Set((schema as ObjectSchema).required ?? []);
  for (const [key, field] of fields(schema)) {
    const v = values[key];
    const label = field.label ?? key;
    if (v === undefined || v === "") {
      if (required.has(key)) errors[key] = `${label} is required`;
      continue;
    }
    if (field.type === "string" && typeof v === "string" && field.minLength && v.length < field.minLength) {
      errors[key] = `${label} is required`;
    }
    if ((field.type === "number" || field.type === "integer") && typeof v === "number") {
      if (field.type === "integer" && !Number.isInteger(v)) errors[key] = `${label} must be a whole number`;
      else if (field.minimum !== undefined && v < field.minimum) errors[key] = `${label} must be at least ${field.minimum}`;
      else if (field.maximum !== undefined && v > field.maximum) errors[key] = `${label} must be at most ${field.maximum}`;
      else if (field.multipleOf && Math.abs(v / field.multipleOf - Math.round(v / field.multipleOf)) > 1e-9) {
        errors[key] = `${label} must be a multiple of ${field.multipleOf}`;
      }
    }
    if (field.enum && !field.enum.includes(v as string | number)) errors[key] = `${label} has an invalid value`;
  }
  return errors;
}

export function SchemaForm(props: {
  schema: JsonSchema;
  catalogs: Record<string, CatalogEntry[]>;
  values: FormValues;
  errors: Record<string, string>;
  onChange: (values: FormValues) => void;
}) {
  const { schema, catalogs, values, errors, onChange } = props;
  const set = (key: string, value: unknown) => onChange({ ...values, [key]: value });

  return (
    <Stack gap="sm">
      {fields(schema).map(([key, field]) => (
        <Field
          key={key}
          field={field}
          catalog={field.catalog ? catalogs[field.catalog] : undefined}
          value={values[key]}
          error={errors[key]}
          onChange={(v) => set(key, v)}
        />
      ))}
    </Stack>
  );
}

function Field(props: {
  field: FieldSchema;
  catalog?: CatalogEntry[];
  value: unknown;
  error?: string;
  onChange: (value: unknown) => void;
}) {
  const { field, catalog, value, error, onChange } = props;
  const label = field.label;
  const description = field.description;

  if (field.const !== undefined) return null;

  if (field.enum) {
    const byId = new Map(catalog?.map((e) => [e.id, e]));
    const data = field.enum.map((v) => ({ value: String(v), label: byId.get(String(v))?.label ?? String(v) }));
    return (
      <Select
        label={label}
        description={description}
        data={data}
        value={value === undefined ? null : String(value)}
        onChange={(v) => onChange(field.enum!.find((e) => String(e) === v))}
        error={error}
        allowDeselect={false}
        renderOption={({ option }) => (
          <Stack gap={0}>
            <Text size="sm">{option.label}</Text>
            {byId.get(option.value)?.description && (
              <Text size="xs" c="dimmed">
                {byId.get(option.value)!.description}
              </Text>
            )}
          </Stack>
        )}
      />
    );
  }

  switch (field.type) {
    case "string":
      return field.control === "textarea" ? (
        <Textarea
          label={label}
          description={description}
          autosize
          minRows={2}
          value={(value as string) ?? ""}
          onChange={(e) => onChange(e.currentTarget.value)}
          error={error}
        />
      ) : (
        <TextInput
          label={label}
          description={description}
          value={(value as string) ?? ""}
          onChange={(e) => onChange(e.currentTarget.value)}
          error={error}
        />
      );
    case "number":
    case "integer": {
      const step = field.step ?? field.multipleOf ?? (field.type === "integer" ? 1 : 0.1);
      const numberInput = (
        <NumberInput
          label={field.control === "slider" ? undefined : label}
          description={field.control === "slider" ? undefined : description}
          value={(value as number) ?? ""}
          onChange={(v) => onChange(typeof v === "number" ? v : undefined)}
          min={field.minimum}
          max={field.maximum}
          step={step}
          allowDecimal={field.type !== "integer"}
          error={field.control === "slider" ? undefined : error}
          w={field.control === "slider" ? 110 : undefined}
          rightSection={
            field.control === "seed" ? (
              <ActionIcon variant="subtle" onClick={() => onChange(randomSeed())} aria-label="Random seed">
                🎲
              </ActionIcon>
            ) : undefined
          }
        />
      );
      if (field.control !== "slider" || field.minimum === undefined || field.maximum === undefined) return numberInput;
      return (
        <Stack gap={4}>
          <Text size="sm" fw={500}>
            {label}
          </Text>
          <Group align="center" wrap="nowrap">
            <Slider
              style={{ flex: 1 }}
              min={field.minimum}
              max={field.maximum}
              step={step}
              value={(value as number) ?? field.minimum}
              onChange={onChange}
            />
            {numberInput}
          </Group>
          {error && (
            <Text size="xs" c="red">
              {error}
            </Text>
          )}
        </Stack>
      );
    }
    case "boolean":
      return (
        <Switch
          label={label}
          description={description}
          checked={!!value}
          onChange={(e) => onChange(e.currentTarget.checked)}
          error={error}
        />
      );
    default:
      return (
        <Text size="sm" c="orange">
          Unsupported field: {label ?? "unnamed"} ({field.type ?? "unknown type"})
        </Text>
      );
  }
}

function fields(schema: JsonSchema): [string, FieldSchema][] {
  const props = (schema as ObjectSchema).properties ?? {};
  return Object.entries(props).sort(([, a], [, b]) => (a.order ?? 99) - (b.order ?? 99));
}

function randomSeed(): number {
  return Math.floor(Math.random() * 2 ** 32);
}
