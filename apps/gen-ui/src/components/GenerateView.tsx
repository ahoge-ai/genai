import { useEffect, useMemo, useState } from "react";
import { Alert, Button, Group, Progress, Select, Stack, Text } from "@mantine/core";
import type { CatalogEntry, ImageGenerationEvent, ImageGenerationHost, ImageModelEntry } from "@ahoge/genai/protocol";
import { useHostStream } from "../hooks/useHostStream";
import { initialValues, SchemaForm, validate, type FormValues } from "./SchemaForm";
import { OutputView } from "./OutputView";

export function GenerateView(props: {
  host: ImageGenerationHost;
  model: ImageModelEntry;
  catalogs: Record<string, CatalogEntry[]>;
}) {
  const { host, model, catalogs } = props;
  const [actionName, setActionName] = useState(model.actions[0]?.name);
  const action = model.actions.find((a) => a.name === actionName);
  const [values, setValues] = useState<FormValues>({});
  const [touched, setTouched] = useState(false);
  const run = useHostStream<ImageGenerationEvent>();

  useEffect(() => {
    if (action) setValues(initialValues(action.input));
    setTouched(false);
  }, [model.id, action]);

  const errors = useMemo(() => (action ? validate(action.input, values) : {}), [action, values]);
  const valid = Object.keys(errors).length === 0;

  async function generate() {
    setTouched(true);
    if (!valid || !action) return;
    await run.start((signal) => host.generate({ modelId: model.id, action: action.name, input: values }, { signal }));
  }

  if (!action) return <Text c="dimmed">This model has no actions.</Text>;
  const output = run.result?.type === "output" ? run.result.output : undefined;

  return (
    <Stack gap="md" maw={720}>
      {model.actions.length > 1 && (
        <Select
          label="Action"
          data={model.actions.map((a) => ({ value: a.name, label: a.label }))}
          value={actionName}
          onChange={(v) => v && setActionName(v)}
          allowDeselect={false}
        />
      )}
      <SchemaForm schema={action.input} catalogs={catalogs} values={values} errors={touched ? errors : {}} onChange={setValues} />
      {!model.loaded && <Alert color="yellow">Load the model to generate.</Alert>}
      <Group>
        <Button onClick={generate} disabled={!model.loaded || run.running}>
          Generate
        </Button>
        {run.running && (
          <Button variant="default" onClick={run.cancel}>
            Cancel
          </Button>
        )}
      </Group>
      {run.running && run.progress && (
        <Stack gap={2}>
          <Text size="sm">
            {run.progress.stage}
            {run.progress.total ? ` ${run.progress.step}/${run.progress.total}` : ""}
          </Text>
          {run.progress.total ? <Progress value={((run.progress.step ?? 0) / run.progress.total) * 100} /> : <Progress value={100} animated />}
        </Stack>
      )}
      {run.warnings.map((w, i) => (
        <Alert key={i} color="yellow" p="xs">
          {w.message}
        </Alert>
      ))}
      {run.error && <Alert color="red">{run.error.message}</Alert>}
      {output && <OutputView schema={action.output} output={output} />}
    </Stack>
  );
}
