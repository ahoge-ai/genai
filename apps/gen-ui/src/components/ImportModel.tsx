import { useEffect, useState } from "react";
import { Alert, Badge, Button, Group, Progress, Stack, Text, TextInput } from "@mantine/core";
import type {
  ComponentLocation,
  ComponentStatus,
  ImageGenerationHost,
  ImageModelEntry,
  ImageModelSource,
  ImportEvent,
} from "@ahoge/genai/protocol";
import { useHostStream } from "../hooks/useHostStream";
import { formatBytes, formatLocation } from "../format";
import { ComponentGraph } from "./ComponentGraph";
import { InputRequest } from "./InputRequest";

const SAFETENSORS = [{ description: "Model weights", accept: { "application/octet-stream": [".safetensors"] } }];

type Handle = FileSystemFileHandle | FileSystemDirectoryHandle;

/** Pick one file or folder → importModel (referenced in place) → review, replace parts → add. */
export function ImportModel({ host, onAdded }: { host: ImageGenerationHost; onAdded: (entry: ImageModelEntry) => void }) {
  const run = useHostStream<ImportEvent>();
  const [picked, setPicked] = useState<string>();
  const [name, setName] = useState("");
  const [components, setComponents] = useState<ComponentStatus[]>([]);
  const [error, setError] = useState<string>();
  const [adding, setAdding] = useState(false);
  const result = run.result?.type === "done" ? run.result.result : undefined;

  useEffect(() => {
    setName(result?.suggestedName ?? "");
    setComponents(result?.components ?? []);
  }, [result]);

  async function start(open: () => Promise<Handle>) {
    const handle = await pickHandle(open, setError);
    if (!handle) return;
    setError(undefined);
    setPicked(handle.name);
    const source: ImageModelSource = { kind: "handle", handle };
    await run.start((signal) => host.importModel(source, { signal }));
  }

  /** Check a picked file or folder against one component; a located result replaces it. */
  async function replace(component: ComponentStatus, open: () => Promise<Handle>) {
    if (!result) return;
    const handle = await pickHandle(open, setError);
    if (!handle) return;
    setError(undefined);
    try {
      const status = await host.locateComponent({
        pipelineId: result.pipeline.id,
        componentId: component.id,
        source: { kind: "handle", handle },
      });
      if (status.status === "located") setComponents((cs) => cs.map((c) => (c.id === component.id ? status : c)));
      else {
        const why = status.status === "missing" ? `it contains nothing recognisable as the ${component.label}` : describe(status);
        setError(`${handle.name} cannot be used as the ${component.label}: ${why}`);
      }
    } catch (e) {
      setError((e as Error).message);
    }
  }

  const variantOk = result?.variant?.supported ?? true;
  const located = components.every((c) => c.status === "located");
  const complete = !!result && variantOk && components.length > 0 && located;

  async function add() {
    if (!result || !complete) return;
    setAdding(true);
    try {
      const locations: Record<string, ComponentLocation> = {};
      for (const c of components) if (c.status === "located") locations[c.id] = c.location;
      onAdded(
        await host.addModel({
          name: name || result.suggestedName,
          pipeline: result.pipeline.id,
          ...(result.variant ? { variant: result.variant.id } : {}),
          components: locations,
        }),
      );
      setPicked(undefined);
      run.reset();
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setAdding(false);
    }
  }

  const progress = run.running && !run.request ? run.progress : undefined;

  return (
    <Stack gap="sm">
      <Group>
        <Button disabled={run.running} onClick={() => start(async () => (await window.showOpenFilePicker({ types: SAFETENSORS }))[0])}>
          Import file…
        </Button>
        <Button variant="default" disabled={run.running} onClick={() => start(() => window.showDirectoryPicker())}>
          Import folder…
        </Button>
        {picked && (
          <Text size="sm" c="dimmed">
            {picked}
          </Text>
        )}
        {run.running && (
          <Button variant="subtle" onClick={run.cancel}>
            Cancel
          </Button>
        )}
      </Group>

      {progress && (
        <Stack gap={2}>
          <Text size="xs">
            {progress.stage === "read" && "Reading metadata…"}
            {progress.stage === "verify" && "Checking picked files…"}
            {progress.stage === "download" &&
              `Downloading ${progress.path}: ${formatBytes(progress.bytes ?? 0)}${progress.totalBytes ? ` of ${formatBytes(progress.totalBytes)}` : ""}`}
          </Text>
          {progress.stage === "download" && progress.totalBytes ? (
            <Progress value={((progress.bytes ?? 0) / progress.totalBytes) * 100} size="sm" />
          ) : (
            <Progress value={100} animated size="sm" />
          )}
        </Stack>
      )}
      {run.request && <InputRequest host={host} request={run.request} onAnswered={run.answered} />}
      {run.error && run.error.code !== "aborted" && <Alert color="red">{run.error.message}</Alert>}
      {error && <Alert color="red">{error}</Alert>}

      {result && (
        <Stack gap="xs">
          <Group gap="xs">
            <Text fw={500}>{result.pipeline.name}</Text>
            {result.variant && !result.variant.supported && <Badge color="red">{result.variant.reason ?? result.variant.id}</Badge>}
            {result.compatibility.ok ? (
              <Badge variant="light" color="green">
                {result.compatibility.precisions.join(" / ")}
              </Badge>
            ) : (
              <Badge variant="light" color="red">
                {result.compatibility.missingOps.length
                  ? `missing ops: ${result.compatibility.missingOps.join(", ")}`
                  : "not runnable on this device"}
              </Badge>
            )}
          </Group>
          <ComponentGraph components={components} />
          <Stack gap={4}>
            {components.map((c) => (
              <Group key={c.id} justify="space-between" wrap="nowrap" gap="xs">
                <Stack gap={0} style={{ minWidth: 0 }}>
                  <Text size="sm">
                    {c.label}{" "}
                    <Badge size="xs" variant="light" color={STATUS_COLORS[c.status]}>
                      {c.status}
                    </Badge>
                  </Text>
                  <Text size="xs" c="dimmed" truncate>
                    {describe(c)}
                  </Text>
                </Stack>
                {variantOk && (
                  <Group gap={4} wrap="nowrap">
                    <Text size="xs" c="dimmed">
                      {c.status === "located" ? "Replace:" : "Choose:"}
                    </Text>
                    <Button
                      size="compact-xs"
                      variant="default"
                      onClick={() => replace(c, async () => (await window.showOpenFilePicker())[0])}
                    >
                      File…
                    </Button>
                    <Button size="compact-xs" variant="default" onClick={() => replace(c, () => window.showDirectoryPicker())}>
                      Folder…
                    </Button>
                  </Group>
                )}
              </Group>
            ))}
          </Stack>
          <Group align="flex-end">
            <TextInput label="Name" value={name} onChange={(e) => setName(e.currentTarget.value)} style={{ flex: 1 }} />
            <Button onClick={add} disabled={!complete} loading={adding}>
              Add
            </Button>
          </Group>
          {!complete && (
            <Text size="sm" c="dimmed">
              {variantOk ? "Every component must be located before the model can be added." : "This variant is not supported yet."}
            </Text>
          )}
        </Stack>
      )}
    </Stack>
  );
}

const STATUS_COLORS: Record<ComponentStatus["status"], string> = {
  located: "green",
  missing: "yellow",
  mismatch: "red",
  conflict: "orange",
};

function describe(c: ComponentStatus): string {
  switch (c.status) {
    case "located":
      return `${formatLocation(c.location.location)} (${c.location.scheme})`;
    case "missing":
      return c.sources.length
        ? `Not in the import; available from ${c.sources.map((s) => s.source.repo).join(", ")}`
        : "Not in the import";
    case "mismatch":
      return c.reason ?? `${c.missing.length} tensors missing, ${c.mismatched.length} with the wrong shape`;
    case "conflict":
      return `Found in ${c.locations.length} files: ${c.locations.map((l) => formatLocation(l.location)).join(", ")}`;
  }
}

async function pickHandle(open: () => Promise<Handle>, onError: (message: string) => void): Promise<Handle | undefined> {
  try {
    return await open();
  } catch (e) {
    if ((e as DOMException).name !== "AbortError") onError((e as Error).message);
    return undefined;
  }
}
