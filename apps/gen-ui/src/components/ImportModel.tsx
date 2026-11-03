import { useEffect, useState } from "react";
import { Alert, Badge, Button, Group, Progress, Stack, Text, TextInput } from "@mantine/core";
import type { ImageGenerationHost, ImageModelEntry, ImageModelSource, ImportEvent } from "@ahoge/genai/protocol";
import { useHostStream } from "../hooks/useHostStream";
import { formatBytes } from "../format";
import { ComponentGraph } from "./ComponentGraph";
import { InputRequest } from "./InputRequest";

const SAFETENSORS = [{ description: "Model weights", accept: { "application/octet-stream": [".safetensors"] } }];

/** Pick one file or folder → importModel (referenced in place) → review → add to the model list. */
export function ImportModel({ host, onAdded }: { host: ImageGenerationHost; onAdded: (entry: ImageModelEntry) => void }) {
  const run = useHostStream<ImportEvent>();
  const [picked, setPicked] = useState<string>();
  const [name, setName] = useState("");
  const [error, setError] = useState<string>();
  const [adding, setAdding] = useState(false);
  const result = run.result?.type === "done" ? run.result.result : undefined;

  useEffect(() => setName(result?.suggestedName ?? ""), [result]);

  async function start(open: () => Promise<FileSystemFileHandle | FileSystemDirectoryHandle>) {
    let handle: FileSystemFileHandle | FileSystemDirectoryHandle;
    try {
      handle = await open();
    } catch (e) {
      if ((e as DOMException).name !== "AbortError") setError((e as Error).message);
      return;
    }
    setError(undefined);
    setPicked(handle.name);
    const source: ImageModelSource = { kind: "handle", handle };
    await run.start((signal) => host.importModel(source, { signal }));
  }

  async function add() {
    if (!result?.configuration) return;
    setAdding(true);
    try {
      onAdded(await host.addModel({ ...result.configuration, name: name || result.suggestedName }));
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
          <ComponentGraph components={result.components} />
          {result.components
            .filter((c) => c.status !== "located")
            .map((c) => (
              <Text key={c.id} size="xs" c="dimmed">
                {c.label}:{" "}
                {c.status === "missing" &&
                  (c.sources.length ? `missing (available from ${c.sources.map((s) => s.source.repo).join(", ")})` : "missing")}
                {c.status === "mismatch" &&
                  (c.reason ?? `${c.missing.length} tensors missing, ${c.mismatched.length} with the wrong shape`)}
                {c.status === "conflict" && `found in ${c.locations.length} files`}
              </Text>
            ))}
          <Group align="flex-end">
            <TextInput label="Name" value={name} onChange={(e) => setName(e.currentTarget.value)} style={{ flex: 1 }} />
            <Button onClick={add} disabled={!result.configuration} loading={adding}>
              Add
            </Button>
          </Group>
          {!result.complete && (
            <Text size="sm" c="dimmed">
              Every component must be located before the model can be added.
            </Text>
          )}
        </Stack>
      )}
    </Stack>
  );
}
