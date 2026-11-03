import { useState } from "react";
import { Alert, Button, Card, Group, Radio, Stack, Text } from "@mantine/core";
import type { ImageGenerationHost, ImageModelSource, InputAnswer, InputRequest as Request } from "@ahoge/genai/protocol";
import { formatBytes, formatLocation } from "../format";

/** Renders any host input request and answers it with `host.respond`. */
export function InputRequest(props: { host: ImageGenerationHost; request: Request; onAnswered?: () => void }) {
  const { host, request, onAnswered } = props;
  const [error, setError] = useState<string>();
  const [busy, setBusy] = useState(false);

  // Called synchronously from click handlers: permission answers must stay within the user gesture.
  function answer(value: InputAnswer) {
    setError(undefined);
    setBusy(true);
    host
      .respond(request.id, value)
      .then(() => onAnswered?.())
      .catch((e: Error) => setError(e.message))
      .finally(() => setBusy(false));
  }

  async function pick(open: () => Promise<FileSystemFileHandle | FileSystemDirectoryHandle>, kind: "select-directory" | "select-files") {
    let handle: FileSystemFileHandle | FileSystemDirectoryHandle;
    try {
      handle = await open();
    } catch (e) {
      if ((e as DOMException).name !== "AbortError") setError((e as Error).message);
      return;
    }
    const source: ImageModelSource = { kind: "handle", handle };
    answer(kind === "select-directory" ? { kind, source } : { kind, source });
  }

  const decline = (
    <Button variant="default" disabled={busy} onClick={() => answer({ kind: "declined" })}>
      {request.kind === "confirm-download" || request.kind === "select-files" ? "Skip" : "Cancel"}
    </Button>
  );

  return (
    <Card withBorder padding="sm">
      <Stack gap="xs">
        <Text size="sm">{request.message}</Text>
        {request.kind === "permission" && (
          <Group>
            <Button loading={busy} onClick={() => answer({ kind: "permission", granted: true })}>
              Grant access
            </Button>
            {decline}
          </Group>
        )}
        {request.kind === "select-directory" && (
          <Group>
            <Button loading={busy} onClick={() => pick(() => window.showDirectoryPicker({ mode: "readwrite" }), "select-directory")}>
              Choose app directory…
            </Button>
            {decline}
          </Group>
        )}
        {request.kind === "confirm-download" && <ConfirmDownload request={request} busy={busy} answer={answer} decline={decline} />}
        {request.kind === "select-files" && (
          <Group>
            <Button
              loading={busy}
              onClick={() =>
                pick(
                  request.directory
                    ? () => window.showDirectoryPicker()
                    : async () =>
                        (
                          await window.showOpenFilePicker({
                            types: request.extensions && [
                              { description: request.component.label, accept: { "application/octet-stream": request.extensions } },
                            ],
                          })
                        )[0],
                  "select-files",
                )
              }
            >
              {request.directory ? "Choose folder…" : "Choose file…"}
            </Button>
            {decline}
          </Group>
        )}
        {request.kind === "choose" && <Choose request={request} busy={busy} answer={answer} decline={decline} />}
        {error && (
          <Alert color="red" p="xs">
            {error}
          </Alert>
        )}
      </Stack>
    </Card>
  );
}

function ConfirmDownload(props: {
  request: Extract<Request, { kind: "confirm-download" }>;
  busy: boolean;
  answer: (a: InputAnswer) => void;
  decline: React.ReactNode;
}) {
  const { request, busy, answer, decline } = props;
  return (
    <>
      <Stack gap={2}>
        {request.files.map((f) => (
          <Text key={f.path} size="xs" ff="monospace">
            {f.path} {f.bytes !== undefined && `(${formatBytes(f.bytes)})`}
          </Text>
        ))}
        <Text size="xs" c="dimmed">
          From huggingface.co/{request.source.repo}
          {request.totalBytes !== undefined && ` · ${formatBytes(request.totalBytes)} total`} · saved to{" "}
          {formatLocation(request.destination)}
        </Text>
      </Stack>
      <Group>
        <Button loading={busy} onClick={() => answer({ kind: "confirm-download", confirmed: true })}>
          Download
        </Button>
        {decline}
      </Group>
    </>
  );
}

function Choose(props: {
  request: Extract<Request, { kind: "choose" }>;
  busy: boolean;
  answer: (a: InputAnswer) => void;
  decline: React.ReactNode;
}) {
  const { request, busy, answer, decline } = props;
  const [value, setValue] = useState(request.options[0]?.id);
  return (
    <>
      <Radio.Group value={value} onChange={setValue}>
        <Stack gap={4}>
          {request.options.map((o) => (
            <Radio key={o.id} value={o.id} label={o.label} description={o.description} />
          ))}
        </Stack>
      </Radio.Group>
      <Group>
        <Button loading={busy} disabled={!value} onClick={() => value && answer({ kind: "choose", id: value })}>
          Continue
        </Button>
        {decline}
      </Group>
    </>
  );
}
