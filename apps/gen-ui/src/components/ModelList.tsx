import { Alert, Badge, Button, Card, Group, Progress, Stack, Text } from "@mantine/core";
import type { ImageGenerationHost, ImageModelEntry, LoadEvent } from "@ahoge/genai/protocol";
import { useHostStream } from "../hooks/useHostStream";
import { formatLocation } from "../format";
import { InputRequest } from "./InputRequest";

export function ModelList(props: {
  host: ImageGenerationHost;
  models: ImageModelEntry[];
  selected?: string;
  onSelect: (id: string) => void;
  onChanged: () => void;
}) {
  const { models } = props;
  if (!models.length) {
    return (
      <Text size="sm" c="dimmed">
        No models yet.
      </Text>
    );
  }
  return (
    <Stack gap="xs">
      {models.map((m) => (
        <ModelCard key={m.id} {...props} model={m} />
      ))}
    </Stack>
  );
}

function ModelCard(props: {
  host: ImageGenerationHost;
  model: ImageModelEntry;
  selected?: string;
  onSelect: (id: string) => void;
  onChanged: () => void;
}) {
  const { host, model, selected, onSelect, onChanged } = props;
  const load = useHostStream<LoadEvent>();
  const precision =
    load.result?.type === "loaded" ? load.result.model.precision : load.progress?.precision;

  async function start() {
    await load.start((signal) => host.loadModel(model.id, {}, { signal }));
    onChanged();
  }

  return (
    <Card
      withBorder
      padding="sm"
      onClick={() => onSelect(model.id)}
      style={{ cursor: "pointer", borderColor: selected === model.id ? "var(--mantine-color-blue-6)" : undefined }}
    >
      <Group justify="space-between" wrap="nowrap">
        <Stack gap={0}>
          <Text fw={500} size="sm">
            {model.name}
          </Text>
          <Text size="xs" c="dimmed">
            {model.pipeline.name}
          </Text>
        </Stack>
        <Badge
          variant="light"
          color={model.loaded ? "green" : model.availability === "available" ? "gray" : model.availability === "needs-permission" ? "yellow" : "red"}
        >
          {model.loaded ? "loaded" : model.availability}
        </Badge>
      </Group>
      {model.availability === "invalid" && (
        <Text size="xs" c="red" mt={4}>
          {model.reason}
        </Text>
      )}
      {model.missingFiles?.map((l, i) => (
        <Text key={i} size="xs" c="red" mt={4}>
          Missing: {formatLocation(l)}
        </Text>
      ))}
      {precision && (
        <Text size="xs" c="dimmed" mt={4}>
          {Object.entries(precision)
            .map(([c, t]) => `${c}: ${t}`)
            .join(" · ")}
        </Text>
      )}
      {load.running && load.progress && (
        <Stack gap={2} mt="xs">
          <Text size="xs">
            {load.progress.stage}
            {load.progress.component ? ` ${load.progress.component}` : ""}
          </Text>
          <Progress value={(load.progress.done / Math.max(load.progress.total, 1)) * 100} size="sm" />
        </Stack>
      )}
      {load.request && (
        <div onClick={(e) => e.stopPropagation()} style={{ marginTop: 8 }}>
          <InputRequest host={host} request={load.request} onAnswered={load.answered} />
        </div>
      )}
      {load.error && load.error.code !== "aborted" && (
        <Alert color="red" mt="xs" p="xs">
          {load.error.message}
        </Alert>
      )}
      <Group gap="xs" mt="xs" onClick={(e) => e.stopPropagation()}>
        {load.running ? (
          <Button size="xs" variant="default" onClick={load.cancel}>
            Cancel
          </Button>
        ) : model.loaded ? (
          <Button size="xs" variant="default" onClick={async () => (await host.unloadModel(model.id), onChanged())}>
            Unload
          </Button>
        ) : (
          <Button size="xs" onClick={start} disabled={model.availability === "invalid" || model.availability === "missing-files"}>
            Load
          </Button>
        )}
        <Button size="xs" variant="subtle" color="red" onClick={async () => (await host.removeModel(model.id), onChanged())}>
          Remove
        </Button>
      </Group>
    </Card>
  );
}
