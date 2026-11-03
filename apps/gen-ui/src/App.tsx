import { useCallback, useEffect, useState } from "react";
import { Alert, AppShell, Badge, Button, Card, Divider, Group, Loader, Stack, Text, Title } from "@mantine/core";
import type { HostDescription, ImageGenerationHost, ImageModelEntry, InitializeEvent } from "@ahoge/genai/protocol";
import { hostReady } from "./host";
import { useHostStream } from "./hooks/useHostStream";
import { GenerateView } from "./components/GenerateView";
import { ImportModel } from "./components/ImportModel";
import { InputRequest } from "./components/InputRequest";
import { ModelList } from "./components/ModelList";

export function App() {
  const [host, setHost] = useState<ImageGenerationHost>();
  const [description, setDescription] = useState<HostDescription>();
  const [models, setModels] = useState<ImageModelEntry[]>([]);
  const [selected, setSelected] = useState<string>();
  const [error, setError] = useState<string>();
  const init = useHostStream<InitializeEvent>();
  const ready = init.result?.type === "ready" ? init.result : undefined;

  const initialize = useCallback(
    async (h: ImageGenerationHost) => {
      const done = await init.start((signal) => h.initialize({ signal }));
      if (done?.type !== "ready") return;
      setDescription(await h.describe());
      setModels(await h.listModels());
    },
    [init.start],
  );

  useEffect(() => {
    hostReady
      .then(async (h) => {
        setHost(h);
        setDescription(await h.describe());
        await initialize(h);
      })
      .catch((e: Error) => setError(e.message));
  }, [initialize]);

  const refresh = useCallback(async () => {
    if (host) setModels(await host.listModels());
  }, [host]);

  const model = models.find((m) => m.id === selected);

  return (
    <AppShell header={{ height: 56 }} navbar={ready ? { width: 320, breakpoint: "sm" } : undefined} padding="md">
      <AppShell.Header px="md">
        <Group h="100%" justify="space-between">
          <Title order={4}>gen-ui</Title>
          {description && (
            <Group gap="xs">
              {ready && (
                <Text size="sm" c="dimmed">
                  {ready.appDirectory.name}
                </Text>
              )}
              <Text size="sm" c="dimmed">
                {description.host.name}
              </Text>
              <Badge color={description.device.available ? "green" : "red"} variant="light">
                {description.device.available ? (description.device.dataTypes ?? []).join(" / ") || "ready" : "unavailable"}
              </Badge>
            </Group>
          )}
        </Group>
      </AppShell.Header>
      {ready && host && (
        <AppShell.Navbar p="md">
          <Stack gap="sm">
            <Text size="sm" fw={500}>
              Models
            </Text>
            <ModelList host={host} models={models} selected={selected} onSelect={setSelected} onChanged={refresh} />
          </Stack>
        </AppShell.Navbar>
      )}
      <AppShell.Main>
        <Stack gap="md">
          {error && (
            <Alert color="red" title="Host failed to start">
              {error}
            </Alert>
          )}
          {!host && !error && <Loader />}
          {description && !description.device.available && (
            <Alert color="red" title="Generation unavailable">
              {description.device.reason}
            </Alert>
          )}
          {host && !ready && (
            <Card withBorder maw={560}>
              <Stack gap="sm">
                <Title order={5}>Set up</Title>
                <Text size="sm" c="dimmed">
                  gen-ui keeps model configurations and downloaded files in an app directory you choose. Models you
                  import stay where they are.
                </Text>
                {init.request && <InputRequest host={host} request={init.request} onAnswered={init.answered} />}
                {init.running && !init.request && <Loader size="sm" />}
                {init.error && (
                  <>
                    <Alert color="red">{init.error.message}</Alert>
                    <Group>
                      <Button onClick={() => initialize(host)}>Try again</Button>
                    </Group>
                  </>
                )}
              </Stack>
            </Card>
          )}
          {host && ready && (
            <ImportModel
              host={host}
              onAdded={async (entry) => {
                await refresh();
                setSelected(entry.id);
              }}
            />
          )}
          {host && ready && model && description && (
            <>
              <Divider label={model.name} labelPosition="left" />
              <GenerateView key={model.id} host={host} model={model} catalogs={description.catalogs} />
            </>
          )}
        </Stack>
      </AppShell.Main>
    </AppShell>
  );
}
