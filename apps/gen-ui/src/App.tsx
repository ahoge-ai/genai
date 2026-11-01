import { useEffect, useState } from "react";
import { Alert, AppShell, Badge, Group, Loader, Text, Title } from "@mantine/core";
import type { HostDescription, ImageGenerationHost } from "@ahoge/genai/protocol";
import { hostReady } from "./host";

export function App() {
  const [host, setHost] = useState<ImageGenerationHost>();
  const [description, setDescription] = useState<HostDescription>();
  const [error, setError] = useState<string>();

  useEffect(() => {
    hostReady
      .then(async (h) => {
        setHost(h);
        setDescription(await h.describe());
      })
      .catch((e: Error) => setError(e.message));
  }, []);

  return (
    <AppShell header={{ height: 56 }} navbar={{ width: 320, breakpoint: "sm" }} padding="md">
      <AppShell.Header px="md">
        <Group h="100%" justify="space-between">
          <Title order={4}>gen-ui</Title>
          {description && (
            <Group gap="xs">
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
      <AppShell.Navbar p="md">
        <Text size="sm" c="dimmed">
          Models
        </Text>
      </AppShell.Navbar>
      <AppShell.Main>
        {error && <Alert color="red" title="Host failed to start">{error}</Alert>}
        {!host && !error && <Loader />}
        {description && !description.device.available && (
          <Alert color="red" title="Generation unavailable">
            {description.device.reason}
          </Alert>
        )}
      </AppShell.Main>
    </AppShell>
  );
}
