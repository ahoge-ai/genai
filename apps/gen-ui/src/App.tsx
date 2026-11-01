import { AppShell, Title } from "@mantine/core";
import { Background, Controls, ReactFlow, type Edge, type Node } from "@xyflow/react";
import { sd15 } from "@ahoge/genai/image";

const nodes: Node[] = Object.keys(sd15.actions).map((name, i) => ({
  id: name,
  position: { x: 0, y: i * 100 },
  data: { label: name },
}));
const edges: Edge[] = [];

export function App() {
  return (
    <AppShell header={{ height: 56 }} padding={0}>
      <AppShell.Header px="md" style={{ display: "flex", alignItems: "center" }}>
        <Title order={4}>gen-ui</Title>
      </AppShell.Header>
      <AppShell.Main style={{ height: "100dvh" }}>
        <ReactFlow nodes={nodes} edges={edges} fitView colorMode="dark">
          <Background />
          <Controls />
        </ReactFlow>
      </AppShell.Main>
    </AppShell>
  );
}
