import { Background, ReactFlow, type Edge, type Node } from "@xyflow/react";
import type { ComponentStatus } from "@ahoge/genai/protocol";

const COLORS: Record<ComponentStatus["status"], string> = {
  located: "var(--mantine-color-green-8)",
  missing: "var(--mantine-color-yellow-8)",
  mismatch: "var(--mantine-color-red-8)",
  conflict: "var(--mantine-color-orange-8)",
};

/** Pipeline components as nodes, coloured by discovery status. */
export function ComponentGraph({ components }: { components: ComponentStatus[] }) {
  const nodes: Node[] = components.map((c, i) => ({
    id: c.id,
    position: { x: i * 200, y: 0 },
    data: { label: `${c.label} — ${c.status}` },
    style: { background: COLORS[c.status], color: "white", border: "none", width: 170 },
    draggable: false,
  }));
  const edges: Edge[] = components.slice(1).map((c, i) => ({ id: `${components[i].id}-${c.id}`, source: components[i].id, target: c.id }));
  return (
    <div style={{ height: 120 }}>
      <ReactFlow nodes={nodes} edges={edges} fitView colorMode="dark" nodesConnectable={false} proOptions={{ hideAttribution: true }}>
        <Background />
      </ReactFlow>
    </div>
  );
}
