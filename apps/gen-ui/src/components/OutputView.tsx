import { useEffect, useMemo } from "react";
import { Anchor, Image, Stack, Text } from "@mantine/core";
import type { ImageOutput, JsonSchema } from "@ahoge/genai/protocol";

/** Renders an action output according to its output schema's `kind` hint. */
export function OutputView({ schema, output }: { schema: JsonSchema; output: Record<string, unknown> }) {
  if (schema.kind !== "image") return <Text c="orange">Unsupported output kind: {String(schema.kind)}</Text>;
  return <ImageResult image={output.image as ImageOutput} />;
}

function ImageResult({ image }: { image: ImageOutput }) {
  const url = useMemo(() => URL.createObjectURL(new Blob([image.data as BlobPart], { type: image.mimeType })), [image]);
  useEffect(() => () => URL.revokeObjectURL(url), [url]);
  return (
    <Stack gap="xs" align="flex-start">
      <Image src={url} w={image.width} maw="100%" radius="sm" alt="Generated image" />
      <Anchor href={url} download={`image-${Date.now()}.png`} size="sm">
        Save PNG ({image.width}×{image.height})
      </Anchor>
    </Stack>
  );
}
