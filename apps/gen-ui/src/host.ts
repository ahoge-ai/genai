// The only module that knows which host is in use; the rest of the UI sees ImageGenerationHost.
import type { ImageGenerationHost } from "@ahoge/genai/protocol";
import { BrowserImageHost } from "@ahoge/genai/webnn";

const stubMissingOp = new URLSearchParams(location.search).get("stubMissingOp") ?? undefined;

export const hostReady: Promise<ImageGenerationHost> = BrowserImageHost.create({ stubMissingOp });
