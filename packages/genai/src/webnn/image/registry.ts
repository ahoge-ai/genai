import type { ImagePipeline } from "./pipeline";
import { sd15 } from "./pipelines/sd15";

/** Pipelines the browser host knows. Adding a pipeline = one entry here plus its directory. */
export const imagePipelines: ImagePipeline[] = [sd15];
