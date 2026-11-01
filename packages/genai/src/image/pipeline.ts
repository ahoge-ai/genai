export interface PipelineDefinition {
  actions: Record<string, unknown>;
}

export function definePipeline(definition: PipelineDefinition) {
  return definition;
}
