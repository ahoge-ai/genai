import type { ImageModelConfiguration } from "../protocol";

/** What the host persists per model: never weights, only configuration (with file handles). */
export interface StoredModel {
  id: string;
  name: string;
  pipelineId: string;
  configuration: ImageModelConfiguration;
}

export interface ModelStore {
  list(): Promise<StoredModel[]>;
  get(id: string): Promise<StoredModel | undefined>;
  put(model: StoredModel): Promise<void>;
  delete(id: string): Promise<void>;
}

export class MemoryModelStore implements ModelStore {
  private models = new Map<string, StoredModel>();

  async list() {
    return [...this.models.values()];
  }
  async get(id: string) {
    return this.models.get(id);
  }
  async put(model: StoredModel) {
    this.models.set(model.id, model);
  }
  async delete(id: string) {
    this.models.delete(id);
  }
}
