import { blobSource } from "../../../src/webnn/core/weights/byte-source";
import { readSafetensorsHeader } from "../../../src/webnn/core/weights/readers/safetensors";
import { makeSafetensors } from "../../helpers/fs-handles";

const location = { root: { kind: "path" as const, path: "x" }, key: "x" };
const source = (bytes: Uint8Array) => blobSource(new Blob([bytes as BlobPart]), "model.safetensors");

describe("safetensors reader", () => {
  it("indexes tensors with absolute offsets", async () => {
    const data = new Uint8Array([1, 0, 2, 0]);
    const file = makeSafetensors({
      "a.weight": { dtype: "F16", shape: [2], data },
      "b.weight": { dtype: "F32", shape: [3, 1] },
    });
    const entries = await readSafetensorsHeader(source(file), location);
    expect(entries.map((e) => [e.name, e.dataType, e.shape, e.length])).toEqual([
      ["a.weight", "float16", [2], 4],
      ["b.weight", "float32", [3, 1], 12],
    ]);
    const a = entries[0];
    expect(await a.source.read(a.offset, a.length)).toEqual(data);
  });

  it("rejects truncated files", async () => {
    const file = makeSafetensors({ w: { dtype: "F32", shape: [4] } });
    await expect(readSafetensorsHeader(source(file.slice(0, file.length - 4)), location)).rejects.toMatchObject({
      code: "corrupt-file",
    });
    await expect(readSafetensorsHeader(source(new Uint8Array(4)), location)).rejects.toMatchObject({
      code: "corrupt-file",
    });
  });

  it("rejects invalid header JSON and bad lengths", async () => {
    const bad = new Uint8Array(8 + 5);
    new DataView(bad.buffer).setBigUint64(0, 5n, true);
    bad.set(new TextEncoder().encode("{oops"), 8);
    await expect(readSafetensorsHeader(source(bad), location)).rejects.toMatchObject({ code: "corrupt-file" });

    const huge = new Uint8Array(16);
    new DataView(huge.buffer).setBigUint64(0, 1000n, true);
    await expect(readSafetensorsHeader(source(huge), location)).rejects.toMatchObject({ code: "corrupt-file" });
  });
});
