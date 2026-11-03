import type { ImageModelConfiguration } from "../../../src/protocol";
import { ModelsDir, slug } from "../../../src/webnn/models-dir";
import { fakeDirectory, readFake } from "../../helpers/fs-handles";

const config: ImageModelConfiguration = {
  name: "Dreamshaper 8",
  pipeline: "sd15",
  components: { unet: { location: { type: "import", id: "a1", path: "" }, scheme: "ldm-single-file" } },
};

describe("ModelsDir", () => {
  it("writes models/<slug>.json with a format version and lists it", async () => {
    const dir = fakeDirectory("models");
    const models = new ModelsDir(dir);
    expect(await models.add(config)).toBe("dreamshaper-8");
    expect(JSON.parse((await readFake(dir, "dreamshaper-8.json"))!)).toEqual({ version: 1, ...config });
    expect(await models.list()).toEqual([{ id: "dreamshaper-8", configuration: config }]);
    expect(await models.get("dreamshaper-8")).toEqual({ id: "dreamshaper-8", configuration: config });
    expect(await models.get("nope")).toBeUndefined();
  });

  it("de-duplicates ids with a numeric suffix", async () => {
    const models = new ModelsDir(fakeDirectory("models"));
    await models.add(config);
    expect(await models.add(config)).toBe("dreamshaper-8-2");
    expect(await models.add(config)).toBe("dreamshaper-8-3");
  });

  it("lists unparseable or malformed files as invalid with a reason", async () => {
    const dir = fakeDirectory("models", {
      "broken.json": "{",
      "old.json": JSON.stringify({ version: 0, ...config }),
      "bad-location.json": JSON.stringify({ version: 1, ...config, components: { unet: { scheme: "x" } } }),
      "notes.txt": "ignored",
    });
    const listed = await new ModelsDir(dir).list();
    expect(listed.map((c) => c.id)).toEqual(["bad-location", "broken", "old"]);
    expect(listed.every((c) => "invalid" in c)).toBe(true);
  });

  it("deletes only the configuration file", async () => {
    const dir = fakeDirectory("models");
    const models = new ModelsDir(dir);
    const id = await models.add(config);
    await models.delete(id);
    expect(await models.list()).toEqual([]);
    await expect(models.delete(id)).rejects.toMatchObject({ code: "unknown-model" });
  });

  it("slugs names", () => {
    expect(slug("Café  Model (v2)!")).toBe("cafe-model-v2");
    expect(slug("***")).toBe("model");
  });
});
