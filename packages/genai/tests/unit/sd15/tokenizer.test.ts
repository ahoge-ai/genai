import { existsSync, readFileSync } from "node:fs";
import { join } from "node:path";
import { ClipTokenizer, parseClipTokenizer } from "../../../src/webnn/image/pipelines/sd15/tokenizer";

describe("ClipTokenizer (synthetic vocab)", () => {
  // "low" → l o w</w>; merges: "l o", "lo w</w>"
  const vocab = { "<|startoftext|>": 0, "<|endoftext|>": 1, "low</w>": 2, "a</w>": 3, "lo": 4, ",</w>": 5 };
  const tok = new ClipTokenizer(vocab, "#version: 0.2\nl o\nlo w</w>\n", 8);

  it("applies merges, adds BOS/EOS and pads with EOS", () => {
    expect(Array.from(tok.encode("  LOW a,").ids)).toEqual([0, 2, 3, 5, 1, 1, 1, 1]);
  });

  it("truncates to maxLength - 2 content tokens and reports it", () => {
    const result = tok.encode("low low low low low low low");
    expect(result.truncated).toBe(true);
    expect(result.tokens).toBe(7);
    expect(Array.from(result.ids)).toEqual([0, 2, 2, 2, 2, 2, 2, 1]);
  });
});

describe("parseClipTokenizer", () => {
  const vocab = { "<|startoftext|>": 0, "<|endoftext|>": 1, "low</w>": 2, "a</w>": 3, "lo": 4, ",</w>": 5 };
  const blob = (text: string) => new Blob([text]);

  it("gives the same ids for vocab-merges and tokenizer-json layouts", async () => {
    const pair = await parseClipTokenizer({ "vocab.json": blob(JSON.stringify(vocab)), "merges.txt": blob("#version: 0.2\nl o\nlo w</w>\n") }, "vocab-merges");
    const json = await parseClipTokenizer(
      { "tokenizer.json": blob(JSON.stringify({ model: { type: "BPE", vocab, merges: ["l o", ["lo", "w</w>"]] } })) },
      "tokenizer-json",
    );
    expect(Array.from(json.encode("low a,").ids)).toEqual(Array.from(pair.encode("low a,").ids));
  });

  it("rejects files that are not a CLIP tokenizer", async () => {
    await expect(parseClipTokenizer({ "tokenizer.json": blob("{}") }, "tokenizer-json")).rejects.toThrow();
    await expect(parseClipTokenizer({ "vocab.json": blob("{}"), "merges.txt": blob("a b") }, "vocab-merges")).rejects.toThrow();
  });
});

// Tokenizer files are never in the repo; read them from an app directory's downloads when
// GENAI_APP_DIR is set (the host downloads them there on first import).
const assets = process.env.GENAI_APP_DIR && join(process.env.GENAI_APP_DIR, "downloads/models/openai/clip-vit-large-patch14");
const hasAssets = !!assets && existsSync(join(assets, "vocab.json")) && existsSync(join(assets, "merges.txt"));

describe.skipIf(!hasAssets)("ClipTokenizer (CLIP vocab)", () => {
  it("matches reference ids", () => {
    const tok = new ClipTokenizer(
      JSON.parse(readFileSync(join(assets!, "vocab.json"), "utf8")),
      readFileSync(join(assets!, "merges.txt"), "utf8"),
    );
    expect(Array.from(tok.encode("a photo of a cat").ids.slice(0, 7))).toEqual([49406, 320, 1125, 539, 320, 2368, 49407]);
  });
});
