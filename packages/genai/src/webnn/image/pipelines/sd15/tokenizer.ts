/** CLIP byte-level BPE tokenizer (openai/clip-vit-large-patch14), padded/truncated to 77 tokens. */

const PATTERN =
  /<\|startoftext\|>|<\|endoftext\|>|'s|'t|'re|'ve|'m|'ll|'d|[\p{L}]+|[\p{N}]|[^\s\p{L}\p{N}]+/giu;

export interface TokenizeResult {
  ids: Int32Array;
  /** Content tokens before truncation (excluding BOS/EOS). */
  tokens: number;
  truncated: boolean;
}

export class ClipTokenizer {
  readonly bos: number;
  readonly eos: number;
  private readonly ranks = new Map<string, number>();
  private readonly byteEncoder = bytesToUnicode();
  private readonly cache = new Map<string, string[]>();

  constructor(
    private readonly vocab: Record<string, number>,
    merges: string,
    readonly maxLength = 77,
  ) {
    const lines = merges.split("\n").filter((l) => l && !l.startsWith("#version"));
    lines.forEach((line, i) => this.ranks.set(line, i));
    this.bos = vocab["<|startoftext|>"];
    this.eos = vocab["<|endoftext|>"];
    if (this.bos === undefined || this.eos === undefined) throw new Error("vocabulary lacks CLIP start/end tokens");
  }

  encode(text: string): TokenizeResult {
    const content: number[] = [];
    const clean = text.replace(/\s+/g, " ").trim().toLowerCase();
    for (const match of clean.matchAll(PATTERN)) {
      const encoded = Array.from(new TextEncoder().encode(match[0]), (b) => this.byteEncoder[b]).join("");
      for (const piece of this.bpe(encoded)) {
        const id = this.vocab[piece];
        if (id !== undefined) content.push(id);
      }
    }
    const limit = this.maxLength - 2;
    const kept = content.slice(0, limit);
    const ids = new Int32Array(this.maxLength).fill(this.eos);
    ids[0] = this.bos;
    ids.set(kept, 1);
    ids[kept.length + 1] = this.eos;
    return { ids, tokens: content.length, truncated: content.length > limit };
  }

  private bpe(token: string): string[] {
    const cached = this.cache.get(token);
    if (cached) return cached;
    let word = [...token.slice(0, -1), token.slice(-1) + "</w>"];
    while (word.length > 1) {
      let best = -1;
      let bestRank = Infinity;
      for (let i = 0; i < word.length - 1; i++) {
        const rank = this.ranks.get(`${word[i]} ${word[i + 1]}`);
        if (rank !== undefined && rank < bestRank) (bestRank = rank), (best = i);
      }
      if (best < 0) break;
      const [a, b] = [word[best], word[best + 1]];
      const merged: string[] = [];
      for (let i = 0; i < word.length; i++) {
        if (i < word.length - 1 && word[i] === a && word[i + 1] === b) {
          merged.push(a + b);
          i++;
        } else merged.push(word[i]);
      }
      word = merged;
    }
    this.cache.set(token, word);
    return word;
  }
}

/** GPT-2/CLIP reversible byte → printable unicode mapping. */
function bytesToUnicode(): string[] {
  const bs: number[] = [];
  for (let i = 33; i <= 126; i++) bs.push(i);
  for (let i = 161; i <= 172; i++) bs.push(i);
  for (let i = 174; i <= 255; i++) bs.push(i);
  const cs = [...bs];
  let n = 0;
  for (let b = 0; b < 256; b++) {
    if (!bs.includes(b)) {
      bs.push(b);
      cs.push(256 + n++);
    }
  }
  const table: string[] = new Array(256);
  bs.forEach((b, i) => (table[b] = String.fromCharCode(cs[i])));
  return table;
}

/** Build a tokenizer from either layout: `vocab.json` + `merges.txt`, or `tokenizer.json`. */
export async function parseClipTokenizer(files: Record<string, Blob>, layout: string): Promise<ClipTokenizer> {
  if (layout === "tokenizer-json") {
    const json = JSON.parse(await files["tokenizer.json"].text()) as {
      model?: { type?: string; vocab?: Record<string, number>; merges?: (string | [string, string])[] };
    };
    const { vocab, merges } = json.model ?? {};
    if (!vocab || !Array.isArray(merges)) throw new Error("tokenizer.json has no BPE model.vocab/model.merges");
    return new ClipTokenizer(vocab, merges.map((m) => (Array.isArray(m) ? m.join(" ") : m)).join("\n"));
  }
  const vocab = JSON.parse(await files["vocab.json"].text()) as Record<string, number>;
  const merges = await files["merges.txt"].text();
  if (typeof vocab !== "object" || !vocab || !merges.trim()) throw new Error("vocab.json or merges.txt is empty");
  return new ClipTokenizer(vocab, merges);
}
