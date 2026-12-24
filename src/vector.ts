/**
 * Deterministic embedding utilities. Ships a zero-dependency
 * {@link HashingEmbedder} (the "poor man's embedding": signed feature hashing
 * of unigrams + bigrams) plus cosine helpers, so the vector stage of the
 * engine works out of the box. Real embedding models can be plugged in via
 * the {@link EmbeddingFunction} interface.
 */

import type { ScoredDoc } from './types.js'
import { bigrams, tokenize } from './tokenizer.js'

/** A batch text embedding provider. Implementations must be deterministic. */
export interface EmbeddingFunction {
  /** Embed each text; the returned array must match `texts.length`. */
  embed(texts: string[]): Promise<number[][]>
}

/** Options for {@link HashingEmbedder}. */
export interface HashingEmbedderOptions {
  /** Vector dimensionality. Default `256`. Must be an integer `>= 1`. */
  dims?: number
  /** Hash term bigrams in addition to unigrams. Default `true`. */
  useBigrams?: boolean
}

const FNV_OFFSET_BASIS = 0x811c9dc5 // 2166136261
const FNV_PRIME = 0x01000193 // 16777619

/**
 * 32-bit FNV-1a hash of a UTF-8 encoded string, returned as an unsigned
 * 32-bit integer. FNV-1a is small, fast, and has acceptable avalanche
 * behavior for feature hashing.
 */
function fnv1a32(input: string): number {
  let hash = FNV_OFFSET_BASIS
  for (const byte of new TextEncoder().encode(input)) {
    hash = (hash ^ byte) >>> 0
    hash = Math.imul(hash, FNV_PRIME) >>> 0
  }
  return hash >>> 0
}

/**
 * Deterministic hashing embedder.
 *
 * Each text is tokenized, its unigrams (and by default space-joined bigrams)
 * are hashed with FNV-1a into `dims` buckets, and each occurrence adds `±1`
 * to its bucket — negative when the hash is odd ("signed hashing", which
 * cancels collision bias instead of accumulating it). The final vector is
 * L2-normalized, so cosine similarity reduces to a dot product.
 *
 * Empty or whitespace-only texts produce the zero vector, which is
 * orthogonal to everything.
 */
export class HashingEmbedder implements EmbeddingFunction {
  readonly dims: number
  readonly useBigrams: boolean

  constructor(opts: HashingEmbedderOptions = {}) {
    const { dims = 256, useBigrams = true } = opts
    if (!Number.isInteger(dims) || dims < 1) {
      throw new RangeError(`dims must be an integer >= 1, got ${dims}`)
    }
    this.dims = dims
    this.useBigrams = useBigrams
  }

  /**
   * Embed a batch of texts. Order is preserved; the output length always
   * equals the input length.
   */
  async embed(texts: string[]): Promise<number[][]> {
    return texts.map((text) => this.embedOne(text))
  }

  private embedOne(text: string): number[] {
    const vector = new Array<number>(this.dims).fill(0)
    const terms = tokenize(text).map((token) => token.term)
    const features = this.useBigrams ? [...terms, ...bigrams(terms)] : terms

    for (const feature of features) {
      const hash = fnv1a32(feature)
      const index = hash % this.dims
      const sign = hash % 2 === 1 ? -1 : 1
      vector[index] = (vector[index] ?? 0) + sign
    }

    const norm = Math.sqrt(vector.reduce((sum, x) => sum + x * x, 0))
    if (norm === 0) return vector
    return vector.map((x) => x / norm)
  }
}

/**
 * Cosine similarity of two equal-length vectors: `a·b / (‖a‖·‖b‖)`. Zero
 * vectors yield `0` (they have no direction). Length mismatch throws a
 * `RangeError` — it almost always indicates a bug in an embedding provider.
 */
export function cosine(a: number[], b: number[]): number {
  if (a.length !== b.length) {
    throw new RangeError(`cosine requires equal-length vectors, got ${a.length} and ${b.length}`)
  }
  let dot = 0
  let normA = 0
  let normB = 0
  for (let i = 0; i < a.length; i++) {
    const x = a[i] ?? 0
    const y = b[i] ?? 0
    dot += x * y
    normA += x * x
    normB += y * y
  }
  if (normA === 0 || normB === 0) return 0
  return dot / (Math.sqrt(normA) * Math.sqrt(normB))
}

/**
 * Rank `vectors` by cosine similarity to `query` and return the top `k`
 * entries as {@link ScoredDoc}s (descending score, ties broken by docId for
 * determinism). `k <= 0` returns an empty array; `k` larger than the map
 * returns everything.
 */
export function topK(vectors: Map<string, number[]>, query: number[], k: number): ScoredDoc[] {
  if (k <= 0) return []
  const scored: ScoredDoc[] = []
  for (const [docId, vector] of vectors) {
    scored.push({ docId, score: cosine(query, vector) })
  }
  return scored.sort((a, b) => b.score - a.score || (a.docId < b.docId ? -1 : 1)).slice(0, k)
}
