/**
 * Deterministic mock embedding provider (feature hashing).
 *
 * Uses the hashing trick: every token is hashed into one of `dim` buckets and
 * adds 1; the resulting vector is L2-normalized. Consequences:
 *
 * - **Deterministic**: identical text always yields the identical vector
 *   (verified by property tests with fixed seeds).
 * - **Meaningful similarity**: texts that share tokens have non-zero cosine
 *   similarity — vector retrieval behaves sensibly in tests and benchmarks
 *   instead of returning noise.
 * - **Zero network**: fully offline; the default provider for tests,
 *   benchmarks, and the CLI.
 *
 * The model id encodes the dimensionality
 * (`mock-hashing-v1-<dim>`), so cache entries for different dims never mix.
 *
 * @module
 */

import { normalizeText, DEFAULT_NORMALIZATION } from '../core/normalization.js'
import { tokenize } from '../core/tokenizer.js'
import type { EmbeddingProvider } from '../core/types.js'

/** FNV-1a 32-bit hash of a string. */
export function fnv1a32(text: string): number {
  let hash = 0x811c9dc5
  for (let i = 0; i < text.length; i++) {
    hash ^= text.charCodeAt(i)
    hash = Math.imul(hash, 0x01000193) >>> 0
  }
  return hash >>> 0
}

/** Model id prefix for the hashing provider. */
export const MOCK_PROVIDER_PREFIX = 'mock-hashing-v1'

/** Default dimension of the mock provider. */
export const DEFAULT_MOCK_DIM = 256

/**
 * Create a deterministic hashing embedding provider.
 *
 * @param dim Vector dimensionality (>= 1). Part of the provider identity.
 */
export function createMockEmbeddingProvider(dim: number = DEFAULT_MOCK_DIM): EmbeddingProvider {
  if (!Number.isInteger(dim) || dim < 1 || dim > 8192) {
    throw new RangeError(`dim must be an integer in [1, 8192], got ${dim}`)
  }
  return {
    id: `${MOCK_PROVIDER_PREFIX}-${dim}`,
    dim,
    async embed(texts: readonly string[]): Promise<Float32Array[]> {
      return texts.map((text) => embedOne(text, dim))
    },
  }
}

/** Embed a single text via feature hashing over its tokens. */
function embedOne(text: string, dim: number): Float32Array {
  const vector = new Float32Array(dim)
  const normalized = normalizeText(text, DEFAULT_NORMALIZATION)
  for (const token of tokenize(normalized, null)) {
    const bucket = fnv1a32(token) % dim
    vector[bucket] = (vector[bucket] ?? 0) + 1
  }
  let sumSquares = 0
  for (let i = 0; i < dim; i++) {
    const v = vector[i] ?? 0
    sumSquares += v * v
  }
  if (sumSquares === 0) return vector
  const norm = Math.sqrt(sumSquares)
  for (let i = 0; i < dim; i++) {
    vector[i] = (vector[i] ?? 0) / norm
  }
  return vector
}
