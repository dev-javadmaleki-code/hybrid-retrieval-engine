/**
 * Exact vector similarity helpers (brute-force cosine).
 *
 * The engine stores embeddings as Float32 BLOBs in SQLite and scores them in
 * TypeScript. This is a correctness-first choice: exact search has no
 * recall/precision loss from approximate indexes at library-scale corpus
 * sizes, and keeps the dependency surface at zero (no sqlite-vec native
 * extension). See docs/DECISIONS.md.
 *
 * @module
 */

/**
 * Cosine similarity of two vectors. Zero-norm vectors score 0 (they carry no
 * direction); dimensions must match.
 */
export function cosineSimilarity(a: Float32Array, b: Float32Array): number {
  if (a.length !== b.length) {
    throw new RangeError(`cosineSimilarity dimension mismatch: ${a.length} vs ${b.length}`)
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
