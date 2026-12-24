/**
 * Okapi BM25 scoring.
 *
 * Implemented over a persisted inverted index (see `adapters/storage-sqlite.ts`);
 * this module contains the pure, unit-testable parts of the formula:
 *
 * ```
 * score(D, Q) = Σ_{t ∈ Q} idf(t) · tf(t,D) · (k1 + 1)
 *                             ─────────────────────────────────────
 *                             tf(t,D) + k1 · (1 − b + b · |D| / avgdl)
 *
 * idf(t) = ln(1 + (N − df(t) + 0.5) / (df(t) + 0.5))
 * ```
 *
 * `k1` (default 1.2) controls term-frequency saturation; `b` (default 0.75)
 * controls document-length normalization. The idf variant adds 1 inside the
 * logarithm (as used by Lucene and ATIRE) so idf is always positive — the raw
 * Robertson–Spärck Jones idf goes negative for terms present in more than half
 * the collection, which inverts the score contribution.
 *
 * Document frequency and collection size are computed **corpus-wide** (over
 * all indexed chunks), matching Lucene's behaviour: metadata filters restrict
 * which documents are scored and returned, not the collection statistics.
 *
 * @module
 */

import type { Bm25Config, Bm25Stats } from './types.js'

/** Default BM25 parameters (Okapi defaults). */
export const DEFAULT_BM25: Bm25Config = {
  k1: 1.2,
  b: 0.75,
}

/** Validate and resolve BM25 parameters. */
export function resolveBm25Config(partial: Partial<Bm25Config> | undefined): Bm25Config {
  const config = { ...DEFAULT_BM25, ...partial }
  if (!Number.isFinite(config.k1) || config.k1 < 0) {
    throw new RangeError(`bm25.k1 must be a finite number >= 0, got ${config.k1}`)
  }
  if (!Number.isFinite(config.b) || config.b < 0 || config.b > 1) {
    throw new RangeError(`bm25.b must be in [0, 1], got ${config.b}`)
  }
  return config
}

/**
 * Inverse document frequency of a term (Lucene/ATIRE variant, always > 0).
 *
 * @param stats Collection statistics.
 * @returns idf in nats.
 */
export function inverseDocumentFrequency(stats: Bm25Stats): number {
  const { documentCount: n, documentFrequency: df } = stats
  if (n <= 0 || df <= 0) return 0
  return Math.log(1 + (n - df + 0.5) / (df + 0.5))
}

/**
 * Okapi BM25 contribution of a single query term for one document.
 *
 * @param tf Term frequency in the document.
 * @param stats Collection + document statistics.
 * @param params k1/b configuration.
 */
export function bm25TermScore(tf: number, stats: Bm25Stats, params: Bm25Config): number {
  if (tf <= 0) return 0
  const { documentLength: dl, averageDocumentLength: avgdl } = stats
  const { k1, b } = params
  const norm = avgdl > 0 ? dl / avgdl : 1
  const denominator = tf + k1 * (1 - b + b * norm)
  return inverseDocumentFrequency(stats) * ((tf * (k1 + 1)) / denominator)
}

/**
 * Full BM25 score of a document for a query: the sum of per-term
 * contributions. Query terms carry their precomputed idf (the same shape the
 * SQL implementation binds), so per-term document frequencies are never
 * conflated.
 *
 * @param termFrequencies Term → tf mapping for the document.
 * @param queryTerms Query terms with their idf (duplicates contribute
 * multiple times, as in standard Okapi BM25).
 * @param stats Document-level statistics.
 * @param params k1/b configuration.
 */
export function bm25Score(
  termFrequencies: ReadonlyMap<string, number>,
  queryTerms: ReadonlyArray<{ term: string; idf: number }>,
  stats: { documentLength: number; averageDocumentLength: number },
  params: Bm25Config
): number {
  let score = 0
  for (const { term, idf } of queryTerms) {
    const tf = termFrequencies.get(term)
    if (tf === undefined || tf === 0) continue
    const { documentLength: dl, averageDocumentLength: avgdl } = stats
    const { k1, b } = params
    const norm = avgdl > 0 ? dl / avgdl : 1
    score += idf * ((tf * (k1 + 1)) / (tf + k1 * (1 - b + b * norm)))
  }
  return score
}
