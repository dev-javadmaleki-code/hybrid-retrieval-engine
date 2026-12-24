/**
 * Reciprocal Rank Fusion (RRF): combine any number of ranked lists into one
 * consensus ranking using only the ranks, not the raw scores — which is
 * exactly what a hybrid BM25 + vector pipeline needs, because BM25 scores and
 * cosine similarities live on incomparable scales.
 */

import type { ScoredDoc } from './types.js'

/** Options for {@link reciprocalRankFusion}. */
export interface RRFOptions {
  /**
   * Rank smoothing constant. Default `60`, the value used (and shown to be
   * robust) in the original RRF paper: Cormack, Clarke & Buettcher,
   * "Reciprocal Rank Fusion outperforms Condorcet and individual Rank
   * Learning Methods" (SIGIR 2009). `k` dampens the contribution of top
   * ranks — with `k = 60`, rank 1 contributes 1/61 ≈ 0.0164 and rank 10
   * contributes 1/70 ≈ 0.0143, a ratio of ~1.15 — so a single list's #1 hit
   * cannot dominate, and documents found by *multiple* lists (the consensus
   * signal) win. Must be `>= 0`.
   */
  k?: number
  /**
   * Per-list weights. Defaults to `1` for every list. The array length must
   * match the number of lists; entries must be finite and `>= 0`.
   */
  weights?: number[]
}

/**
 * Fuse ranked lists with weighted RRF.
 *
 * ```
 * RRF(d) = Σ_i  w_i / (k + rank_i(d))    rank_i(d) ∈ {1, 2, ...}
 * ```
 *
 * A document missing from list `i` contributes nothing for that list; ranks
 * are 1-based. The result contains every document seen in any list, sorted by
 * descending fused score with ties broken by docId (ascending) so output is
 * fully deterministic.
 *
 * @example
 * reciprocalRankFusion([[{ docId: 'a', score: 9 }], [{ docId: 'b', score: 0.2 }]])
 */
export function reciprocalRankFusion(lists: ScoredDoc[][], opts: RRFOptions = {}): ScoredDoc[] {
  const k = opts.k ?? 60
  if (!Number.isFinite(k) || k < 0) {
    throw new RangeError(`k must be a finite number >= 0, got ${k}`)
  }
  const weights = opts.weights ?? lists.map(() => 1)
  if (weights.length !== lists.length) {
    throw new RangeError(
      `weights length (${weights.length}) must match the number of lists (${lists.length})`
    )
  }

  const fused = new Map<string, number>()
  for (let i = 0; i < lists.length; i++) {
    const weight = weights[i] ?? 0
    if (!Number.isFinite(weight) || weight < 0) {
      throw new RangeError(`weights[${i}] must be a finite number >= 0, got ${weight}`)
    }
    const list = lists[i] ?? []
    for (let rank = 0; rank < list.length; rank++) {
      const doc = list[rank]
      if (!doc) continue
      const contribution = weight / (k + rank + 1) // rank is 1-based: rank + 1
      fused.set(doc.docId, (fused.get(doc.docId) ?? 0) + contribution)
    }
  }

  return [...fused.entries()]
    .map(([docId, score]) => ({ docId, score }))
    .sort((a, b) => b.score - a.score || (a.docId < b.docId ? -1 : 1))
}
