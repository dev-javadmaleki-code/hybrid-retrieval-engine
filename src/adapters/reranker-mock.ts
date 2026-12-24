/**
 * Deterministic mock reranker.
 *
 * Scores each candidate by Jaccard similarity between the normalized token
 * sets of the query and the candidate content (stopwords removed). Completely
 * offline, order-independent per candidate, and stable across runs — suitable
 * for tests and as the reference implementation of the {@link Reranker} port.
 *
 * @module
 */

import { DEFAULT_NORMALIZATION, normalizeText } from '../core/normalization.js'
import { tokenize } from '../core/tokenizer.js'
import { ENGLISH_STOPWORDS } from '../core/tokenizer.js'
import type { Reranker, RerankCandidate, RerankedCandidate } from '../core/types.js'

/** Model identity of the mock reranker. */
export const MOCK_RERANKER_ID = 'mock-token-overlap-v1'

/** Compute the Jaccard overlap between two token sets (0 when either is empty). */
export function jaccardOverlap(a: ReadonlySet<string>, b: ReadonlySet<string>): number {
  if (a.size === 0 || b.size === 0) return 0
  let intersection = 0
  for (const token of a) {
    if (b.has(token)) intersection++
  }
  return intersection / (a.size + b.size - intersection)
}

/** Create the deterministic token-overlap mock reranker. */
export function createMockReranker(): Reranker {
  return {
    id: MOCK_RERANKER_ID,
    async rerank(
      query: string,
      candidates: readonly RerankCandidate[]
    ): Promise<readonly RerankedCandidate[]> {
      const queryTokens = new Set(
        tokenize(normalizeText(query, DEFAULT_NORMALIZATION), ENGLISH_STOPWORDS)
      )
      return candidates.map((candidate) => ({
        chunkId: candidate.chunkId,
        score: jaccardOverlap(
          queryTokens,
          new Set(
            tokenize(normalizeText(candidate.content, DEFAULT_NORMALIZATION), ENGLISH_STOPWORDS)
          )
        ),
      }))
    },
  }
}
