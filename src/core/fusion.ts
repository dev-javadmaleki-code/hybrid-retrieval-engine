/**
 * Rank fusion: Reciprocal Rank Fusion (RRF) and weighted fusion.
 *
 * **Raw lexical and vector scores are never compared as if calibrated.**
 * Lexical scores are unbounded BM25 sums; vector scores are bounded cosines.
 * The two fusion strategies each avoid raw comparison:
 *
 * - **RRF** (Cormack et al., 2009) uses only *ranks*:
 *   `score(d) = Σ_l 1 / (k + rank_l(d))`, with `k = 60` by convention.
 * - **Weighted fusion** min–max normalizes each list to [0, 1] first. This is
 *   a deterministic, order-preserving transform *within one retrieval
 *   system*; the fused score is still not a calibrated probability. RRF is the
 *   default for this reason.
 *
 * Both implementations are pure and produce per-result breakdowns so callers
 * can explain every ranking decision.
 *
 * @module
 */

import type { FusionStrategy, ListEntry, ScoreExplanation } from './types.js'

/** One entry of an input retrieval list. */
export interface FusionInput {
  readonly chunkId: string
  /** Raw score in the list's own scale (never compared across lists). */
  readonly score: number
}

/** Fused candidate with explanation components. */
export interface FusedCandidate {
  readonly chunkId: string
  /** Fused score (strategy-specific scale). */
  readonly fusedScore: number
  readonly lexical: ListEntry | null
  readonly vector: ListEntry | null
  readonly lexicalContribution: number
  readonly vectorContribution: number
}

/** Default RRF constant. */
export const DEFAULT_RRF_K = 60

/** Default weighted-fusion weights (equal). */
export const DEFAULT_WEIGHTS = { lexicalWeight: 0.5, vectorWeight: 0.5 } as const

/** Sort candidates by descending score; ties broken by ascending chunk id. */
function sortByScoreDesc(list: readonly FusionInput[]): FusionInput[] {
  return [...list].sort((a, b) => b.score - a.score || (a.chunkId < b.chunkId ? -1 : 1))
}

/**
 * Min–max normalize a list to [0, 1]. Order-preserving; a single-entry or
 * constant list maps to 1 (its own best). Deterministic.
 */
export function minMaxNormalize(list: readonly FusionInput[]): Array<
  FusionInput & {
    normalized: number
  }
> {
  if (list.length === 0) return []
  const scores = list.map((e) => e.score)
  const min = Math.min(...scores)
  const max = Math.max(...scores)
  return list.map((e) => ({
    ...e,
    normalized: max === min ? 1 : (e.score - min) / (max - min),
  }))
}

/** Build a rank map (chunkId → 1-based rank) for an ordered list. */
function rankMap(list: readonly FusionInput[]): Map<string, number> {
  const ranks = new Map<string, number>()
  const sorted = sortByScoreDesc(list)
  for (let i = 0; i < sorted.length; i++) {
    const entry = sorted[i]
    if (entry !== undefined && !ranks.has(entry.chunkId)) {
      ranks.set(entry.chunkId, ranks.size + 1)
    }
  }
  return ranks
}

/**
 * Reciprocal Rank Fusion. `score(d) = 1/(k + rank_lex(d)) + 1/(k + rank_vec(d))`
 * over the lists the chunk appears in. Uses ranks only — score values are
 * ignored (only their induced order matters).
 */
export function reciprocalRankFusion(
  lexical: readonly FusionInput[],
  vector: readonly FusionInput[],
  options: { k?: number; limit?: number } = {}
): FusedCandidate[] {
  const k = options.k ?? DEFAULT_RRF_K
  if (!Number.isFinite(k) || k <= 0) {
    throw new RangeError(`RRF k must be a positive finite number, got ${k}`)
  }
  const limit = options.limit ?? Number.POSITIVE_INFINITY

  const lexRanks = rankMap(lexical)
  const vecRanks = rankMap(vector)
  const chunkIds = new Set<string>([...lexRanks.keys(), ...vecRanks.keys()])

  const fused: FusedCandidate[] = []
  for (const chunkId of chunkIds) {
    const lexRank = lexRanks.get(chunkId)
    const vecRank = vecRanks.get(chunkId)
    const lexContribution = lexRank === undefined ? 0 : 1 / (k + lexRank)
    const vecContribution = vecRank === undefined ? 0 : 1 / (k + vecRank)
    fused.push({
      chunkId,
      fusedScore: lexContribution + vecContribution,
      lexical:
        lexRank === undefined
          ? null
          : { rank: lexRank, score: scoreOf(lexical, chunkId), normalized: null },
      vector:
        vecRank === undefined
          ? null
          : { rank: vecRank, score: scoreOf(vector, chunkId), normalized: null },
      lexicalContribution: lexContribution,
      vectorContribution: vecContribution,
    })
  }
  return sortFused(fused).slice(0, limit)
}

/**
 * Weighted fusion with min–max per-list normalization:
 * `score(d) = w_lex · norm_lex(d) + w_vec · norm_vec(d)`, weights scaled to
 * sum to 1. Both lists participate with their normalized scores; a chunk in
 * only one list gets 0 from the other.
 *
 * A candidate that appears **only** in lists whose weight is exactly 0 is
 * dropped: its fused score is 0 by construction (no measurement of its own),
 * so keeping it would only add noise. With an extreme weight the result is
 * exactly the contributing system's own ranking.
 */
export function weightedFusion(
  lexical: readonly FusionInput[],
  vector: readonly FusionInput[],
  options: { lexicalWeight?: number; vectorWeight?: number; limit?: number } = {}
): FusedCandidate[] {
  const lexicalWeight = options.lexicalWeight ?? DEFAULT_WEIGHTS.lexicalWeight
  const vectorWeight = options.vectorWeight ?? DEFAULT_WEIGHTS.vectorWeight
  if (!Number.isFinite(lexicalWeight) || lexicalWeight < 0) {
    throw new RangeError(`lexicalWeight must be a finite number >= 0, got ${lexicalWeight}`)
  }
  if (!Number.isFinite(vectorWeight) || vectorWeight < 0) {
    throw new RangeError(`vectorWeight must be a finite number >= 0, got ${vectorWeight}`)
  }
  if (lexicalWeight === 0 && vectorWeight === 0) {
    throw new RangeError('lexicalWeight and vectorWeight cannot both be 0')
  }
  const limit = options.limit ?? Number.POSITIVE_INFINITY

  const total = lexicalWeight + vectorWeight
  const wLex = lexicalWeight / total
  const wVec = vectorWeight / total

  const lexNorm = minMaxNormalize(sortByScoreDesc(lexical))
  const vecNorm = minMaxNormalize(sortByScoreDesc(vector))
  const lexMap = new Map(lexNorm.map((e) => [e.chunkId, e] as const))
  const lexRank = new Map(lexNorm.map((e, i) => [e.chunkId, i + 1] as const))
  const vecMap = new Map(vecNorm.map((e) => [e.chunkId, e] as const))
  const vecRank = new Map(vecNorm.map((e, i) => [e.chunkId, i + 1] as const))

  const chunkIds = new Set<string>([
    ...(wLex > 0 ? lexMap.keys() : []),
    ...(wVec > 0 ? vecMap.keys() : []),
  ])
  const fused: FusedCandidate[] = []
  for (const chunkId of chunkIds) {
    const lex = lexMap.get(chunkId)
    const vec = vecMap.get(chunkId)
    const lexNormValue = lex?.normalized ?? 0
    const vecNormValue = vec?.normalized ?? 0
    const lexRankValue = lexRank.get(chunkId)
    const vecRankValue = vecRank.get(chunkId)
    fused.push({
      chunkId,
      fusedScore: wLex * lexNormValue + wVec * vecNormValue,
      lexical:
        lex === undefined || lexRankValue === undefined
          ? null
          : { rank: lexRankValue, score: lex.score, normalized: lex.normalized },
      vector:
        vec === undefined || vecRankValue === undefined
          ? null
          : { rank: vecRankValue, score: vec.score, normalized: vec.normalized },
      lexicalContribution: wLex * lexNormValue,
      vectorContribution: wVec * vecNormValue,
    })
  }
  return sortFused(fused).slice(0, limit)
}

/** Fuse two lists with the given strategy. */
export function fuse(
  strategy: FusionStrategy,
  lexical: readonly FusionInput[],
  vector: readonly FusionInput[],
  limit?: number
): FusedCandidate[] {
  if (strategy.kind === 'rrf') {
    return reciprocalRankFusion(lexical, vector, { k: strategy.k, limit })
  }
  return weightedFusion(lexical, vector, {
    lexicalWeight: strategy.lexicalWeight,
    vectorWeight: strategy.vectorWeight,
    limit,
  })
}

/** Build the explanation sub-object for a fused candidate. */
export function toFusionExplanation(
  candidate: FusedCandidate,
  kind: FusionStrategy['kind']
): ScoreExplanation['fusion'] {
  return {
    kind,
    score: candidate.fusedScore,
    lexicalContribution: candidate.lexicalContribution,
    vectorContribution: candidate.vectorContribution,
  }
}

function sortFused(list: readonly FusedCandidate[]): FusedCandidate[] {
  return [...list].sort((a, b) => b.fusedScore - a.fusedScore || (a.chunkId < b.chunkId ? -1 : 1))
}

function scoreOf(list: readonly FusionInput[], chunkId: string): number {
  return list.find((e) => e.chunkId === chunkId)?.score ?? 0
}
