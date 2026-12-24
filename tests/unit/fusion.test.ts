import { describe, expect, it } from 'vitest'

import {
  DEFAULT_RRF_K,
  fuse,
  minMaxNormalize,
  reciprocalRankFusion,
  weightedFusion,
} from '../../src/core/fusion.js'

const lex = [
  { chunkId: 'a', score: 8 },
  { chunkId: 'b', score: 5 },
  { chunkId: 'c', score: 2 },
]
const vec = [
  { chunkId: 'b', score: 0.9 },
  { chunkId: 'd', score: 0.7 },
  { chunkId: 'a', score: 0.4 },
]

describe('reciprocalRankFusion', () => {
  it('computes the RRF formula from ranks only', () => {
    const fused = reciprocalRankFusion(lex, vec, { k: 60 })
    const byId = new Map(fused.map((f) => [f.chunkId, f]))
    expect(byId.get('a')?.fusedScore).toBeCloseTo(1 / 61 + 1 / 63, 12)
    expect(byId.get('b')?.fusedScore).toBeCloseTo(1 / 62 + 1 / 61, 12)
    expect(byId.get('c')?.fusedScore).toBeCloseTo(1 / 63, 12)
    expect(byId.get('d')?.fusedScore).toBeCloseTo(1 / 62, 12)
  })

  it('ignores raw score magnitudes (rank invariance)', () => {
    const scaledLex = lex.map((e) => ({ ...e, score: e.score * 1000 }))
    const a = reciprocalRankFusion(lex, vec, { k: 60 })
    const b = reciprocalRankFusion(scaledLex, vec, { k: 60 })
    expect(a.map((f) => [f.chunkId, f.fusedScore])).toEqual(b.map((f) => [f.chunkId, f.fusedScore]))
  })

  it('breaks ties deterministically by chunk id', () => {
    const list = [
      { chunkId: 'x', score: 1 },
      { chunkId: 'a', score: 1 },
      { chunkId: 'm', score: 1 },
    ]
    const fused = reciprocalRankFusion(list, [], { k: 60 })
    expect(fused.map((f) => f.chunkId)).toEqual(['a', 'm', 'x'])
  })

  it('ranks a chunk found by both systems above a chunk found by one', () => {
    const fused = reciprocalRankFusion(lex, vec, { k: 60 })
    // 'b' appears rank 2 in both lists; 'a' rank 1 + rank 3. b: 1/62+1/61 vs
    // a: 1/61+1/63 → b wins. 'd' (single list, rank 2) must lose to both.
    const ids = fused.map((f) => f.chunkId)
    expect(ids.indexOf('a')).toBeLessThan(ids.indexOf('d'))
    expect(ids.indexOf('b')).toBeLessThan(ids.indexOf('d'))
    expect(fused[0]?.chunkId).toBe('b')
  })

  it('handles empty lists', () => {
    expect(reciprocalRankFusion([], [], {})).toEqual([])
    const onlyLex = reciprocalRankFusion(lex, [], {})
    expect(onlyLex.map((f) => f.chunkId)).toEqual(['a', 'b', 'c'])
  })

  it('applies the limit', () => {
    const fused = reciprocalRankFusion(lex, vec, { limit: 2 })
    expect(fused.length).toBe(2)
  })

  it('rejects invalid k', () => {
    expect(() => reciprocalRankFusion(lex, vec, { k: 0 })).toThrow(RangeError)
    expect(() => reciprocalRankFusion(lex, vec, { k: -1 })).toThrow(RangeError)
  })

  it('exposes list entries and contributions for explanations', () => {
    const fused = reciprocalRankFusion(lex, vec, { k: 60 })
    const b = fused.find((f) => f.chunkId === 'b')
    expect(b?.lexical).toMatchObject({ rank: 2, score: 5 })
    expect(b?.vector).toMatchObject({ rank: 1, score: 0.9 })
    expect(b?.lexicalContribution).toBeCloseTo(1 / 62, 12)
    expect(b?.vectorContribution).toBeCloseTo(1 / 61, 12)
    const d = fused.find((f) => f.chunkId === 'd')
    expect(d?.lexical).toBeNull()
    expect(d?.vector?.rank).toBe(2)
  })

  it('defaults to k = 60', () => {
    expect(DEFAULT_RRF_K).toBe(60)
    const a = reciprocalRankFusion(lex, vec, {})
    const b = reciprocalRankFusion(lex, vec, { k: 60 })
    expect(a).toEqual(b)
  })
})

describe('minMaxNormalize', () => {
  it('maps min → 0 and max → 1, preserving order', () => {
    const normalized = minMaxNormalize(lex)
    expect(normalized.map((e) => e.chunkId)).toEqual(['a', 'b', 'c'])
    expect(normalized[0]?.normalized).toBeCloseTo(1, 12)
    expect(normalized[1]?.normalized).toBeCloseTo(3 / 6, 12)
    expect(normalized[2]?.normalized).toBeCloseTo(0, 12)
  })

  it('maps constant lists to 1', () => {
    const normalized = minMaxNormalize([
      { chunkId: 'a', score: 5 },
      { chunkId: 'b', score: 5 },
    ])
    expect(normalized.every((e) => e.normalized === 1)).toBe(true)
  })

  it('returns [] for empty input', () => {
    expect(minMaxNormalize([])).toEqual([])
  })
})

describe('weightedFusion', () => {
  it('computes the weighted sum of min-max normalized scores', () => {
    const fused = weightedFusion(lex, vec, { lexicalWeight: 0.5, vectorWeight: 0.5 })
    const byId = new Map(fused.map((f) => [f.chunkId, f]))
    // a: lex norm 1, vec norm (0.4-0.4)/(0.9-0.4) = 0 → 0.5
    expect(byId.get('a')?.fusedScore).toBeCloseTo(0.5, 12)
    // b: lex 0.5, vec 1 → 0.75
    expect(byId.get('b')?.fusedScore).toBeCloseTo(0.75, 12)
    // c: lex 0, absent → 0
    expect(byId.get('c')?.fusedScore).toBeCloseTo(0, 12)
    // d: absent, vec (0.7-0.4)/0.5 = 0.6 → 0.3
    expect(byId.get('d')?.fusedScore).toBeCloseTo(0.3, 12)
  })

  it('normalizes weights to sum to one (scale invariance)', () => {
    const a = weightedFusion(lex, vec, { lexicalWeight: 0.25, vectorWeight: 0.75 })
    const b = weightedFusion(lex, vec, { lexicalWeight: 1, vectorWeight: 3 })
    expect(a.map((f) => f.fusedScore)).toEqual(b.map((f) => f.fusedScore))
  })

  it('respects weight extremes', () => {
    const onlyLexical = weightedFusion(lex, vec, { lexicalWeight: 1, vectorWeight: 0 })
    expect(onlyLexical.map((f) => f.chunkId)).toEqual(['a', 'b', 'c'])
    const onlyVector = weightedFusion(lex, vec, { lexicalWeight: 0, vectorWeight: 1 })
    expect(onlyVector.map((f) => f.chunkId)).toEqual(['b', 'd', 'a'])
  })

  it('rejects invalid weights', () => {
    expect(() => weightedFusion(lex, vec, { lexicalWeight: -1 })).toThrow(RangeError)
    expect(() => weightedFusion(lex, vec, { lexicalWeight: 0, vectorWeight: 0 })).toThrow(
      RangeError
    )
    expect(() => weightedFusion(lex, vec, { lexicalWeight: Number.NaN })).toThrow(RangeError)
  })

  it('exposes normalized scores in explanations', () => {
    const fused = weightedFusion(lex, vec, { lexicalWeight: 0.5, vectorWeight: 0.5 })
    const a = fused.find((f) => f.chunkId === 'a')
    expect(a?.lexical?.normalized).toBeCloseTo(1, 12)
    expect(a?.vector?.normalized).toBeCloseTo(0, 12)
    expect(a?.vector?.rank).toBe(3)
  })

  it('handles empty lists', () => {
    expect(weightedFusion([], [], {})).toEqual([])
    expect(weightedFusion([], vec, {}).map((f) => f.chunkId)).toEqual(
      reciprocalRankFusion([], vec, {}).map((f) => f.chunkId)
    )
  })
})

describe('fuse', () => {
  it('dispatches by strategy kind', () => {
    const rrf = fuse({ kind: 'rrf', k: 60 }, lex, vec)
    const weighted = fuse({ kind: 'weighted', lexicalWeight: 1, vectorWeight: 0 }, lex, vec)
    expect(rrf[0]?.chunkId).toBe('b')
    expect(weighted.map((f) => f.chunkId)).toEqual(['a', 'b', 'c'])
  })
})
