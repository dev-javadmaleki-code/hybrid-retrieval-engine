import { describe, expect, it } from 'vitest'

import {
  createMockReranker,
  jaccardOverlap,
  MOCK_RERANKER_ID,
} from '../../src/adapters/reranker-mock.js'

describe('jaccardOverlap', () => {
  it('computes intersection over union', () => {
    expect(jaccardOverlap(new Set(['a', 'b']), new Set(['b', 'c']))).toBeCloseTo(1 / 3, 12)
    expect(jaccardOverlap(new Set(['a']), new Set(['a']))).toBe(1)
    expect(jaccardOverlap(new Set(['a']), new Set(['b']))).toBe(0)
  })

  it('returns 0 for empty sets', () => {
    expect(jaccardOverlap(new Set(), new Set(['a']))).toBe(0)
    expect(jaccardOverlap(new Set(['a']), new Set())).toBe(0)
  })
})

describe('createMockReranker', () => {
  it('identifies itself', () => {
    expect(createMockReranker().id).toBe(MOCK_RERANKER_ID)
  })

  it('scores query–content token overlap (stopwords removed, case-folded)', async () => {
    const reranker = createMockReranker()
    const scored = await reranker.rerank('BM25 lexical ranking', [
      { chunkId: 'relevant', content: 'BM25 lexical ranking scores documents' },
      { chunkId: 'other', content: 'sqlite storage and caching layers' },
    ])
    const byId = new Map(scored.map((s) => [s.chunkId, s.score]))
    expect(byId.get('relevant')).toBeGreaterThan(byId.get('other') ?? 0)
    expect(byId.get('other')).toBe(0)
  })

  it('is deterministic', async () => {
    const reranker = createMockReranker()
    const candidates = [
      { chunkId: 'a', content: 'alpha beta gamma' },
      { chunkId: 'b', content: 'beta gamma delta' },
    ]
    const first = await reranker.rerank('beta gamma', candidates)
    const second = await reranker.rerank('beta gamma', candidates)
    expect([...first]).toEqual([...second])
  })

  it('handles stopword-only queries with zero scores', async () => {
    const reranker = createMockReranker()
    const scored = await reranker.rerank('the of and', [
      { chunkId: 'a', content: 'anything at all' },
    ])
    expect(scored[0]?.score).toBe(0)
  })

  it('returns scores for every candidate', async () => {
    const reranker = createMockReranker()
    const candidates = Array.from({ length: 10 }, (_, i) => ({
      chunkId: `c${i}`,
      content: `document ${i} retrieval text`,
    }))
    const scored = await reranker.rerank('retrieval', candidates)
    expect(scored.length).toBe(10)
    expect(scored.every((s) => s.score > 0)).toBe(true)
  })

  it('ignores candidate order (per-candidate scoring)', async () => {
    const reranker = createMockReranker()
    const candidates = [
      { chunkId: 'a', content: 'shared text' },
      { chunkId: 'b', content: 'shared text' },
    ]
    const forward = await reranker.rerank('shared', candidates)
    const reversed = await reranker.rerank('shared', [...candidates].reverse())
    const byId = new Map(reversed.map((s) => [s.chunkId, s.score]))
    for (const s of forward) {
      expect(byId.get(s.chunkId)).toBe(s.score)
    }
  })
})
