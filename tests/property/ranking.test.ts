/**
 * Property-based tests for ranking and fusion mathematics (fast-check).
 *
 * The scenarios mirror the portfolio's testing standard:
 * - RRF fusion: determinism, score formula, list-order invariance and
 *   weight handling.
 * - BM25 ordering: monotonicity in term frequency, non-matching documents
 *   never outrank matching ones, deterministic output.
 * - Hybrid engine: the same query always produces the same result set.
 */
import { describe, expect, it } from 'vitest'
import * as fc from 'fast-check'

import {
  BM25Index,
  HashingEmbedder,
  HybridEngine,
  reciprocalRankFusion,
  type Document,
  type ScoredDoc,
} from '../../src/index.js'

/** Deterministic comparison order for fused rankings (score desc, id asc). */
function canonical(list: ScoredDoc[]): ScoredDoc[] {
  return [...list].sort((a, b) => b.score - a.score || (a.docId < b.docId ? -1 : 1))
}

/** Distinct document ids like a, b, … z, aa, ab … */
function docId(n: number): string {
  let id = ''
  let rest = n
  do {
    id = String.fromCharCode(97 + (rest % 26)) + id
    rest = Math.floor(rest / 26) - 1
  } while (rest >= 0)
  return id
}

/** Arbitrary word sequences over a small retrieval vocabulary. */
const vocabulary = fc
  .array(fc.constantFrom('vector', 'hybrid', 'search', 'keyword'), {
    minLength: 1,
    maxLength: 10,
  })
  .map((words) => words.join(' ').trim())

describe('property: reciprocal rank fusion', () => {
  it('matches the RRF score formula 1/(k + rank) per weighted list', () => {
    fc.assert(
      fc.property(
        fc.record({
          lists: fc.array(
            fc.array(fc.integer({ min: 0, max: 300 }), { minLength: 1, maxLength: 6 }),
            { minLength: 1, maxLength: 4 }
          ),
          k: fc.integer({ min: 0, max: 100 }),
        }),
        ({ lists, k }) => {
          const rankings: ScoredDoc[][] = lists.map((ids) =>
            [...new Set(ids)].map((id, rank) => ({ docId: docId(id), score: 1 - rank * 0.01 }))
          )
          const fused = canonical(reciprocalRankFusion(rankings, { k }))
          const expected = new Map<string, number>()
          rankings.forEach((ranking) => {
            ranking.forEach((doc, rank) => {
              const contribution = 1 / (k + rank + 1)
              expected.set(doc.docId, (expected.get(doc.docId) ?? 0) + contribution)
            })
          })
          // every expected doc appears with the expected score (within fp tolerance)
          expect(fused.map((d) => d.docId).sort()).toEqual([...expected.keys()].sort())
          for (const doc of fused) {
            expect(doc.score).toBeCloseTo(expected.get(doc.docId) as number, 9)
          }
          // scores are non-increasing in the canonical order
          for (let i = 1; i < fused.length; i++) {
            expect(fused[i - 1]?.score).toBeGreaterThanOrEqual(fused[i]?.score as number)
          }
          return true
        }
      ),
      { numRuns: 120 }
    )
  })

  it('is invariant under permuting the order of equally weighted lists', () => {
    fc.assert(
      fc.property(
        fc.record({
          seed: fc.integer({ min: 1, max: 2 ** 30 }),
          count: fc.integer({ min: 2, max: 5 }),
        }),
        ({ seed, count }) => {
          const rng = mulberry(seed)
          const lists: ScoredDoc[][] = Array.from({ length: count }, () =>
            Array.from({ length: 4 }, () => ({
              docId: docId(Math.floor(rng() * 60)),
              score: 1,
            }))
          )
          const direct = canonical(reciprocalRankFusion(lists))
          const permuted = canonical(reciprocalRankFusion([...lists].reverse()))
          expect(permuted.map((d) => d.docId + ':' + d.score.toFixed(6))).toEqual(
            direct.map((d) => d.docId + ':' + d.score.toFixed(6))
          )
          return true
        }
      ),
      { numRuns: 80 }
    )
  })

  it('rejects malformed weights and k instead of guessing', () => {
    expect(() => reciprocalRankFusion([], { k: -1 })).toThrow(RangeError)
    expect(() => reciprocalRankFusion([[{ docId: 'a', score: 1 }]], { weights: [] })).toThrow(
      RangeError
    )
  })
})

describe('property: BM25 ordering', () => {
  it('ranks documents with more query-term occurrences no lower', () => {
    fc.assert(
      fc.property(
        fc.record({
          term: fc
            .array(fc.constantFrom('a', 'b', 'c', 'd'), { minLength: 3, maxLength: 6 })
            .map((chars) => chars.join('')),
          extra: fc.integer({ min: 0, max: 3 }),
          noise: fc.string({ minLength: 0, maxLength: 8 }),
        }),
        ({ term, extra, noise }) => {
          const index = new BM25Index()
          index.add([
            { id: 'dense', text: `${term} `.repeat(5 + extra) + noise },
            { id: 'sparse', text: `${term} ${noise}` },
            { id: 'none', text: `unrelated ${noise}` },
          ])
          const hits = index.search(term, 3)
          const dense = hits.find((h) => h.docId === 'dense')
          const sparse = hits.find((h) => h.docId === 'sparse')
          const positions = (id: string) => hits.findIndex((h) => h.docId === id)
          if (dense !== undefined && sparse !== undefined) {
            expect(positions('dense')).toBeLessThanOrEqual(positions('sparse'))
          }
          // a document without the term never matches at all
          expect(positions('none')).toBe(-1)
          return true
        }
      ),
      { numRuns: 80 }
    )
  })

  it('search is deterministic for identical index and query', () => {
    fc.assert(
      fc.property(
        fc.record({
          docs: fc.array(
            fc.record({
              id: fc.integer({ min: 0, max: 99 }).map(docId),
              text: fc.string({ minLength: 1, maxLength: 40 }),
            }),
            { minLength: 1, maxLength: 10 }
          ),
          query: fc.string({ minLength: 1, maxLength: 12 }),
        }),
        ({ docs, query }) => {
          const unique = new Map(docs.map((d) => [d.id, d.text as string]))
          const corpus: Document[] = [...unique].map(([id, text]) => ({ id, text }))
          const first = new BM25Index()
          first.add(corpus)
          const second = new BM25Index()
          second.add(corpus)
          const a = JSON.stringify(first.search(query, 10))
          const b = JSON.stringify(second.search(query, 10))
          expect(a).toBe(b)
          expect(a).toBe(JSON.stringify(first.search(query, 10)))
          return true
        }
      ),
      { numRuns: 120 }
    )
  })
})

describe('property: hybrid engine determinism', () => {
  it('the same query against the same corpus returns identical hits', async () => {
    await fc.assert(
      fc.asyncProperty(
        fc.record({
          docs: fc.array(
            fc.record({
              id: fc.integer({ min: 0, max: 40 }).map(docId),
              text: vocabulary,
            }),
            { minLength: 1, maxLength: 8 }
          ),
          query: vocabulary,
        }),
        async ({ docs, query }) => {
          const unique = new Map(docs.map((d) => [d.id, d.text]))
          const corpus = [...unique].map(([id, text]) => ({ id, text }))
          const engine = new HybridEngine({ embed: new HashingEmbedder({ dims: 64 }) })
          await engine.upsert(corpus)
          const first = await engine.search(query.trim(), { k: 5 })
          const second = await engine.search(query.trim(), { k: 5 })
          expect(JSON.stringify(second)).toBe(JSON.stringify(first))
          // every hit carries the documented SearchHit fields
          for (const hit of first) {
            expect(typeof hit.id).toBe('string')
            expect(typeof hit.score).toBe('number')
            expect(typeof hit.text).toBe('string')
            expect(Array.isArray(hit.sources)).toBe(true)
          }
          return true
        }
      ),
      { numRuns: 60 }
    )
  })
})

/** Local seeded RNG (matches the deterministic-rng philosophy of the suite). */
function mulberry(seed: number): () => number {
  let a = seed >>> 0
  return () => {
    a = (a + 0x6d2b79f5) >>> 0
    let t = a
    t = Math.imul(t ^ (t >>> 15), t | 1)
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61)
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296
  }
}
