import { describe, expect, it } from 'vitest'
import { BM25Index } from '../../src/index.js'
import type { Document } from '../../src/index.js'

const doc = (id: string, text: string): Document => ({ id, text })

describe('BM25Index — ranking behavior', () => {
  it('ranks a relevant document above an irrelevant one', () => {
    const index = new BM25Index()
    index.add([
      doc('irrelevant', 'the quick brown fox jumps over the lazy dog'),
      doc('relevant', 'sqlite storage engine for local first applications'),
      doc('other', 'machine learning models require careful evaluation'),
    ])
    const hits = index.search('sqlite storage', 3)
    expect(hits[0]?.docId).toBe('relevant')
    expect(hits.map((hit) => hit.docId)).not.toContain('irrelevant')
  })

  it('rewards term frequency (saturation permitting)', () => {
    const index = new BM25Index()
    index.add([doc('once', 'alpha beta'), doc('thrice', 'alpha alpha')])
    const hits = index.search('alpha', 2)
    expect(hits[0]?.docId).toBe('thrice')
    expect(hits[1]?.docId).toBe('once')
  })

  it('prefers shorter documents at equal term frequency (length normalization)', () => {
    const index = new BM25Index()
    index.add([
      doc('long', 'alpha ' + 'padding filler words here '.repeat(6)),
      doc('short', 'alpha beta'),
    ])
    const hits = index.search('alpha', 2)
    expect(hits[0]?.docId).toBe('short')
  })

  it('matches hand-computed Okapi BM25 scores', () => {
    // Corpus: d1 = "alpha beta" (dl 2), d2 = "alpha" (dl 1); N = 2, avgdl = 1.5.
    // Query "alpha": df = 2, idf = ln(1 + (2 - 2 + 0.5) / (2 + 0.5)) = ln(1.2).
    // k1 = 1.2, b = 0.75.
    // d2: tf-part = (1 * 2.2) / (1 + 1.2 * (0.25 + 0.75 * 1/1.5)) = 2.2 / 1.9.
    // d1: tf-part = 2.2 / (1 + 1.2 * (0.25 + 0.75 * 2/1.5)) = 2.2 / 2.5.
    const index = new BM25Index()
    index.add([doc('d1', 'alpha beta'), doc('d2', 'alpha')])
    const hits = index.search('alpha', 2)
    const idf = Math.log(1.2)
    expect(hits.find((hit) => hit.docId === 'd2')?.score).toBeCloseTo((idf * 2.2) / 1.9, 6)
    expect(hits.find((hit) => hit.docId === 'd1')?.score).toBeCloseTo((idf * 2.2) / 2.5, 6)
  })

  it('gives rare terms more weight than common terms (idf)', () => {
    const index = new BM25Index()
    index.add([doc('a', 'zebra unicorn'), doc('b', 'zebra horse'), doc('c', 'zebra donkey')])
    const unicorn = index.search('unicorn', 1)
    const zebra = index.search('zebra', 3)
    // "unicorn" has df = 1 while "zebra" has df = 3, so the same document
    // scores higher for the rarer term.
    const docAScoreForUnicorn = unicorn.find((hit) => hit.docId === 'a')?.score
    const docAScoreForZebra = zebra.find((hit) => hit.docId === 'a')?.score
    expect(docAScoreForUnicorn!).toBeGreaterThan(docAScoreForZebra!)
  })

  it('never returns documents that match no query term', () => {
    const index = new BM25Index()
    index.add([doc('a', 'sqlite storage'), doc('b', 'garden roses')])
    expect(index.search('gardening', 5)).toEqual([])
  })

  it('breaks score ties deterministically by docId', () => {
    const index = new BM25Index()
    index.add([doc('zeta', 'alpha'), doc('beta', 'alpha'), doc('alpha', 'alpha')])
    const hits = index.search('alpha', 3)
    expect(hits.map((hit) => hit.docId)).toEqual(['alpha', 'beta', 'zeta'])
  })
})

describe('BM25Index — index maintenance', () => {
  it('returns no hits for an empty index', () => {
    const index = new BM25Index()
    expect(index.search('anything', 5)).toEqual([])
    expect(index.size).toBe(0)
  })

  it('excludes documents after remove()', () => {
    const index = new BM25Index()
    index.add([doc('keep', 'alpha beta'), doc('drop', 'alpha gamma')])
    index.remove('drop')
    const hits = index.search('alpha', 5)
    expect(hits.map((hit) => hit.docId)).toEqual(['keep'])
    expect(index.size).toBe(1)
  })

  it('treats remove() of an unknown id as a no-op', () => {
    const index = new BM25Index()
    index.add([doc('a', 'alpha')])
    index.remove('nope')
    expect(index.size).toBe(1)
    expect(index.search('alpha', 5)).toHaveLength(1)
  })

  it('updates document statistics when a document is removed', () => {
    const index = new BM25Index()
    index.add([doc('a', 'alpha alpha alpha'), doc('b', 'alpha beta')])
    index.remove('a')
    // "b" is now the only document; avgdl is recomputed from the survivors.
    const hits = index.search('alpha', 2)
    expect(hits).toHaveLength(1)
    expect(hits[0]?.docId).toBe('b')
  })

  it('replaces a document when re-added with the same id', () => {
    const index = new BM25Index()
    index.add([doc('a', 'sqlite storage')])
    index.add([doc('a', 'garden roses')])
    expect(index.size).toBe(1)
    expect(index.search('sqlite', 5)).toEqual([])
    expect(index.search('garden', 5)[0]?.docId).toBe('a')
  })

  it('respects the limit argument', () => {
    const index = new BM25Index()
    index.add([doc('a', 'alpha'), doc('b', 'alpha'), doc('c', 'alpha')])
    expect(index.search('alpha', 2)).toHaveLength(2)
  })

  it('returns nothing for queries made only of stopwords', () => {
    const index = new BM25Index()
    index.add([doc('a', 'the quick brown fox')])
    expect(index.search('the of and', 5)).toEqual([])
  })

  it('indexes stopwords when removeStopwords is disabled', () => {
    const index = new BM25Index({ removeStopwords: false })
    index.add([doc('a', 'the quick brown fox'), doc('b', 'quick foxes')])
    const hits = index.search('the', 5)
    expect(hits.map((hit) => hit.docId)).toEqual(['a'])
  })

  it('rejects invalid constructor parameters', () => {
    expect(() => new BM25Index({ k1: -1 })).toThrow(RangeError)
    expect(() => new BM25Index({ k1: Number.NaN })).toThrow(RangeError)
    expect(() => new BM25Index({ b: 1.5 })).toThrow(RangeError)
    expect(() => new BM25Index({ b: -0.1 })).toThrow(RangeError)
  })

  it('accepts custom k1 and b values', () => {
    const index = new BM25Index({ k1: 0, b: 0 })
    index.add([doc('a', 'alpha beta'), doc('b', 'alpha')])
    const hits = index.search('alpha', 2)
    // With k1 = 0 every matching document scores exactly idf, so the
    // tie-break (docId) decides the order.
    expect(hits.map((hit) => hit.docId)).toEqual(['a', 'b'])
    expect(hits[0]?.score).toBeCloseTo(hits[1]?.score ?? 0, 12)
  })
})
