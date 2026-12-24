import { describe, expect, it } from 'vitest'

import {
  bm25Score,
  bm25TermScore,
  DEFAULT_BM25,
  inverseDocumentFrequency,
  resolveBm25Config,
} from '../../src/core/bm25.js'

describe('resolveBm25Config', () => {
  it('applies Okapi defaults for missing fields', () => {
    expect(resolveBm25Config(undefined)).toEqual(DEFAULT_BM25)
    expect(resolveBm25Config({})).toEqual({ k1: 1.2, b: 0.75 })
  })

  it('accepts explicit valid parameters', () => {
    expect(resolveBm25Config({ k1: 2, b: 0.3 })).toEqual({ k1: 2, b: 0.3 })
    expect(resolveBm25Config({ k1: 0, b: 0 })).toEqual({ k1: 0, b: 0 })
  })

  it('rejects out-of-range k1', () => {
    expect(() => resolveBm25Config({ k1: -0.1 })).toThrow(RangeError)
    expect(() => resolveBm25Config({ k1: Number.NaN })).toThrow(RangeError)
    expect(() => resolveBm25Config({ k1: Number.POSITIVE_INFINITY })).toThrow(RangeError)
  })

  it('rejects out-of-range b', () => {
    expect(() => resolveBm25Config({ b: -0.1 })).toThrow(RangeError)
    expect(() => resolveBm25Config({ b: 1.1 })).toThrow(RangeError)
    expect(() => resolveBm25Config({ b: Number.NaN })).toThrow(RangeError)
  })
})

/** Full Bm25Stats for idf calls (idf only reads the corpus counts). */
const idfStats = (documentCount: number, documentFrequency: number) => ({
  documentCount,
  documentFrequency,
  documentLength: 0,
  averageDocumentLength: 0,
})

describe('inverseDocumentFrequency', () => {
  it('matches the Lucene/ATIRE idf variant (hand-calculated)', () => {
    // idf = ln(1 + (N - df + 0.5) / (df + 0.5))
    expect(inverseDocumentFrequency(idfStats(10, 1))).toBeCloseTo(1.992430164690206, 12)
    expect(inverseDocumentFrequency(idfStats(10, 5))).toBeCloseTo(0.6931471805599453, 12)
    // Present in every document: still strictly positive (never inverts).
    expect(inverseDocumentFrequency(idfStats(10, 10))).toBeCloseTo(0.04652001563489291, 12)
  })

  it('returns 0 for empty collections and unseen terms', () => {
    expect(inverseDocumentFrequency(idfStats(0, 1))).toBe(0)
    expect(inverseDocumentFrequency(idfStats(10, 0))).toBe(0)
  })
})

describe('bm25TermScore', () => {
  it('matches the Okapi formula (hand-calculated)', () => {
    // tf=2, dl=100, avgdl=100, N=10, df=1, k1=1.2, b=0.75:
    // idf * (2 * 2.2) / (2 + 1.2 * (1 - 0.75 + 0.75)) = idf * 1.375
    expect(
      bm25TermScore(
        2,
        {
          documentCount: 10,
          documentFrequency: 1,
          documentLength: 100,
          averageDocumentLength: 100,
        },
        DEFAULT_BM25
      )
    ).toBeCloseTo(2.7395914764490334, 12)
  })

  it('returns 0 for absent terms', () => {
    expect(
      bm25TermScore(
        0,
        {
          documentCount: 10,
          documentFrequency: 1,
          documentLength: 100,
          averageDocumentLength: 100,
        },
        DEFAULT_BM25
      )
    ).toBe(0)
  })
})

describe('bm25Score', () => {
  it('sums per-term contributions and skips unseen terms (hand-calculated)', () => {
    // Document {apple: 3}, dl=120, avgdl=100, N=10, df(apple)=1:
    // one "apple" term → 3.0022920289852424; doubled → 6.004584057970485.
    const stats = { documentLength: 120, averageDocumentLength: 100 }
    const tf = new Map([['apple', 3]])
    const idfApple = inverseDocumentFrequency({
      documentCount: 10,
      documentFrequency: 1,
      documentLength: 120,
      averageDocumentLength: 100,
    })
    const single = bm25Score(tf, [{ term: 'apple', idf: idfApple }], stats, DEFAULT_BM25)
    expect(single).toBeCloseTo(3.0022920289852424, 12)
    const doubled = bm25Score(
      tf,
      [
        { term: 'apple', idf: idfApple },
        { term: 'apple', idf: idfApple },
      ],
      stats,
      DEFAULT_BM25
    )
    expect(doubled).toBeCloseTo(6.004584057970485, 12)
    const withUnseen = bm25Score(
      tf,
      [
        { term: 'apple', idf: idfApple },
        { term: 'pear', idf: idfApple },
      ],
      stats,
      DEFAULT_BM25
    )
    expect(withUnseen).toBeCloseTo(single, 12)
  })
})
