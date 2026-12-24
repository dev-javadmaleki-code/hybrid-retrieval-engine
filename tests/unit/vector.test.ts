import { describe, expect, it } from 'vitest'
import * as fc from 'fast-check'
import { HashingEmbedder, cosine, topK } from '../../src/index.js'

describe('cosine', () => {
  it('returns 1 for identical vectors', () => {
    expect(cosine([1, 2, 3], [1, 2, 3])).toBeCloseTo(1, 12)
  })

  it('returns 0 for orthogonal vectors', () => {
    expect(cosine([1, 0], [0, 1])).toBeCloseTo(0, 12)
  })

  it('returns -1 for opposite vectors', () => {
    expect(cosine([1, 0], [-1, 0])).toBeCloseTo(-1, 12)
  })

  it('returns 1 for positively collinear vectors', () => {
    expect(cosine([1, 2], [2, 4])).toBeCloseTo(1, 12)
  })

  it('returns 0 when either vector is all zeros', () => {
    expect(cosine([0, 0], [1, 2])).toBe(0)
    expect(cosine([1, 2], [0, 0])).toBe(0)
  })

  it('computes a known value by hand', () => {
    // dot = 1*3 + 2*4 = 11, |a| = sqrt(5), |b| = 5
    expect(cosine([1, 2], [3, 4])).toBeCloseTo(11 / (Math.sqrt(5) * 5), 12)
  })

  it('throws on length mismatch', () => {
    expect(() => cosine([1, 2], [1, 2, 3])).toThrow(RangeError)
  })
})

describe('HashingEmbedder', () => {
  it('is deterministic across calls and instances', async () => {
    const first = new HashingEmbedder()
    const second = new HashingEmbedder()
    const a = await first.embed(['sqlite storage engine'])
    const b = await second.embed(['sqlite storage engine'])
    expect(a).toEqual(b)
    expect(await first.embed(['sqlite storage engine'])).toEqual(a)
  })

  it('embeds the same text to the same vector in one batch', async () => {
    const embedder = new HashingEmbedder()
    const [a, b] = await embedder.embed(['hybrid retrieval', 'hybrid retrieval'])
    expect(a).toEqual(b)
  })

  it('produces different vectors for different texts', async () => {
    const embedder = new HashingEmbedder()
    const [a, b] = await embedder.embed(['sqlite storage engine', 'gardening tips for spring'])
    expect(a).not.toEqual(b)
  })

  it('L2-normalizes non-empty vectors', async () => {
    const embedder = new HashingEmbedder()
    const vectors = await embedder.embed([
      'sqlite storage engine',
      'the quick brown fox jumps over the lazy dog',
      '人工智能检索引擎',
    ])
    for (const vector of vectors) {
      expect(vector).toBeDefined()
      const norm = Math.sqrt((vector ?? []).reduce((sum, x) => sum + x * x, 0))
      expect(norm).toBeCloseTo(1, 9)
    }
  })

  it('returns the zero vector for empty or blank text', async () => {
    const embedder = new HashingEmbedder()
    const [empty, blank, punct] = await embedder.embed(['', '   ', '!!!'])
    for (const vector of [empty, blank, punct]) {
      expect((vector ?? []).every((x) => x === 0)).toBe(true)
    }
    const tiny = new HashingEmbedder({ dims: 2 })
    const [zero] = await tiny.embed([''])
    expect(cosine(zero ?? [0, 0], [1, 2])).toBe(0)
  })

  it('preserves order and count for batches, including empty batches', async () => {
    const embedder = new HashingEmbedder()
    expect(await embedder.embed([])).toEqual([])
    const vectors = await embedder.embed(['a', 'b', 'c'])
    expect(vectors).toHaveLength(3)
  })

  it('honors the dims option', async () => {
    const embedder = new HashingEmbedder({ dims: 8 })
    const [vector] = await embedder.embed(['anything at all'])
    expect(vector).toHaveLength(8)
  })

  it('rejects invalid dims', () => {
    expect(() => new HashingEmbedder({ dims: 0 })).toThrow(RangeError)
    expect(() => new HashingEmbedder({ dims: -4 })).toThrow(RangeError)
    expect(() => new HashingEmbedder({ dims: 7.5 })).toThrow(RangeError)
  })

  it('changes vectors when bigrams are disabled', async () => {
    const withBigrams = new HashingEmbedder({ useBigrams: true })
    const withoutBigrams = new HashingEmbedder({ useBigrams: false })
    const [a] = await withBigrams.embed(['hybrid retrieval engine'])
    const [b] = await withoutBigrams.embed(['hybrid retrieval engine'])
    expect(a).not.toEqual(b)
  })

  it('gives related texts higher cosine than unrelated texts', async () => {
    const embedder = new HashingEmbedder()
    const [query, related, unrelated] = await embedder.embed([
      'sqlite storage engine',
      'sqlite engine storage notes',
      'companion planting for gardens',
    ])
    expect(cosine(query!, related!)).toBeGreaterThan(cosine(query!, unrelated!))
  })

  it('property: deterministic, unit-norm or zero, and dims-respecting', () => {
    const asciiText = fc
      .string({ minLength: 0, maxLength: 60 })
      .filter((s) => /^[\x20-\x7e]*$/.test(s))
    return fc.assert(
      fc.asyncProperty(asciiText, fc.integer({ min: 2, max: 64 }), async (text, dims) => {
        const embedder = new HashingEmbedder({ dims })
        const [a, b] = await embedder.embed([text, text])
        expect(a).toEqual(b)
        expect(a).toHaveLength(dims)
        const norm = Math.sqrt(a!.reduce((sum, x) => sum + x * x, 0))
        expect(norm).toBeCloseTo(text.trim().length === 0 || a!.every((x) => x === 0) ? 0 : 1, 9)
      })
    )
  })
})

describe('topK', () => {
  const vectors = new Map<string, number[]>([
    ['a', [1, 0]],
    ['b', [0, 1]],
    ['c', [-1, 0]],
  ])

  it('ranks by cosine similarity to the query', () => {
    const hits = topK(vectors, [1, 0], 3)
    expect(hits.map((hit) => hit.docId)).toEqual(['a', 'b', 'c'])
    expect(hits[0]?.score).toBeCloseTo(1, 12)
    expect(hits[1]?.score).toBeCloseTo(0, 12)
    expect(hits[2]?.score).toBeCloseTo(-1, 12)
  })

  it('respects k', () => {
    expect(topK(vectors, [1, 0], 2)).toHaveLength(2)
  })

  it('returns everything when k exceeds the map size', () => {
    expect(topK(vectors, [1, 0], 10)).toHaveLength(3)
  })

  it('returns an empty array for k <= 0', () => {
    expect(topK(vectors, [1, 0], 0)).toEqual([])
    expect(topK(vectors, [1, 0], -3)).toEqual([])
  })

  it('returns an empty array for an empty map', () => {
    expect(topK(new Map(), [1, 0], 5)).toEqual([])
  })

  it('breaks ties deterministically by docId', () => {
    const tied = new Map<string, number[]>([
      ['z', [1, 0]],
      ['m', [1, 0]],
      ['a', [1, 0]],
    ])
    expect(topK(tied, [1, 0], 3).map((hit) => hit.docId)).toEqual(['a', 'm', 'z'])
  })
})
