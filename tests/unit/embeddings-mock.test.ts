import { describe, expect, it } from 'vitest'

import { cosineSimilarity } from '../../src/core/vector.js'
import { createMockEmbeddingProvider, fnv1a32 } from '../../src/adapters/embeddings-mock.js'

describe('cosineSimilarity', () => {
  it('returns 1 for identical directions', () => {
    const a = Float32Array.from([1, 0, 0])
    expect(cosineSimilarity(a, a)).toBeCloseTo(1, 12)
  })

  it('returns 0 for orthogonal vectors', () => {
    const a = Float32Array.from([1, 0])
    const b = Float32Array.from([0, 1])
    expect(cosineSimilarity(a, b)).toBeCloseTo(0, 12)
  })

  it('returns -1 for opposite vectors', () => {
    const a = Float32Array.from([1, 2, 3])
    const b = Float32Array.from([-1, -2, -3])
    expect(cosineSimilarity(a, b)).toBeCloseTo(-1, 12)
  })

  it('is scale invariant', () => {
    const a = Float32Array.from([1, 1, 1])
    const b = Float32Array.from([2, 2, 2])
    expect(cosineSimilarity(a, b)).toBeCloseTo(1, 12)
  })

  it('returns 0 for zero vectors', () => {
    const a = Float32Array.from([0, 0, 0])
    const b = Float32Array.from([1, 2, 3])
    expect(cosineSimilarity(a, b)).toBe(0)
    expect(cosineSimilarity(b, a)).toBe(0)
  })

  it('throws on dimension mismatch', () => {
    expect(() => cosineSimilarity(Float32Array.from([1]), Float32Array.from([1, 2]))).toThrow(
      RangeError
    )
  })
})

describe('createMockEmbeddingProvider', () => {
  const provider = createMockEmbeddingProvider(64)

  it('is deterministic across calls and instances', async () => {
    const a = await provider.embed(['hybrid retrieval engine'])
    const c = createMockEmbeddingProvider(64)
    const again = await c.embed(['hybrid retrieval engine'])
    expect(Array.from(a[0] ?? [])).toEqual(Array.from(again[0] ?? []))
    const repeated = await provider.embed(['hybrid retrieval engine'])
    expect(Array.from(a[0] ?? [])).toEqual(Array.from(repeated[0] ?? []))
  })

  it('produces unit-length vectors (or zero for empty text)', async () => {
    const vectors = await provider.embed(['some words here', ''])
    const nonEmpty = vectors[0]
    expect(nonEmpty).toBeDefined()
    if (nonEmpty !== undefined) {
      let norm = 0
      for (let i = 0; i < nonEmpty.length; i++) norm += (nonEmpty[i] ?? 0) ** 2
      expect(Math.sqrt(norm)).toBeCloseTo(1, 6)
    }
    const empty = vectors[1]
    expect(empty).toBeDefined()
    if (empty !== undefined) {
      expect(empty.every((v) => v === 0)).toBe(true)
    }
  })

  it('gives overlapping texts higher similarity than disjoint texts', async () => {
    const [q, relevant, unrelated] = await provider.embed([
      'bm25 lexical ranking score',
      'bm25 lexical ranking terms',
      'sqlite storage cache layers',
    ])
    expect(q).toBeDefined()
    expect(relevant).toBeDefined()
    expect(unrelated).toBeDefined()
    if (q !== undefined && relevant !== undefined && unrelated !== undefined) {
      expect(cosineSimilarity(q, relevant)).toBeGreaterThan(cosineSimilarity(q, unrelated))
    }
  })

  it('encodes the dimension in the model id', () => {
    expect(createMockEmbeddingProvider(128).id).toBe('mock-hashing-v1-128')
    expect(provider.dim).toBe(64)
  })

  it('returns vectors in input order', async () => {
    const vectors = await provider.embed(['a', 'b', 'a'])
    expect(vectors.length).toBe(3)
    expect(vectors[0]).toEqual(vectors[2])
  })

  it('rejects invalid dimensions', () => {
    expect(() => createMockEmbeddingProvider(0)).toThrow(RangeError)
    expect(() => createMockEmbeddingProvider(1.5)).toThrow(RangeError)
  })
})

describe('fnv1a32', () => {
  it('produces stable 32-bit hashes', () => {
    expect(fnv1a32('')).toBe(0x811c9dc5)
    expect(fnv1a32('retrieval')).toBe(fnv1a32('retrieval'))
    expect(fnv1a32('a')).not.toBe(fnv1a32('b'))
    expect(Number.isInteger(fnv1a32('anything'))).toBe(true)
    expect(fnv1a32('anything')).toBeLessThan(2 ** 32)
  })
})
