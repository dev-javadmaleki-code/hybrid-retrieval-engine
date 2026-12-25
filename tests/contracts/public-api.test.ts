/**
 * Contract tests: the public API surface of the package. These tests fail
 * whenever an exported symbol is removed, renamed or changes its runtime
 * kind — the guarantees downstream users build against.
 */
import { describe, expect, it } from 'vitest'
import * as hybrid from '../../src/index.js'
import {
  BM25Index,
  HashingEmbedder,
  HybridEngine,
  InMemoryStore,
  reciprocalRankFusion,
  tokenize,
  type ScoredDoc,
} from '../../src/index.js'

describe('public API surface', () => {
  it('exports the documented classes and functions', () => {
    expect(typeof HybridEngine).toBe('function')
    expect(typeof BM25Index).toBe('function')
    expect(typeof HashingEmbedder).toBe('function')
    expect(typeof InMemoryStore).toBe('function')
    expect(typeof reciprocalRankFusion).toBe('function')
    expect(typeof tokenize).toBe('function')
    expect(typeof hybrid.bigrams).toBe('function')
    expect(typeof hybrid.removeStopwords).toBe('function')
    expect(typeof hybrid.cosine).toBe('function')
    expect(typeof hybrid.topK).toBe('function')
  })

  it('RRF validates its inputs instead of guessing', () => {
    expect(() => reciprocalRankFusion([], { k: -1 })).toThrow(RangeError)
    expect(() => reciprocalRankFusion([[{ docId: 'a', score: 1 }]], { weights: [] })).toThrow(
      RangeError
    )
    expect(reciprocalRankFusion([])).toEqual([])
  })

  it('RRF fused rankings are sorted by score with the documented fields', () => {
    const fused: ScoredDoc[] = reciprocalRankFusion([
      [
        { docId: 'a', score: 0.9 },
        { docId: 'b', score: 0.8 },
      ],
      [
        { docId: 'b', score: 0.7 },
        { docId: 'c', score: 0.6 },
      ],
    ])
    for (const doc of fused) {
      expect(typeof doc.docId).toBe('string')
      expect(typeof doc.score).toBe('number')
    }
    for (let i = 1; i < fused.length; i++) {
      expect(fused[i - 1]?.score).toBeGreaterThanOrEqual(fused[i]?.score as number)
    }
    // doc b appears in both lists and must outrank the single-list docs
    expect(fused[0]?.docId).toBe('b')
  })

  it('BM25Index treats re-added ids as upserts', () => {
    const index = new BM25Index()
    index.add([{ id: 'a', text: 'sqlite storage' }])
    index.add([{ id: 'a', text: 'completely different words' }])
    expect(index.search('sqlite', 10)).toEqual([])
    expect(index.search('different', 10)).toHaveLength(1)
    expect(index.search('anything', 10)).toEqual([])
  })

  it('BM25 search never returns more than the requested limit', () => {
    const index = new BM25Index()
    index.add([
      { id: 'a', text: 'sqlite storage' },
      { id: 'b', text: 'sqlite index' },
      { id: 'c', text: 'sqlite cache' },
    ])
    expect(index.search('sqlite', 2)).toHaveLength(2)
  })

  it('tokenize returns normalized tokens with positions', () => {
    const tokens = tokenize('SQLite Storage')
    expect(tokens.length).toBeGreaterThan(0)
    tokens.forEach((token, position) => {
      expect(typeof token.raw).toBe('string')
      expect(typeof token.term).toBe('string')
      expect(token.term).toBe(token.term.toLowerCase())
      expect(token.position).toBe(position)
    })
  })

  it('HashingEmbedder is deterministic and dimension-checked', async () => {
    const embedder = new HashingEmbedder({ dims: 32 })
    const [a, b] = await embedder.embed(['hello world', 'hello world'])
    expect(a).toEqual(b)
    expect(a).toHaveLength(32)
    await expect(embedder.embed([])).resolves.toEqual([])
  })

  it('HybridEngine.search returns SearchHit objects with the documented shape', async () => {
    const engine = new HybridEngine({ embed: new HashingEmbedder({ dims: 64 }) })
    await engine.upsert([{ id: 'doc-1', text: 'hybrid search combines keyword and vector' }])
    const hits = await engine.search('hybrid search', { k: 3 })
    for (const hit of hits) {
      expect(typeof hit.id).toBe('string')
      expect(typeof hit.score).toBe('number')
      expect(typeof hit.text).toBe('string')
      expect(typeof hit.snippet).toBe('string')
      expect(Array.isArray(hit.sources)).toBe(true)
    }
  })
})
