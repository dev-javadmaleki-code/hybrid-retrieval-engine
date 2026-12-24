import { describe, expect, it } from 'vitest'
import { HybridEngine, InMemoryStore } from '../../src/index.js'
import type { Document, EmbeddingFunction, SearchHit } from '../../src/index.js'
import { CORPUS, HYBRID_QUERY, KEYWORD_DOC, SEMANTIC_DOC } from '../fixtures/corpus.js'

const ids = (hits: SearchHit[]): string[] => hits.map((hit) => hit.id)

/** Deterministic toy embedder: character buckets instead of semantics. */
class BucketEmbedder implements EmbeddingFunction {
  async embed(texts: string[]): Promise<number[][]> {
    return texts.map((text) => {
      const vector = [0, 0, 0, 0]
      for (const char of text) {
        if (char >= 'a' && char <= 'd') vector[0]! += 1
        else if (char >= 'e' && char <= 'h') vector[1]! += 1
        else if (char >= 'i' && char <= 'p') vector[2]! += 1
        else if (char.trim().length > 0) vector[3]! += 1
      }
      return vector
    })
  }
}

async function seededEngine(): Promise<HybridEngine> {
  const engine = new HybridEngine()
  await engine.upsert(CORPUS)
  return engine
}

describe('HybridEngine — hybrid beats each single stage (designed fixture)', () => {
  it('surfaces the exact-keyword doc and the related doc together in the top 2', async () => {
    const engine = await seededEngine()
    const hits = await engine.search(HYBRID_QUERY, { k: 3 })
    expect(ids(hits).slice(0, 2).sort()).toEqual([KEYWORD_DOC, SEMANTIC_DOC].sort())
    // Both targets were surfaced by both stages.
    for (const target of [KEYWORD_DOC, SEMANTIC_DOC]) {
      expect(hits.find((hit) => hit.id === target)?.sources).toEqual(['bm25', 'vector'])
    }
  })

  it('pure BM25 buries the related doc behind the sqlite docs', async () => {
    const engine = await seededEngine()
    const hits = await engine.search(HYBRID_QUERY, { mode: 'bm25', k: 10 })
    expect(hits[0]?.id).toBe(KEYWORD_DOC)
    expect(ids(hits).indexOf(SEMANTIC_DOC)).toBeGreaterThanOrEqual(2)
  })

  it('pure vector search buries the keyword doc behind common-term docs', async () => {
    const engine = await seededEngine()
    const hits = await engine.search(HYBRID_QUERY, { mode: 'vector', k: 10 })
    expect(hits[0]?.id).toBe(SEMANTIC_DOC)
    expect(ids(hits).indexOf(KEYWORD_DOC)).toBeGreaterThan(2)
  })

  it('improves the rank of both target documents over either single stage', async () => {
    const engine = await seededEngine()
    const hybridIds = ids(await engine.search(HYBRID_QUERY, { k: 10 }))
    const bm25Ids = ids(await engine.search(HYBRID_QUERY, { mode: 'bm25', k: 10 }))
    const vectorIds = ids(await engine.search(HYBRID_QUERY, { mode: 'vector', k: 10 }))

    expect(hybridIds.indexOf(SEMANTIC_DOC)).toBeLessThan(bm25Ids.indexOf(SEMANTIC_DOC))
    expect(hybridIds.indexOf(KEYWORD_DOC)).toBeLessThan(vectorIds.indexOf(KEYWORD_DOC))
    expect(hybridIds.indexOf(SEMANTIC_DOC)).toBe(0)
  })

  it('weights [1, 0] degenerate to the BM25 ordering, [0, 1] to the vector ordering', async () => {
    const bm25Heavy = new HybridEngine({ weights: [1, 0] })
    await bm25Heavy.upsert(CORPUS)
    const vectorHeavy = new HybridEngine({ weights: [0, 1] })
    await vectorHeavy.upsert(CORPUS)
    const single = await seededEngine()

    const bm25Only = ids(await single.search(HYBRID_QUERY, { mode: 'bm25', k: 10 }))
    const vectorOnly = ids(await single.search(HYBRID_QUERY, { mode: 'vector', k: 10 }))
    expect(ids(await bm25Heavy.search(HYBRID_QUERY, { k: 10 }))).toEqual(bm25Only)
    expect(ids(await vectorHeavy.search(HYBRID_QUERY, { k: 10 }))).toEqual(vectorOnly)
  })
})

describe('HybridEngine — modes and options', () => {
  it('labels sources per mode', async () => {
    const engine = await seededEngine()
    const bm25Hits = await engine.search(HYBRID_QUERY, { mode: 'bm25', k: 2 })
    const vectorHits = await engine.search(HYBRID_QUERY, { mode: 'vector', k: 2 })
    for (const hit of bm25Hits) expect(hit.sources).toEqual(['bm25'])
    for (const hit of vectorHits) expect(hit.sources).toEqual(['vector'])
  })

  it('raw scores differ across modes and are not comparable', async () => {
    const engine = await seededEngine()
    const bm25Score = (await engine.search(HYBRID_QUERY, { mode: 'bm25', k: 1 }))[0]?.score
    const vectorScore = (await engine.search(HYBRID_QUERY, { mode: 'vector', k: 1 }))[0]?.score
    const hybridScore = (await engine.search(HYBRID_QUERY, { k: 1 }))[0]?.score
    expect(bm25Score!).toBeGreaterThan(1) // raw BM25 relevance
    expect(vectorScore!).toBeLessThan(1) // cosine similarity
    expect(hybridScore!).toBeLessThan(1) // sum of RRF contributions
  })

  it('respects k and returns at most k hits', async () => {
    const engine = await seededEngine()
    expect(await engine.search(HYBRID_QUERY, { k: 3 })).toHaveLength(3)
    expect(await engine.search(HYBRID_QUERY, { k: 1 })).toHaveLength(1)
  })

  it('defaults k to 10', async () => {
    const engine = await seededEngine()
    expect(await engine.search(HYBRID_QUERY)).toHaveLength(CORPUS.length)
  })

  it('rejects invalid k and candidateMultiplier', async () => {
    const engine = await seededEngine()
    await expect(engine.search(HYBRID_QUERY, { k: 0 })).rejects.toThrow(RangeError)
    await expect(engine.search(HYBRID_QUERY, { k: 1.5 })).rejects.toThrow(RangeError)
    await expect(engine.search(HYBRID_QUERY, { candidateMultiplier: 0 })).rejects.toThrow(
      RangeError
    )
  })

  it('returns [] for queries with no indexable terms', async () => {
    const engine = await seededEngine()
    expect(await engine.search('')).toEqual([])
    expect(await engine.search('   ')).toEqual([])
    expect(await engine.search('!!! ???')).toEqual([])
    expect(await engine.search('the of and', { mode: 'bm25' })).toEqual([])
  })

  it('accepts a custom candidateMultiplier without changing small-corpus results', async () => {
    const engine = await seededEngine()
    const defaultHits = ids(await engine.search(HYBRID_QUERY, { k: 5 }))
    const tightHits = ids(await engine.search(HYBRID_QUERY, { k: 5, candidateMultiplier: 1 }))
    expect(tightHits).toEqual(defaultHits)
  })

  it('accepts a custom rrfK', async () => {
    const engine = new HybridEngine({ rrfK: 1 })
    await engine.upsert(CORPUS)
    const hits = await engine.search(HYBRID_QUERY, { k: 3 })
    expect(ids(hits).slice(0, 2).sort()).toEqual([KEYWORD_DOC, SEMANTIC_DOC].sort())
  })

  it('validates constructor options', () => {
    expect(() => new HybridEngine({ rrfK: -1 })).toThrow(RangeError)
    expect(() => new HybridEngine({ weights: [1] })).toThrow(RangeError)
    expect(() => new HybridEngine({ weights: [0.5, -0.5] })).toThrow(RangeError)
    expect(() => new HybridEngine({ weights: [Number.NaN, 0.5] })).toThrow(RangeError)
  })

  it('forwards BM25 options to the lexical stage', async () => {
    const engine = new HybridEngine({ bm25: { removeStopwords: false, k1: 2, b: 0 } })
    await engine.upsert([{ id: 'a', text: 'the quick brown fox' }])
    // With stopwords indexed, a stopword-only query is now searchable.
    const hits = await engine.search('the', { mode: 'bm25', k: 5 })
    expect(ids(hits)).toEqual(['a'])
  })
})

describe('HybridEngine — filtering', () => {
  it('filters hits by a metadata predicate', async () => {
    const engine = await seededEngine()
    const hits = await engine.search(HYBRID_QUERY, {
      k: 10,
      filter: (doc) => doc.metadata?.category === 'database',
    })
    expect(hits.length).toBeGreaterThan(0)
    for (const hit of hits) expect(hit.metadata?.category).toBe('database')
  })

  it('filters do not consume k slots', async () => {
    const engine = await seededEngine()
    const hits = await engine.search(HYBRID_QUERY, {
      k: 2,
      filter: (doc) => doc.metadata?.category === 'database',
    })
    expect(hits).toHaveLength(2)
  })

  it('returns [] when the filter rejects everything', async () => {
    const engine = await seededEngine()
    const hits = await engine.search(HYBRID_QUERY, {
      k: 5,
      filter: () => false,
    })
    expect(hits).toEqual([])
  })

  it('applies the filter in single-stage modes too', async () => {
    const engine = await seededEngine()
    const hits = await engine.search(HYBRID_QUERY, {
      mode: 'vector',
      k: 10,
      filter: (doc) => doc.metadata?.category === 'search',
    })
    expect(hits.length).toBeGreaterThan(0)
    for (const hit of hits) expect(hit.metadata?.category).toBe('search')
  })
})

describe('HybridEngine — hits and snippets', () => {
  it('returns the full stored text and metadata on every hit', async () => {
    const engine = await seededEngine()
    const hits = await engine.search(HYBRID_QUERY, { k: 10 })
    const stored = new Map(CORPUS.map((doc) => [doc.id, doc]))
    for (const hit of hits) {
      expect(hit.text).toBe(stored.get(hit.id)?.text)
      expect(hit.metadata).toEqual(stored.get(hit.id)?.metadata)
    }
  })

  it('wraps query-term matches in [[ ]] inside the snippet', async () => {
    const engine = await seededEngine()
    const hits = await engine.search(HYBRID_QUERY, { k: 3 })
    for (const hit of hits) {
      expect(hit.snippet).toContain('[[')
      expect(hit.snippet).toContain(']]')
    }
    const semantic = hits.find((hit) => hit.id === SEMANTIC_DOC)
    expect(semantic?.snippet).toContain('[[hybrid]]')
    expect(semantic?.snippet).toContain('[[retrieval]]')
    expect(semantic?.snippet).toContain('[[engine]]')
  })

  it('keeps snippets to roughly a 24-token window', async () => {
    const engine = new HybridEngine()
    const text = Array.from({ length: 100 }, (_, i) => `word${i}`).join(' ')
    await engine.upsert([{ id: 'long', text }])
    const hits = await engine.search('word50', { k: 1 })
    const snippet = hits[0]?.snippet ?? ''
    expect(snippet).toContain('[[word50]]')
    expect(snippet.split(' ').length).toBeLessThanOrEqual(24)
  })

  it('uses the first window when nothing matches the query terms', async () => {
    const engine = new HybridEngine({ embed: new BucketEmbedder() })
    await engine.upsert([{ id: 'wxyz', text: 'wxyz qrs tuv' }])
    // 'w' shares character-bucket mass with the document (cosine > 0) but no
    // *term* matches, so the snippet falls back to the first window.
    const hits = await engine.search('w', { mode: 'vector', k: 1 })
    expect(hits).toHaveLength(1)
    expect(hits[0]?.snippet).toBe('wxyz qrs tuv')
  })

  it('returns an empty snippet for documents without tokens', async () => {
    const engine = new HybridEngine()
    await engine.upsert([
      { id: 'a', text: '!!!' },
      { id: 'b', text: 'sqlite engine' },
    ])
    const hits = await engine.search('sqlite', { k: 5 })
    expect(hits.map((hit) => hit.id)).toEqual(['b'])
    expect(hits[0]?.snippet).toBe('[[sqlite]] engine')
  })
})

describe('HybridEngine — upsert and store interaction', () => {
  it('replaces documents with the same id', async () => {
    const engine = new HybridEngine()
    await engine.upsert([
      { id: 'x', text: 'sqlite storage notes' },
      { id: 'y', text: 'gardening' },
    ])
    await engine.upsert([{ id: 'x', text: 'completely different topic about sailing' }])

    expect(ids(await engine.search('sqlite', { k: 5 }))).toEqual([])
    expect(ids(await engine.search('sailing', { k: 5 }))).toEqual(['x'])
    expect(await engine.search('gardening', { k: 5 })).toHaveLength(1)
    // The old text is gone from the corpus the engine exposes.
    const all = await engine.search('sailing', { k: 5 })
    expect(all[0]?.text).toBe('completely different topic about sailing')
  })

  it('keeps the corpus size stable across replacements', async () => {
    const engine = new HybridEngine()
    await engine.upsert(CORPUS)
    await engine.upsert([
      { id: CORPUS[0]!.id, text: 'rewritten sqlite document about durable storage' },
    ])
    expect(await engine.search('rewritten document', { k: 10 })).toHaveLength(1)
    // One replacement, not a duplicate: search still returns the full corpus.
    expect(await engine.search('sqlite hybrid retrieval engine storage', { k: 20 })).toHaveLength(
      CORPUS.length
    )
  })

  it('accepts an externally owned store', async () => {
    const store = new InMemoryStore()
    const engine = new HybridEngine({ store })
    await engine.upsert(CORPUS)
    // The engine persisted into the caller's store, not a private one.
    expect((await store.getAll()).map((doc) => doc.id).sort()).toEqual(
      CORPUS.map((doc) => doc.id).sort()
    )
  })

  it('skips documents deleted straight from the store without a rebuild', async () => {
    const store = new InMemoryStore()
    const engine = new HybridEngine({ store })
    await engine.upsert(CORPUS)
    await store.remove(KEYWORD_DOC)
    const hits = await engine.search(HYBRID_QUERY, { k: 10 })
    expect(ids(hits)).not.toContain(KEYWORD_DOC)
  })
})

describe('HybridEngine — custom embedding functions', () => {
  it('uses the injected embed function for the vector stage', async () => {
    const engine = new HybridEngine({ embed: new BucketEmbedder() })
    await engine.upsert([
      { id: 'abcd', text: 'abcd abcd' },
      { id: 'efgh', text: 'efgh efgh' },
    ])
    const hits = await engine.search('abcd', { mode: 'vector', k: 2 })
    expect(hits[0]?.id).toBe('abcd')
  })

  it('rejects embed functions that return the wrong number of vectors', async () => {
    const broken: EmbeddingFunction = {
      embed: async (texts) => texts.slice(0, 1).map(() => [0, 0]),
    }
    const engine = new HybridEngine({ embed: broken })
    await engine.upsert([{ id: 'a', text: 'first' }])
    await expect(engine.upsert([{ id: 'b', text: 'second' }])).rejects.toThrow(RangeError)
  })

  it('rejects embed functions that return no query vector', async () => {
    const broken: EmbeddingFunction = {
      embed: async (texts) => (texts.includes('anything') ? [] : texts.map(() => [1])),
    }
    const engine = new HybridEngine({ embed: broken })
    await engine.upsert([{ id: 'a', text: 'first' }])
    await expect(engine.search('anything')).rejects.toThrow(RangeError)
  })

  it('rebuilds embeddings from the full store on every upsert', async () => {
    const calls: number[][][] = []
    const counting: EmbeddingFunction = {
      embed: async (texts) => {
        calls.push(texts.map(() => [1]))
        return texts.map(() => [1])
      },
    }
    const engine = new HybridEngine({ embed: counting })
    await engine.upsert([{ id: 'a', text: 'one' }])
    await engine.upsert([{ id: 'b', text: 'two' }])
    expect(calls[0]).toHaveLength(1)
    expect(calls[1]).toHaveLength(2)
  })
})

describe('HybridEngine — empty corpora', () => {
  it('searches an empty engine without error', async () => {
    const engine = new HybridEngine()
    expect(await engine.search('anything')).toEqual([])
    expect(await engine.search('anything', { mode: 'bm25' })).toEqual([])
    expect(await engine.search('anything', { mode: 'vector' })).toEqual([])
  })

  it('handles upsert([]) without embedding calls', async () => {
    let embedded = 0
    const counting: EmbeddingFunction = {
      embed: async (texts) => {
        embedded += texts.length
        return texts.map(() => [1])
      },
    }
    const engine = new HybridEngine({ embed: counting })
    await engine.upsert([])
    expect(embedded).toBe(0)
    expect(await engine.search('anything')).toEqual([])
  })

  it('recovers after adding documents to an empty engine', async () => {
    const engine = new HybridEngine()
    await engine.upsert([])
    const doc: Document = { id: 'only', text: 'sqlite storage engine' }
    await engine.upsert([doc])
    expect(ids(await engine.search('sqlite'))).toEqual(['only'])
  })
})
