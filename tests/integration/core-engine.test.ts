import { describe, expect, it } from 'vitest'

import { createMockEmbeddingProvider } from '../../src/adapters/embeddings-mock.js'
import { createMockReranker, MOCK_RERANKER_ID } from '../../src/adapters/reranker-mock.js'
import { createEngine, type HybridRetrievalEngine } from '../../src/core/engine.js'
import {
  ConfigurationError,
  EmbeddingProviderError,
  IngestionError,
} from '../../src/core/errors.js'
import type { EmbeddingProvider, EngineConfig, IngestionSource } from '../../src/core/types.js'
import { minimalPdf } from '../fixtures/fixtures.js'

const MARKDOWN_DOCS: IngestionSource[] = [
  {
    kind: 'markdown',
    id: 'md-lexical',
    source: 'lexical.md',
    metadata: { tag: 'lexical' },
    content:
      '# Lexical Retrieval\n\nBM25 scores term matches with saturation and length normalization.\n\n## Tuning\n\nThe k1 and b parameters control saturation and length normalization.',
  },
  {
    kind: 'markdown',
    id: 'md-vectors',
    source: 'vectors.md',
    metadata: { tag: 'vectors' },
    content:
      '# Vector Retrieval\n\nCosine similarity compares embeddings in a dense vector space.\n\n## Caching\n\nContent-hash keys make the embedding cache deterministic.',
  },
]

function makeEngine(overrides: Partial<EngineConfig> = {}): HybridRetrievalEngine {
  return createEngine({ storage: { path: ':memory:' }, ...overrides })
}

async function makeIndexedEngine(
  overrides: Partial<EngineConfig> = {}
): Promise<HybridRetrievalEngine> {
  const engine = makeEngine(overrides)
  await engine.ingestAll(MARKDOWN_DOCS)
  return engine
}

describe('createEngine (configuration)', () => {
  it('requires a storage path', () => {
    expect(() => createEngine({} as EngineConfig)).toThrow(ConfigurationError)
    expect(() => createEngine({ storage: { path: '' } })).toThrow(/storage.path/)
  })

  it('validates the embedding provider identity and dimensionality', () => {
    const badId = { id: '', dim: 4, embed: async () => [] } as unknown as EmbeddingProvider
    const badDim = { id: 'p', dim: 0, embed: async () => [] } as unknown as EmbeddingProvider
    expect(() => makeEngine({ embedding: badId })).toThrow(ConfigurationError)
    expect(() => makeEngine({ embedding: badDim })).toThrow(ConfigurationError)
  })
})

describe('HybridRetrievalEngine.ingest', () => {
  it('indexes text sources with exact counts and idempotent replacement', async () => {
    const engine = makeEngine()
    const first = await engine.ingest({
      kind: 'text',
      id: 'doc-1',
      content: 'Hybrid retrieval combines lexical and vector search.',
    })
    expect(first.documentId).toBe('doc-1')
    expect(first.replaced).toBe(false)
    expect(first.parentChunks).toBe(1)
    expect(first.childChunks).toBe(1)
    expect(first.characters).toBe(52)

    const again = await engine.ingest({
      kind: 'text',
      id: 'doc-1',
      content: 'Completely different content for the same id.',
    })
    expect(again.replaced).toBe(true)

    const status = engine.status()
    expect(status.documents).toBe(1)
    expect(status.childChunks).toBe(1)
    engine.close()
  })

  it('derives ids and sources from the content hash when omitted', async () => {
    const engine = makeEngine()
    const result = await engine.ingest({ kind: 'text', content: 'Anonymous text document.' })
    expect(result.documentId).toMatch(/^doc-[0-9a-f]{16,}$/)
    const status = engine.status()
    expect(status.documents).toBe(1)
    engine.close()
  })

  it('chunks markdown into parent and child chunks with section metadata', async () => {
    const engine = await makeIndexedEngine()
    const status = engine.status()
    expect(status.documents).toBe(2)
    expect(status.parentChunks).toBeGreaterThanOrEqual(2)
    expect(status.childChunks).toBeGreaterThanOrEqual(2)
    expect(status.distinctTerms).toBeGreaterThan(10)
    expect(status.indexedTokens).toBeGreaterThan(10)
    engine.close()
  })

  it('ingests real PDF bytes offline', async () => {
    const engine = makeEngine()
    const result = await engine.ingest({
      kind: 'pdf',
      id: 'pdf-1',
      content: minimalPdf(['Core engine PDF ingestion test.']),
    })
    expect(result.childChunks).toBe(1)
    expect(result.characters).toBeGreaterThan(0)
    const hits = await engine.search('PDF ingestion', { mode: 'lexical', topK: 1 })
    expect(hits.hits[0]?.documentId).toBe('pdf-1')
    engine.close()
  })

  it('rejects malformed sources with IngestionError', async () => {
    const engine = makeEngine()
    await expect(engine.ingest(null as unknown as IngestionSource)).rejects.toBeInstanceOf(
      IngestionError
    )
    await expect(
      engine.ingest({ kind: 'yaml', content: 'x' } as unknown as IngestionSource)
    ).rejects.toThrow(/Unsupported source kind/)
    await expect(engine.ingest({ kind: 'text', content: 42 as unknown as string })).rejects.toThrow(
      /string content/
    )
    await expect(
      engine.ingest({ kind: 'markdown', content: [] as unknown as string })
    ).rejects.toThrow(/string content/)
    await expect(
      engine.ingest({ kind: 'pdf', content: 'not-bytes' as unknown as Uint8Array })
    ).rejects.toThrow(/Uint8Array/)
    engine.close()
  })
})

describe('HybridRetrievalEngine embed + cache', () => {
  it('auto-embeds on ingest and reports cache hits for repeated content', async () => {
    const engine = makeEngine({ embedding: createMockEmbeddingProvider(32) })
    const first = await engine.ingest({
      kind: 'text',
      id: 'c-1',
      content: 'Cacheable corpus text.',
    })
    expect(first.chunksEmbedded).toBe(1)
    expect(first.cacheHits).toBe(0)

    // Same content, different id: the persistent content-hash cache serves it.
    const cached = await engine.ingest({
      kind: 'text',
      id: 'c-2',
      content: 'Cacheable corpus text.',
    })
    expect(cached.chunksEmbedded).toBe(0)
    expect(cached.cacheHits).toBe(1)

    const stats = engine.cacheStats()
    expect(stats.lookups).toBe(2)
    expect(stats.hits).toBe(1)
    expect(stats.providerCallsMade).toBe(1)
    expect(stats.providerCallsAvoided).toBe(1)
    expect(stats.entries).toBe(1)
    engine.close()
  })

  it('fails clearly without a provider, or when the provider misbehaves', async () => {
    const engine = makeEngine()
    await engine.ingest({ kind: 'text', content: 'No provider configured.' })
    await expect(engine.embed()).rejects.toThrow(ConfigurationError)
    engine.close()

    const wrongCount: EmbeddingProvider = {
      id: 'broken-count',
      dim: 2,
      embed: async () => [],
    }
    const brokenEngine = makeEngine({ embedding: wrongCount })
    await expect(
      brokenEngine.ingest({ kind: 'text', content: 'Broken provider.' })
    ).rejects.toBeInstanceOf(EmbeddingProviderError)
    brokenEngine.close()

    const wrongDim: EmbeddingProvider = {
      id: 'broken-dim',
      dim: 2,
      embed: async (texts) => texts.map(() => new Float32Array(3)),
    }
    const dimEngine = makeEngine({ embedding: wrongDim })
    await expect(
      dimEngine.ingest({ kind: 'text', content: 'Wrong dimensionality.' })
    ).rejects.toThrow(/dimensionality/)
    dimEngine.close()
  })

  it('removeDocument clears a document and its index entries', async () => {
    const engine = await makeIndexedEngine()
    expect(await engine.removeDocument('md-lexical')).toBe(true)
    expect(await engine.removeDocument('md-lexical')).toBe(false)
    const hits = await engine.search('BM25 saturation', { mode: 'lexical' })
    expect(hits.hits.every((hit) => hit.documentId !== 'md-lexical')).toBe(true)
    expect(engine.status().documents).toBe(1)
    engine.close()
  })

  it('invalidateEmbeddingCache removes persistent entries', async () => {
    const engine = makeEngine({ embedding: createMockEmbeddingProvider(16) })
    await engine.ingest({ kind: 'text', id: 'cache-doc', content: 'Cached embedding text.' })
    expect(engine.cacheStats().entries).toBe(1)
    expect(await engine.invalidateEmbeddingCache({ modelId: 'mock-hashing-v1-16' })).toBe(1)
    expect(engine.cacheStats().entries).toBe(0)
    expect(await engine.invalidateEmbeddingCache()).toBe(0)
    engine.close()
  })
})

describe('HybridRetrievalEngine.search', () => {
  it('runs lexical-only auto mode without a provider and explains hits', async () => {
    const engine = await makeIndexedEngine()
    const result = await engine.search('BM25 term saturation', { mode: 'lexical' })
    expect(result.hits.length).toBeGreaterThan(0)
    const hit = result.hits[0]
    expect(hit?.documentId).toBe('md-lexical')
    expect(hit?.explanation?.lexical).not.toBeNull()
    expect(hit?.explanation?.vector).toBeNull()
    expect(hit?.explanation?.fusion.kind).toBe('rrf')
    expect(result.debug).toBeNull()
    engine.close()
  })

  it('auto-detects hybrid mode when embeddings exist', async () => {
    const engine = await makeIndexedEngine({ embedding: createMockEmbeddingProvider(32) })
    await engine.embed()
    const result = await engine.search('vector cosine similarity cache', { debug: true })
    expect(result.debug?.effectiveMode).toBe('hybrid')
    const hit = result.hits[0]
    expect(hit?.explanation?.vector).not.toBeNull()
    expect(hit?.explanation?.lexical).not.toBeNull()
    engine.close()
  })

  it('notes the lexical fallback when embeddings are configured but absent', async () => {
    const engine = await makeIndexedEngine({
      embedding: createMockEmbeddingProvider(32),
      autoEmbed: false,
    })
    const result = await engine.search('lexical bm25', { debug: true })
    expect(result.debug?.effectiveMode).toBe('lexical')
    expect(result.debug?.notes.join(' ')).toContain('falling back to lexical')
    engine.close()
  })

  it('supports explicit vector and hybrid modes, and rejects them without a provider', async () => {
    const engine = await makeIndexedEngine({ embedding: createMockEmbeddingProvider(32) })
    await engine.embed()
    const vector = await engine.search('embedding vector space', { mode: 'vector' })
    expect(vector.hits.length).toBeGreaterThan(0)
    expect(vector.hits[0]?.explanation?.vector).not.toBeNull()
    const hybrid = await engine.search('bm25 embedding', { mode: 'hybrid' })
    expect(hybrid.hits.length).toBeGreaterThan(0)
    engine.close()

    const bare = await makeIndexedEngine()
    await expect(bare.search('q', { mode: 'vector' })).rejects.toThrow(ConfigurationError)
    await expect(bare.search('q', { mode: 'hybrid' })).rejects.toThrow(/embedding provider/)
    bare.close()
  })

  it('applies metadata filters against document metadata', async () => {
    const engine = await makeIndexedEngine()
    const filtered = await engine.search('retrieval', {
      mode: 'lexical',
      filter: { 'doc.tag': 'vectors' },
    })
    expect(filtered.hits.length).toBeGreaterThan(0)
    expect(filtered.hits.every((hit) => hit.documentId === 'md-vectors')).toBe(true)
    const none = await engine.search('retrieval', {
      mode: 'lexical',
      filter: { 'doc.tag': 'nope' },
    })
    expect(none.hits).toEqual([])
    engine.close()
  })

  it('honors topK, explain=false and the weighted fusion strategy', async () => {
    const engine = await makeIndexedEngine({ embedding: createMockEmbeddingProvider(32) })
    await engine.embed()
    const result = await engine.search('retrieval', {
      mode: 'hybrid',
      topK: 1,
      explain: false,
      fusion: { kind: 'weighted', lexicalWeight: 0.7, vectorWeight: 0.3 },
    })
    expect(result.hits.length).toBeLessThanOrEqual(1)
    expect(result.hits[0]?.explanation).toBeNull()
    engine.close()
  })

  it('returns parent context chunks with the matched child id in parent granularity', async () => {
    const engine = makeEngine()
    await engine.ingest({
      kind: 'markdown',
      id: 'parent-doc',
      content:
        '# Parent Section\n\n' +
        'Detailed parent context body. '.repeat(30) +
        '\n\n' +
        '# Other Section\n\nUnrelated filler material here.',
    })
    const result = await engine.search('parent context body', {
      mode: 'lexical',
      granularity: 'parent',
    })
    expect(result.hits.length).toBeGreaterThan(0)
    const hit = result.hits[0]
    expect(hit?.parentId).toBeNull()
    expect(hit?.matchedChildId).not.toBe(hit?.chunkId)
    expect(hit?.content).toContain('Parent Section')
    engine.close()
  })

  it('applies the deterministic mock reranker and exposes its scores', async () => {
    const engine = await makeIndexedEngine()
    const result = await engine.search('bm25 lexical ranking', {
      mode: 'lexical',
      reranker: createMockReranker(),
      debug: true,
    })
    expect(result.debug?.rerankApplied).toBe(MOCK_RERANKER_ID)
    expect(result.hits[0]?.explanation?.rerank?.id).toBe(MOCK_RERANKER_ID)
    expect(result.hits[0]?.explanation?.rerank?.score).toBeGreaterThanOrEqual(0)
    engine.close()
  })

  it('validates query and options, and refuses a closed engine', async () => {
    const engine = await makeIndexedEngine()
    await expect(engine.search(42 as unknown as string)).rejects.toThrow(ConfigurationError)
    await expect(engine.search('q', { topK: 0 })).rejects.toThrow(/topK/)
    await expect(engine.search('q', { candidateK: -1 })).rejects.toThrow(/candidateK/)
    await expect(engine.search('q', { granularity: 'word' as never })).rejects.toThrow(
      /granularity/
    )
    await expect(engine.search('q', { mode: 'quantum' as never })).rejects.toThrow(/mode/)
    engine.close()
    await expect(engine.search('q')).rejects.toThrow(/closed/)
    expect(() => engine.close()).not.toThrow()
  })
})
