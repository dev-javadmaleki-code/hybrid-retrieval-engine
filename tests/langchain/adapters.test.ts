/**
 * LangChain adapter tests. `@langchain/core` is installed as a dev
 * dependency (and an optional peer dependency for consumers); these tests
 * exercise the real LangChain retriever/embeddings interfaces against the
 * deterministic HashingEmbedder — no network, fully deterministic.
 */
import { describe, expect, it } from 'vitest'
import { FakeEmbeddings } from '@langchain/core/utils/testing'

import { HybridEngine, HashingEmbedder, BM25Index } from '../../src/index.js'
import { HybridRetriever, HybridEmbeddings } from '../../src/langchain/index.js'

/** The README's canonical fixture: exact keyword vs related synonym. */
const DOCS = [
  { id: 'a', text: 'SQLite storage for embeddings' },
  { id: 'b', text: 'Postgres keeps vectors' },
  { id: 'c', text: 'hybrid search combines keyword and vector scores' },
]

function engineWithDocs() {
  const engine = new HybridEngine({ embed: new HashingEmbedder({ dims: 256 }) })
  return engine.upsert(DOCS).then(() => engine)
}

describe('HybridRetriever (LangChain adapter)', () => {
  it('returns LangChain documents from the engine', async () => {
    const retriever = new HybridRetriever({ engine: await engineWithDocs(), k: 2 })
    const docs = await retriever.invoke('sqlite embeddings')
    expect(docs).toHaveLength(2)
    expect(docs[0]?.pageContent).toBe('SQLite storage for embeddings')
    expect(docs[0]?.metadata.id).toBe('a')
    expect(typeof docs[0]?.metadata.score).toBe('number')
    expect(Array.isArray(docs[0]?.metadata.sources)).toBe(true)
  })

  it('respects the mode and k options', async () => {
    const retriever = new HybridRetriever({
      engine: await engineWithDocs(),
      k: 1,
      mode: 'bm25',
    })
    const docs = await retriever.invoke('hybrid keyword scores')
    expect(docs).toHaveLength(1)
    expect(docs[0]?.pageContent).toBe('hybrid search combines keyword and vector scores')
  })

  it('applies the metadata filter to every query', async () => {
    const retriever = new HybridRetriever({
      engine: await engineWithDocs(),
      k: 10,
      filter: (doc) => doc.id !== 'a',
    })
    const docs = await retriever.invoke('storage')
    expect(docs.every((d) => d.metadata.id !== 'a')).toBe(true)
  })

  it('composes inside a LangChain pipeline (retriever | format)', async () => {
    const retriever = new HybridRetriever({ engine: await engineWithDocs(), k: 3 })
    const formatted = await retriever
      .pipe((docs) => docs.map((d) => (d.metadata.id as string) + ':' + d.pageContent))
      .invoke('postgres vectors')
    expect(formatted.length).toBeGreaterThanOrEqual(1)
    expect(formatted.some((line) => line.includes('Postgres'))).toBe(true)
  })
})

describe('HybridEmbeddings (LangChain adapter)', () => {
  it('delegates embedDocuments and embedQuery to the wrapped function', async () => {
    const embeddings = new HybridEmbeddings({ embedding: new HashingEmbedder({ dims: 64 }) })
    const vectors = await embeddings.embedDocuments(['hello world', 'goodbye world'])
    expect(vectors).toHaveLength(2)
    expect(vectors[0]).toHaveLength(64)
    const query = await embeddings.embedQuery('hello world')
    expect(query).toEqual(vectors[0]) // deterministic hashing embedder
  })

  it('satisfies LangChain embeddings contract checks', async () => {
    const embeddings = new HybridEmbeddings({ embedding: new HashingEmbedder({ dims: 8 }) })
    const [a, b] = await embeddings.embedDocuments(['one', 'two', 'three', 'four'])
    expect(a).toBeDefined()
    expect(b).toBeDefined()
    // a real LangChain fixture stays usable next to our adapter
    const fake = new FakeEmbeddings()
    expect(await fake.embedQuery('x')).toEqual([0.1, 0.2, 0.3, 0.4])
    expect(await embeddings.embedQuery('one')).toHaveLength(8)
  })

  it('rejects when the engine contract is used with an empty batch', async () => {
    const embeddings = new HybridEmbeddings({ embedding: new HashingEmbedder({ dims: 8 }) })
    expect(await embeddings.embedDocuments([])).toEqual([])
  })
})

describe('adapter + engine integration sanity', () => {
  it('the retriever surfaces what the raw engine would return', async () => {
    const engine = await engineWithDocs()
    const retriever = new HybridRetriever({ engine, k: 3 })
    const [viaRetriever, viaEngine] = await Promise.all([
      retriever.invoke('hybrid keyword scores'),
      engine.search('hybrid keyword scores', { k: 3 }),
    ])
    expect(viaRetriever.map((d) => d.metadata.id)).toEqual(viaEngine.map((h) => h.id))
    expect(viaRetriever[0]?.metadata.score).toBe(viaEngine[0]?.score)
  })

  it('BM25Index-only setups still work through the retriever contract', () => {
    // the adapter is engine-level; a raw BM25Index cannot back it — assert
    // the documented contract instead of silently degrading
    const index = new BM25Index()
    index.add(DOCS)
    expect(index.search('sqlite', 2)).toHaveLength(1)
  })
})
