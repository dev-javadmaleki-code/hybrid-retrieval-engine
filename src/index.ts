/**
 * hybrid-retrieval-engine — local-first hybrid retrieval combining BM25 and
 * vector search with reciprocal-rank fusion, backed by SQLite.
 *
 * ```ts
 * import { HybridEngine, SQLiteStore, isSqliteAvailable } from 'hybrid-retrieval-engine'
 *
 * const store = (await isSqliteAvailable())
 *   ? new SQLiteStore('retrieval.db')
 *   : undefined
 * const engine = new HybridEngine({ store })
 * await engine.upsert([{ id: 'doc1', text: 'SQLite storage for embeddings' }])
 * const hits = await engine.search('sqlite embeddings', { k: 5 })
 * ```
 *
 * @packageDocumentation
 */

// Engine
export { HybridEngine } from './engine.js'

// Storage
export { InMemoryStore, SQLiteStore, isSqliteAvailable } from './storage.js'
export type { DocumentStore } from './storage.js'

// Lexical retrieval
export { BM25Index } from './bm25.js'

// Vector retrieval
export { HashingEmbedder, cosine, topK } from './vector.js'
export type { EmbeddingFunction, HashingEmbedderOptions } from './vector.js'

// Fusion
export { reciprocalRankFusion } from './rrf.js'
export type { RRFOptions } from './rrf.js'

// Tokenization
export { DEFAULT_STOPWORDS, bigrams, removeStopwords, tokenize } from './tokenizer.js'
export type { Token } from './tokenizer.js'

// Public types
export type {
  BM25Options,
  Document,
  HybridEngineOptions,
  RetrievalSource,
  ScoredDoc,
  SearchHit,
  SearchMode,
  SearchOptions,
} from './types.js'
