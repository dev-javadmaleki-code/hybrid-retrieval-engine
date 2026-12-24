/**
 * Public types shared across the hybrid retrieval engine.
 *
 * @packageDocumentation
 */

import type { DocumentStore } from './storage.js'
import type { EmbeddingFunction } from './vector.js'

/**
 * A document indexed by the engine. `id` must be unique; upserting a document
 * with an existing `id` replaces the previous version.
 */
export interface Document {
  id: string
  text: string
  /** Arbitrary JSON-serializable metadata, returned with every search hit. */
  metadata?: Record<string, unknown>
}

/** A document id paired with a relevance score produced by one retriever. */
export interface ScoredDoc {
  docId: string
  score: number
}

/** Which retrieval stages contributed to a fused hit. */
export type RetrievalSource = 'bm25' | 'vector'

/**
 * A final search result: identity, score, payload, contributing sources, and a
 * query-aware snippet with matched terms wrapped in `[[ ]]`.
 */
export interface SearchHit {
  id: string
  score: number
  text: string
  metadata?: Record<string, unknown>
  sources: RetrievalSource[]
  snippet: string
}

/** Retrieval strategy: fused hybrid (default), pure lexical, or pure vector. */
export type SearchMode = 'hybrid' | 'bm25' | 'vector'

/** Per-query options for {@link SearchHit} producing calls. */
export interface SearchOptions {
  /** Number of results to return. Default `10`. Must be `>= 1`. */
  k?: number
  /** Retrieval strategy. Default `'hybrid'`. */
  mode?: SearchMode
  /**
   * Predicate applied to the underlying {@link Document} before results are
   * returned; filtered-out documents never consume a `k` slot.
   */
  filter?: (doc: Document) => boolean
  /**
   * Oversampling factor for the BM25 candidate pool in hybrid mode: the BM25
   * stage retrieves `k * candidateMultiplier` candidates before fusion
   * (default `50`, i.e. 500 candidates at `k = 10`). Higher values give the
   * fusion step more material to consensus over, at the cost of a larger
   * candidate intersection. Must be `>= 1`.
   */
  candidateMultiplier?: number
}

/** Tuning knobs for the BM25 lexical index. */
export interface BM25Options {
  /** Term-frequency saturation. Default `1.2`. Must be `>= 0`. */
  k1?: number
  /** Length-normalization strength in `[0, 1]`. Default `0.75`. */
  b?: number
  /** Drop default English stopwords at index and query time. Default `true`. */
  removeStopwords?: boolean
}

/**
 * Options for constructing a {@link HybridEngine}. All fields are optional;
 * omitted fields fall back to an in-memory store, the deterministic
 * {@link HashingEmbedder}, default BM25 parameters, and RRF `k = 60`.
 */
export interface HybridEngineOptions {
  /** Document persistence layer. Default: {@link InMemoryStore}. */
  store?: DocumentStore
  /** Embedding provider used for the vector stage. Default: {@link HashingEmbedder}. */
  embed?: EmbeddingFunction
  /** BM25 tuning parameters. */
  bm25?: BM25Options
  /** RRF rank-smoothing constant. Default `60`. Must be `>= 0`. */
  rrfK?: number
  /**
   * Per-stage fusion weights, `[bm25Weight, vectorWeight]`. Default
   * `[0.5, 0.5]`. Entries must be finite and `>= 0`.
   */
  weights?: number[]
}
