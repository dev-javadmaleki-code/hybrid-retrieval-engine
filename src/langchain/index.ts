/**
 * Optional LangChain.js adapters: `HybridRetriever` and `HybridEmbeddings`.
 *
 * Exposes the hybrid engine as LangChain building blocks, so RAG chains
 * (`{ retriever, prompt } | model`) can use hybrid BM25+vector retrieval
 * without changing chain code.
 *
 * This subpath is optional: `@langchain/core` is a peer dependency, marked
 * optional in `peerDependenciesMeta`. Import it explicitly:
 *
 * ```ts
 * import { HybridEngine, HashingEmbedder } from 'hybrid-retrieval-engine'
 * import { HybridRetriever, HybridEmbeddings } from 'hybrid-retrieval-engine/langchain'
 * ```
 *
 * @module
 */
import { BaseRetriever, type BaseRetrieverInput } from '@langchain/core/retrievers'
import type { DocumentInterface } from '@langchain/core/documents'
import { Embeddings, type EmbeddingsParams } from '@langchain/core/embeddings'
import type { CallbackManagerForRetrieverRun } from '@langchain/core/callbacks/manager'

import { HybridEngine, type Document, type EmbeddingFunction, type SearchMode } from '../index.js'

/** Constructor fields for {@link HybridRetriever}. */
export interface HybridRetrieverFields extends BaseRetrieverInput {
  /** The engine serving queries. */
  engine: HybridEngine
  /** Number of hits to return per query. Default `10`. */
  k?: number
  /** Retrieval strategy. Default `hybrid` (BM25 + vector + RRF). */
  mode?: SearchMode
  /** Optional metadata filter applied to every query. */
  filter?: (doc: Document) => boolean
}

/**
 * A LangChain retriever backed by {@link HybridEngine}.
 *
 * `_getRelevantDocuments` maps each engine hit to a LangChain `Document`:
 * `pageContent` is the hit text, and `metadata` carries `id`, `score`,
 * `sources` (which stage contributed), `snippet`, plus the document's own
 * metadata merged in.
 */
export class HybridRetriever extends BaseRetriever {
  static override lc_name() {
    return 'HybridRetriever'
  }

  readonly lc_namespace = ['hybrid_retrieval_engine', 'HybridRetriever']

  /** The engine serving queries. */
  readonly engine: HybridEngine

  /** Number of hits to return per query. */
  protected readonly k: number

  /** Retrieval strategy. */
  protected readonly mode: SearchMode

  /** Optional metadata filter applied to every query. */
  protected readonly filter?: (doc: Document) => boolean

  constructor(fields: HybridRetrieverFields) {
    super(fields)
    this.engine = fields.engine
    this.k = fields.k ?? 10
    this.mode = fields.mode ?? 'hybrid'
    this.filter = fields.filter
  }

  override async _getRelevantDocuments(
    query: string,
    _runManager?: CallbackManagerForRetrieverRun
  ): Promise<DocumentInterface<Record<string, unknown>>[]> {
    const hits = await this.engine.search(query, {
      k: this.k,
      mode: this.mode,
      ...(this.filter !== undefined ? { filter: this.filter } : {}),
    })
    return hits.map((hit) => ({
      pageContent: hit.text,
      metadata: {
        id: hit.id,
        score: hit.score,
        sources: hit.sources,
        snippet: hit.snippet,
        ...(hit.metadata ?? {}),
      },
    }))
  }
}

/** Constructor fields for {@link HybridEmbeddings}. */
export interface HybridEmbeddingsFields extends EmbeddingsParams {
  /** The embedding function used for both documents and queries. */
  embedding: EmbeddingFunction
}

/**
 * LangChain embeddings backed by any {@link EmbeddingFunction}
 * (including `HashingEmbedder` for offline use).
 *
 * `embedDocuments` and `embedQuery` both delegate to the wrapped function
 * unchanged, so its determinism guarantee carries over: the same text
 * always embeds to the same vector.
 */
export class HybridEmbeddings extends Embeddings<number[]> {
  /** The embedding function used for both documents and queries. */
  readonly embedding: EmbeddingFunction

  constructor(fields: HybridEmbeddingsFields) {
    super(fields)
    this.embedding = fields.embedding
  }

  async embedDocuments(documents: string[]): Promise<number[][]> {
    return this.embedding.embed(documents)
  }

  async embedQuery(document: string): Promise<number[]> {
    const [vector] = await this.embedding.embed([document])
    if (vector === undefined) throw new Error('embedding function returned no vector')
    return vector
  }
}
