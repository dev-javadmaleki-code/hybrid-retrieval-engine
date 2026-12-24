/**
 * The retrieval engine: orchestrates ingestion → chunking → embedding →
 * indexing → search over a SQLite-backed store.
 *
 * Pipeline (search): query normalization → metadata filtering → lexical
 * (BM25) retrieval → vector retrieval → rank fusion → optional reranking →
 * result formatting. Every stage is timed and observable via `debug`.
 *
 * The engine degrades to lexical-only operation when no embedding provider is
 * configured or no embeddings are indexed — never an error, always a note in
 * the debug output.
 *
 * @module
 */

import { parseMarkdown } from '../adapters/markdown.js'
import { parsePdf } from '../adapters/pdf.js'
import { parseText } from '../adapters/text.js'
import { hashContent, SqliteStore, type StoredChunk } from '../adapters/storage-sqlite.js'
import { chunkDocument, resolveChunkingConfig } from './chunker.js'
import {
  ConfigurationError,
  EmbeddingProviderError,
  IngestionError,
  SearchError,
} from './errors.js'
import { DEFAULT_RRF_K, fuse, type FusedCandidate } from './fusion.js'
import { inverseDocumentFrequency, resolveBm25Config } from './bm25.js'
import { normalizeText, resolveNormalizationConfig } from './normalization.js'
import { resolveStopwords, tokenize } from './tokenizer.js'
import { cosineSimilarity } from './vector.js'
import type {
  Bm25Config,
  CacheStats,
  ChunkingConfig,
  FusionStrategy,
  EmbedIndexResult,
  EmbeddingProvider,
  EngineConfig,
  EngineStatus,
  IngestionResult,
  IngestionSource,
  MetadataFilter,
  NormalizationConfig,
  ParsedContent,
  ParsedDocument,
  RetrievalGranularity,
  RetrievalMode,
  Reranker,
  SearchDebug,
  SearchHit,
  SearchOptions,
  SearchResult,
  TokenizerConfig,
} from './types.js'

/** Batch size for provider embedding calls inside `embed()`. */
const EMBED_BATCH_SIZE = 128

/** Default search options. */
export const DEFAULT_SEARCH_OPTIONS: Readonly<{
  topK: number
  candidateK: number
  rerankK: number
  mode: RetrievalMode
  fusion: FusionStrategy
  granularity: RetrievalGranularity
  explain: boolean
  debug: boolean
  filter?: MetadataFilter
  reranker?: Reranker
}> = {
  topK: 10,
  candidateK: 50,
  mode: 'auto',
  filter: undefined,
  fusion: { kind: 'rrf', k: DEFAULT_RRF_K },
  reranker: undefined,
  rerankK: 25,
  granularity: 'child',
  explain: true,
  debug: false,
}

/**
 * Local-first hybrid retrieval engine. Create via {@link createEngine}.
 */
export class HybridRetrievalEngine {
  private readonly store: SqliteStore
  readonly chunking: ChunkingConfig
  readonly normalization: NormalizationConfig
  readonly tokenizer: TokenizerConfig
  readonly bm25: Bm25Config
  readonly embeddingProvider: EmbeddingProvider | undefined
  private readonly autoEmbed: boolean
  private readonly searchDefaults: SearchOptions
  private readonly databasePath: string
  private readonly cacheCounters = {
    lookups: 0,
    hits: 0,
    misses: 0,
    providerCallsAvoided: 0,
    providerCallsMade: 0,
  }
  private closed = false

  /** @internal Use {@link createEngine}. */
  constructor(config: EngineConfig) {
    if (
      config.storage === undefined ||
      config.storage === null ||
      typeof config.storage.path !== 'string' ||
      config.storage.path.length === 0
    ) {
      throw new ConfigurationError('config.storage.path is required (file path or ":memory:")')
    }
    this.databasePath = config.storage.path
    this.store = new SqliteStore(config.storage.path)
    this.chunking = resolveChunkingConfig(config.chunking)
    this.normalization = resolveNormalizationConfig(config.normalization)
    this.tokenizer = { stopwords: config.tokenizer?.stopwords ?? true }
    this.bm25 = resolveBm25Config(config.bm25)
    this.autoEmbed = config.autoEmbed ?? true
    this.searchDefaults = config.searchDefaults ?? {}
    const provider = config.embedding
    if (provider !== undefined) {
      if (typeof provider.id !== 'string' || provider.id.length === 0) {
        throw new ConfigurationError('embedding provider must have a non-empty id')
      }
      if (!Number.isInteger(provider.dim) || provider.dim < 1) {
        throw new ConfigurationError('embedding provider must have integer dim >= 1', {
          id: provider.id,
        })
      }
    }
    this.embeddingProvider = provider
  }

  // -------------------------------------------------------------------------
  // Ingestion
  // -------------------------------------------------------------------------

  /** Ingest one source: parse → chunk → index (→ embed when autoEmbed). */
  async ingest(source: IngestionSource): Promise<IngestionResult> {
    this.assertOpen()
    const parsed = await this.parseSource(source)
    const contentHash = hashContent(parsed.text)
    const id = source.id ?? `doc-${contentHash}`
    const document: ParsedDocument = {
      ...parsed,
      id,
      source: source.source ?? `${parsed.sourceKind}:${id.slice(0, 12)}`,
      metadata: source.metadata ?? {},
    }

    const chunking = chunkDocument(document, {
      chunking: this.chunking,
      countTokens: (content) => this.countTokens(content),
    })
    const postings = chunking.chunks.map((chunk) =>
      chunk.isParent ? null : this.postings(chunk.content)
    )

    const replaced = this.store.upsertDocument({
      id: document.id,
      source: document.source,
      sourceKind: document.sourceKind,
      title: document.title ?? null,
      metadata: document.metadata,
      contentHash,
      createdAt: new Date().toISOString(),
    })
    this.store.insertChunks(chunking.chunks, postings)

    let chunksEmbedded = 0
    let cacheHits = 0
    if (this.autoEmbed && this.embeddingProvider !== undefined) {
      const embedded = await this.embed()
      chunksEmbedded = embedded.embedded
      cacheHits = embedded.cacheHits
    }

    return {
      documentId: id,
      replaced,
      parentChunks: chunking.parents,
      childChunks: chunking.children,
      chunksEmbedded,
      cacheHits,
      characters: parsed.text.length,
    }
  }

  /** Ingest multiple sources sequentially. */
  async ingestAll(sources: readonly IngestionSource[]): Promise<IngestionResult[]> {
    const results: IngestionResult[] = []
    for (const source of sources) {
      results.push(await this.ingest(source))
    }
    return results
  }

  private async parseSource(source: IngestionSource): Promise<ParsedContent> {
    if (source === null || typeof source !== 'object') {
      throw new IngestionError('Ingestion source must be an object', { source: typeof source })
    }
    const kind = source.kind
    const title = source.title
    switch (kind) {
      case 'text': {
        if (typeof source.content !== 'string') {
          throw new IngestionError('text ingestion requires string content', {
            expected: 'string',
            received: typeof source.content,
          })
        }
        return parseText(source.content, { title })
      }
      case 'markdown': {
        if (typeof source.content !== 'string') {
          throw new IngestionError('markdown ingestion requires string content', {
            expected: 'string',
            received: typeof source.content,
          })
        }
        return parseMarkdown(source.content, { title })
      }
      case 'pdf': {
        if (!(source.content instanceof Uint8Array)) {
          throw new IngestionError('pdf ingestion requires Uint8Array content', {
            expected: 'Uint8Array',
            received: typeof source.content,
          })
        }
        return parsePdf(source.content, { title })
      }
      default:
        throw new IngestionError(`Unsupported source kind: ${JSON.stringify(kind)}`, { kind })
    }
  }

  // -------------------------------------------------------------------------
  // Embedding + cache
  // -------------------------------------------------------------------------

  /**
   * Embed all pending child chunks with the configured provider, using the
   * persistent content-hash cache. Returns counts of fresh embeddings and
   * cache hits.
   */
  async embed(): Promise<EmbedIndexResult> {
    this.assertOpen()
    const provider = this.embeddingProvider
    if (provider === undefined) {
      throw new ConfigurationError(
        'embed() requires an embedding provider (configure engine.embedding)'
      )
    }
    const pending = this.store.pendingEmbeddingChunks(provider.id)
    const skipped = this.store.stats().childChunks - pending.length
    let embedded = 0
    let cacheHits = 0

    for (let start = 0; start < pending.length; start += EMBED_BATCH_SIZE) {
      const batch = pending.slice(start, start + EMBED_BATCH_SIZE)
      const vectors = new Array<Float32Array>(batch.length)
      const fresh: number[] = []

      for (let i = 0; i < batch.length; i++) {
        const chunk = batch[i]
        if (chunk === undefined) continue
        this.cacheCounters.lookups++
        const cached = this.store.cacheLookup(provider.id, chunk.contentHash)
        if (cached !== null && cached.dim === provider.dim) {
          this.cacheCounters.hits++
          cacheHits++
          this.cacheCounters.providerCallsAvoided++
          vectors[i] = cached.vector
          continue
        }
        this.cacheCounters.misses++
        fresh.push(i)
      }

      if (fresh.length > 0) {
        const freshTexts = fresh.map((i) => batch[i]?.content ?? '')
        const freshVectors = await provider.embed(freshTexts)
        this.cacheCounters.providerCallsMade++
        if (freshVectors.length !== fresh.length) {
          throw new EmbeddingProviderError('Embedding provider returned wrong number of vectors', {
            id: provider.id,
            expected: fresh.length,
            received: freshVectors.length,
          })
        }
        for (let j = 0; j < fresh.length; j++) {
          const index = fresh[j]
          if (index === undefined) continue
          const chunk = batch[index]
          const vector = freshVectors[j]
          if (chunk === undefined || vector === undefined) continue
          if (vector.length !== provider.dim) {
            throw new EmbeddingProviderError('Embedding provider returned wrong dimensionality', {
              id: provider.id,
              expected: provider.dim,
              received: vector.length,
            })
          }
          vectors[index] = vector
        }
        embedded += fresh.length
      }

      for (let i = 0; i < batch.length; i++) {
        const chunk = batch[i]
        const vector = vectors[i]
        if (chunk === undefined || vector === undefined) continue
        this.store.cacheStore(provider.id, chunk.contentHash, provider.dim, vector)
        this.store.upsertEmbedding(chunk.id, provider.id, provider.dim, chunk.contentHash, vector)
      }
    }

    return { modelId: provider.id, embedded, cacheHits, skipped }
  }

  /** Remove a document and all its chunks/terms/embeddings. */
  async removeDocument(id: string): Promise<boolean> {
    this.assertOpen()
    return this.store.removeDocument(id)
  }

  /** Invalidate persistent embedding cache entries. Returns rows removed. */
  async invalidateEmbeddingCache(
    criteria: {
      modelId?: string
      contentHash?: string
    } = {}
  ): Promise<number> {
    this.assertOpen()
    return this.store.cacheInvalidate(criteria)
  }

  /** Embedding cache statistics (this engine session + persistent entry count). */
  cacheStats(): CacheStats {
    this.assertOpen()
    return {
      lookups: this.cacheCounters.lookups,
      hits: this.cacheCounters.hits,
      misses: this.cacheCounters.misses,
      entries: this.store.countCacheEntries(),
      providerCallsAvoided: this.cacheCounters.providerCallsAvoided,
      providerCallsMade: this.cacheCounters.providerCallsMade,
    }
  }

  // -------------------------------------------------------------------------
  // Search
  // -------------------------------------------------------------------------

  /** Run the full search pipeline. */
  async search(query: string, options: SearchOptions = {}): Promise<SearchResult> {
    this.assertOpen()
    if (typeof query !== 'string') {
      throw new ConfigurationError('query must be a string', { received: typeof query })
    }
    const opts = this.resolveOptions(options)
    const notes: string[] = []

    const t0 = performance.now()
    const normalizedQuery = normalizeText(query, this.normalization)
    const tokens = tokenize(normalizedQuery, resolveStopwords(this.tokenizer))
    const tNormalization = performance.now()

    // Mode resolution: 'auto' → hybrid when embeddings exist, else lexical.
    const provider = this.embeddingProvider
    let effectiveMode: 'lexical' | 'vector' | 'hybrid'
    switch (opts.mode) {
      case 'lexical':
        effectiveMode = 'lexical'
        break
      case 'vector':
      case 'hybrid':
        if (provider === undefined) {
          throw new ConfigurationError(
            `mode "${opts.mode}" requires an embedding provider (engine.embedding)`
          )
        }
        effectiveMode = opts.mode
        break
      case 'auto': {
        if (provider === undefined) {
          effectiveMode = 'lexical'
        } else if (this.store.countEmbeddings(provider.id) === 0) {
          effectiveMode = 'lexical'
          notes.push(
            'embedding provider configured but no embeddings indexed; falling back to lexical'
          )
        } else {
          effectiveMode = 'hybrid'
        }
        break
      }
    }

    // --- Lexical retrieval (BM25) ---
    let lexical: Array<{ chunkId: string; score: number }> = []
    let tLexical = tNormalization
    if (effectiveMode !== 'vector') {
      try {
        lexical = this.lexicalSearch(tokens, opts, notes)
      } catch (error) {
        throw new SearchError('lexical', 'Lexical retrieval failed', {}, error)
      }
      tLexical = performance.now()
    }

    // --- Vector retrieval ---
    let vector: Array<{ chunkId: string; score: number }> = []
    let tVector = tLexical
    if (effectiveMode !== 'lexical') {
      try {
        vector = await this.vectorSearch(query, provider, opts)
      } catch (error) {
        throw new SearchError('vector', 'Vector retrieval failed', {}, error)
      }
      tVector = performance.now()
    }

    // --- Rank fusion ---
    let fused: FusedCandidate[]
    try {
      // Lists already reflect the effective mode (unused lists are empty).
      fused = fuse(opts.fusion, lexical, vector, opts.candidateK)
    } catch (error) {
      throw new SearchError('fusion', 'Rank fusion failed', {}, error)
    }
    const tFusion = performance.now()

    // --- Optional reranking ---
    let rerankApplied: string | null = null
    let rerankScores = new Map<string, { score: number; originalPosition: number }>()
    let finalOrder = fused.slice(0, opts.candidateK)
    if (opts.reranker !== undefined && fused.length > 0) {
      try {
        const head = fused.slice(0, Math.min(opts.rerankK, fused.length))
        const contents = this.store.getChunksByIds(head.map((c) => c.chunkId))
        const candidates = head
          .map((candidate) => {
            const chunk = contents.find((c) => c.id === candidate.chunkId)
            return chunk === undefined
              ? null
              : { chunkId: candidate.chunkId, content: chunk.content }
          })
          .filter((c): c is { chunkId: string; content: string } => c !== null)
        const reranked = await opts.reranker.rerank(query, candidates)
        const scored = [...reranked].sort(
          (a, b) => b.score - a.score || (a.chunkId < b.chunkId ? -1 : 1)
        )
        rerankScores = new Map(
          scored.map((candidate) => [
            candidate.chunkId,
            {
              score: candidate.score,
              originalPosition: fused.findIndex((f) => f.chunkId === candidate.chunkId),
            },
          ])
        )
        rerankApplied = opts.reranker.id
        const rerankedIds = new Set(scored.map((c) => c.chunkId))
        const headIds = new Set(head.map((c) => c.chunkId))
        finalOrder = [
          ...scored.map((c) => fused.find((f) => f.chunkId === c.chunkId)),
          ...fused.filter((f) => headIds.has(f.chunkId) === false),
        ].filter((c): c is FusedCandidate => c !== undefined)
        if (rerankedIds.size === 0) notes.push('reranker returned no scores; fused order kept')
      } catch (error) {
        throw new SearchError('rerank', 'Reranking failed', { reranker: opts.reranker.id }, error)
      }
    }
    const tRerank = performance.now()

    // --- Result formatting ---
    const hits = this.formatHits(finalOrder, opts, rerankScores)

    const corpus = this.store.bm25CorpusStats()
    const debug: SearchDebug | null = opts.debug
      ? {
          normalizedQuery,
          tokens,
          mode: opts.mode,
          effectiveMode,
          lexicalCandidates: lexical.length,
          vectorCandidates: vector.length,
          fusedCandidates: fused.length,
          rerankApplied,
          timings: {
            normalizationMs: ms(t0, tNormalization),
            lexicalMs: ms(tNormalization, tLexical),
            vectorMs: ms(tLexical, tVector),
            fusionMs: ms(tVector, tFusion),
            rerankMs: ms(tFusion, tRerank),
            totalMs: ms(t0, tRerank),
          },
          bm25: {
            k1: this.bm25.k1,
            b: this.bm25.b,
            documents: corpus.documents,
            avgDocLength: corpus.avgDocLength,
          },
          notes,
        }
      : null

    return { query, hits, debug }
  }

  /** Lexical BM25 retrieval over the inverted index. */
  private lexicalSearch(
    tokens: readonly string[],
    opts: ResolvedOptions,
    _notes: string[]
  ): Array<{ chunkId: string; score: number }> {
    if (tokens.length === 0) return []
    const corpus = this.store.bm25CorpusStats()
    if (corpus.documents === 0) return []
    const dfs = this.store.documentFrequencies([...new Set(tokens)])
    const weighted = tokens.map((term) => {
      const df = dfs.get(term) ?? 0
      return {
        term,
        idf: inverseDocumentFrequency({
          documentCount: corpus.documents,
          documentFrequency: df,
          averageDocumentLength: corpus.avgDocLength,
          documentLength: 0,
        }),
      }
    })
    const filter = opts.filter
    return this.store.bm25Search(
      weighted,
      {
        k1: this.bm25.k1,
        b: this.bm25.b,
        avgDocLength: corpus.avgDocLength,
        limit: opts.candidateK,
      },
      filter
    )
  }

  /** Exact brute-force vector retrieval (cosine). */
  private async vectorSearch(
    query: string,
    provider: EmbeddingProvider | undefined,
    opts: ResolvedOptions
  ): Promise<Array<{ chunkId: string; score: number }>> {
    if (provider === undefined) return []
    const [queryVector] = await provider.embed([query])
    if (queryVector === undefined || queryVector.length !== provider.dim) {
      throw new EmbeddingProviderError('Query embedding has wrong dimensionality', {
        id: provider.id,
        expected: provider.dim,
        received: queryVector?.length ?? 0,
      })
    }
    const stored = this.store.loadVectors(provider.id, provider.dim, opts.filter)
    const scored = stored.map(({ chunkId, vector }) => ({
      chunkId,
      score: cosineSimilarity(queryVector, vector),
    }))
    scored.sort((a, b) => b.score - a.score || (a.chunkId < b.chunkId ? -1 : 1))
    return scored.slice(0, opts.candidateK)
  }

  /** Turn fused candidates into search hits (handling parent granularity). */
  private formatHits(
    fused: readonly FusedCandidate[],
    opts: ResolvedOptions,
    rerankScores: Map<string, { score: number; originalPosition: number }>
  ): SearchHit[] {
    if (fused.length === 0) return []
    if (opts.granularity === 'child') {
      const rows = this.store.getChunksByIds(fused.map((c) => c.chunkId))
      const byId = new Map(rows.map((row) => [row.id, row]))
      const hits: SearchHit[] = []
      for (const candidate of fused) {
        const row = byId.get(candidate.chunkId)
        if (row === undefined) continue
        const rerank = rerankScores.get(candidate.chunkId)
        hits.push(this.toHit(row, candidate, rerank, row.id, opts))
      }
      return hits.slice(0, opts.topK)
    }

    // Parent granularity: dedupe by parent, keep the best child per parent.
    const childRows = this.store.getChunksByIds(fused.map((c) => c.chunkId))
    const childById = new Map(childRows.map((row) => [row.id, row]))
    const parentIds: string[] = []
    const seenParents = new Set<string>()
    const pairs: Array<{ parentId: string; child: StoredChunk; candidate: FusedCandidate }> = []
    for (const candidate of fused) {
      const child = childById.get(candidate.chunkId)
      if (child === undefined || child.parentId === null) continue
      if (seenParents.has(child.parentId)) continue
      seenParents.add(child.parentId)
      parentIds.push(child.parentId)
      pairs.push({ parentId: child.parentId, child, candidate })
    }
    const parentRows = this.store.getChunksByIds(parentIds)
    const parentById = new Map(parentRows.map((row) => [row.id, row]))
    const hits: SearchHit[] = []
    for (const { parentId, child, candidate } of pairs) {
      const row = parentById.get(parentId)
      if (row === undefined) continue
      const rerank = rerankScores.get(child.id)
      hits.push(this.toHit(row, candidate, rerank, child.id, opts))
    }
    return hits.slice(0, opts.topK)
  }

  private toHit(
    row: StoredChunk,
    candidate: FusedCandidate,
    rerank: { score: number; originalPosition: number } | undefined,
    matchedChildId: string,
    opts: ResolvedOptions
  ): SearchHit {
    const rerankerId = opts.reranker?.id ?? null
    return {
      chunkId: row.id,
      parentId: row.parentId,
      matchedChildId,
      documentId: row.documentId,
      source: row.source,
      title: row.title,
      content: row.content,
      charStart: row.charStart,
      charEnd: row.charEnd,
      score: rerank !== undefined ? rerank.score : candidate.fusedScore,
      chunkMetadata: row.metadata,
      documentMetadata: row.documentMetadata,
      explanation: opts.explain
        ? {
            lexical: candidate.lexical,
            vector: candidate.vector,
            fusion: {
              kind: opts.fusion.kind,
              score: candidate.fusedScore,
              lexicalContribution: candidate.lexicalContribution,
              vectorContribution: candidate.vectorContribution,
            },
            rerank:
              rerank !== undefined && rerankerId !== null
                ? { id: rerankerId, score: rerank.score, originalPosition: rerank.originalPosition }
                : null,
          }
        : null,
    }
  }

  // -------------------------------------------------------------------------
  // Introspection
  // -------------------------------------------------------------------------

  /** Database/engine status snapshot. */
  status(): EngineStatus {
    this.assertOpen()
    const stats = this.store.stats()
    return {
      databasePath: this.databasePath,
      schemaVersion: stats.schemaVersion,
      documents: stats.documents,
      parentChunks: stats.parentChunks,
      childChunks: stats.childChunks,
      indexedTokens: stats.indexedTokens,
      distinctTerms: stats.distinctTerms,
      embeddings: this.store.embeddingModels(),
      cacheEntries: stats.cacheEntries,
      sqliteVersion: this.store.sqliteVersion(),
    }
  }

  /** Close the engine (and its database connection). Idempotent. */
  close(): void {
    if (this.closed) return
    this.closed = true
    this.store.close()
  }

  private assertOpen(): void {
    if (this.closed) {
      throw new ConfigurationError('Engine is closed')
    }
  }

  private countTokens(content: string): number {
    return tokenize(normalizeText(content, this.normalization), resolveStopwords(this.tokenizer))
      .length
  }

  private postings(content: string): Map<string, number> {
    const tokens = tokenize(
      normalizeText(content, this.normalization),
      resolveStopwords(this.tokenizer)
    )
    const tf = new Map<string, number>()
    for (const token of tokens) {
      tf.set(token, (tf.get(token) ?? 0) + 1)
    }
    return tf
  }

  private resolveOptions(options: SearchOptions): ResolvedOptions {
    const merged: SearchOptions = { ...DEFAULT_SEARCH_OPTIONS, ...this.searchDefaults }
    for (const [key, value] of Object.entries(options)) {
      if (value !== undefined) {
        ;(merged as Record<string, unknown>)[key] = value
      }
    }
    const topK = merged.topK ?? DEFAULT_SEARCH_OPTIONS.topK
    const candidateK = merged.candidateK ?? DEFAULT_SEARCH_OPTIONS.candidateK
    const rerankK = merged.rerankK ?? DEFAULT_SEARCH_OPTIONS.rerankK
    if (!Number.isInteger(topK) || topK < 1)
      throw new ConfigurationError('topK must be an integer >= 1', { topK })
    if (!Number.isInteger(candidateK) || candidateK < 1)
      throw new ConfigurationError('candidateK must be an integer >= 1', { candidateK })
    if (!Number.isInteger(rerankK) || rerankK < 1)
      throw new ConfigurationError('rerankK must be an integer >= 1', { rerankK })
    const granularity = merged.granularity ?? 'child'
    if (granularity !== 'child' && granularity !== 'parent') {
      throw new ConfigurationError(
        `granularity must be 'child' or 'parent', got ${JSON.stringify(granularity)}`
      )
    }
    const mode = merged.mode ?? 'auto'
    if (mode !== 'auto' && mode !== 'lexical' && mode !== 'vector' && mode !== 'hybrid') {
      throw new ConfigurationError(
        `mode must be auto|lexical|vector|hybrid, got ${JSON.stringify(mode)}`
      )
    }
    return {
      topK,
      candidateK,
      rerankK,
      granularity,
      mode,
      filter: merged.filter,
      fusion: merged.fusion ?? DEFAULT_SEARCH_OPTIONS.fusion,
      reranker: merged.reranker,
      explain: merged.explain ?? true,
      debug: merged.debug ?? false,
    }
  }
}

/** Fully resolved search options. */
interface ResolvedOptions {
  topK: number
  candidateK: number
  rerankK: number
  granularity: 'child' | 'parent'
  mode: RetrievalMode
  filter: MetadataFilter | undefined
  fusion: NonNullable<SearchOptions['fusion']>
  reranker: SearchOptions['reranker']
  explain: boolean
  debug: boolean
}

/** Create a retrieval engine over a local SQLite database. */
export function createEngine(config: EngineConfig): HybridRetrievalEngine {
  return new HybridRetrievalEngine(config)
}

function ms(from: number, to: number): number {
  return Math.round((to - from) * 1000) / 1000
}
