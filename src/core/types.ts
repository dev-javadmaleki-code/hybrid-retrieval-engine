/**
 * Public type surface of hybrid-retrieval-engine.
 *
 * @module
 */

// ---------------------------------------------------------------------------
// JSON metadata
// ---------------------------------------------------------------------------

/** JSON-compatible scalar value usable in document/chunk metadata and filters. */
export type MetadataScalar = string | number | boolean | null

/** JSON-compatible metadata value (scalars and arrays of scalars). */
export type MetadataValue = MetadataScalar | ReadonlyArray<MetadataScalar>

/** Document/chunk metadata bag. Keys must be non-empty strings. */
export type Metadata = Readonly<Record<string, MetadataValue>>

// ---------------------------------------------------------------------------
// Ingestion
// ---------------------------------------------------------------------------

/** Supported source formats. */
export type SourceKind = 'text' | 'markdown' | 'pdf'

/**
 * Parser output before document identity is assigned. Produced by the
 * ingestion adapters (`src/adapters/*`).
 */
export interface ParsedContent {
  /** Full plain text of the document. */
  text: string
  /** Layout-aware sections tiling `text`. */
  sections: readonly DocumentSection[]
  /** Format that produced this content. */
  sourceKind: SourceKind
  /** Optional human-readable title. */
  title?: string
}

/**
 * A complete parsed document: parser output plus identity, source reference,
 * and metadata assigned by the engine.
 */
export interface ParsedDocument extends ParsedContent {
  /** Deterministic document identity (user-supplied or content hash). */
  id: string
  /** Stable document source reference (path, URI, or label). */
  source: string
  /** User-supplied metadata, stored and filterable with the `doc.` prefix. */
  metadata: Metadata
}

/** One layout-aware section of a parsed document. */
export interface DocumentSection {
  /** Section content, a contiguous slice of the document text. */
  content: string
  /** Absolute character offset of the section within the document text. */
  charStart: number
  /** Absolute end offset (exclusive). */
  charEnd: number
  /** Heading path from the document root (markdown only; may be empty). */
  headingPath: readonly string[]
  /** 1-based page number when the source carries pages (PDF only). */
  page?: number
  /** Section-level metadata merged into every chunk derived from it. */
  metadata: Metadata
}

/** Input to engine ingestion. Content is passed in; the core never reads the filesystem. */
export interface IngestionSource {
  kind: SourceKind
  /** Text content for `text`/`markdown`; raw PDF bytes for `pdf`. */
  content: string | Uint8Array
  /** Explicit document identity; defaults to a deterministic content hash. */
  id?: string
  /** Source reference shown in results; defaults to `kind:<id>`. */
  source?: string
  title?: string
  metadata?: Metadata
}

/** Result of ingesting one document. */
export interface IngestionResult {
  documentId: string
  /** Whether an existing document with the same id was replaced. */
  replaced: boolean
  /** Parent (context) chunks created. */
  parentChunks: number
  /** Leaf (retrievable) chunks created. */
  childChunks: number
  /** Chunks whose embedding was computed fresh (0 when no provider or cache-only). */
  chunksEmbedded: number
  /** Embedding-cache hits during this ingestion. */
  cacheHits: number
  /** Number of characters of source text. */
  characters: number
}

// ---------------------------------------------------------------------------
// Chunking
// ---------------------------------------------------------------------------

/** Recursive chunking configuration. */
export interface ChunkingConfig {
  /** Maximum chunk size in characters (>= 16). Default 1000. */
  chunkSize: number
  /** Maximum overlap in characters between consecutive chunks; < chunkSize. Default 120. */
  chunkOverlap: number
  /**
   * Separator preference order for recursive splitting (longest/most structural
   * first). Entries must be non-empty strings. Default markdown-ish list.
   */
  separators: readonly string[]
  /**
   * Maximum size of a parent (context) chunk in characters. Sections longer
   * than this are split into multiple parents at paragraph boundaries.
   * Default 6000.
   */
  maxParentChars: number
}

/** A chunk in memory, before persistence. */
export interface Chunk {
  /** Deterministic id (sha256 of document id + position). */
  id: string
  /** Owning document id. */
  documentId: string
  /** Parent chunk id, or null for parents themselves. */
  parentId: string | null
  /** 0-based position within the document (parents and children numbered jointly in document order). */
  ordinal: number
  /** Chunk content — an exact slice of the document text. */
  content: string
  /** Absolute character range within the document text (exclusive end). */
  charStart: number
  charEnd: number
  /** Number of indexed tokens (post stopword removal). */
  tokenCount: number
  /** True for parent (context) chunks. */
  isParent: boolean
  /** Chunk metadata (headings, page, kind) — filterable. */
  metadata: Metadata
}

/** Chunking outcome for one document. */
export interface ChunkingResult {
  chunks: readonly Chunk[]
  parents: number
  children: number
}

// ---------------------------------------------------------------------------
// Tokenization / normalization
// ---------------------------------------------------------------------------

/** Query and text normalization configuration. */
export interface NormalizationConfig {
  /** Apply Unicode NFKC normalization. Default true. */
  nfkc: boolean
  /** Lower-case (with a documented small set of full case folds). Default true. */
  caseFold: boolean
  /** Trim leading/trailing whitespace. Default true. */
  trim: boolean
  /** Collapse internal runs of whitespace to single spaces. Default true. */
  collapseWhitespace: boolean
}

/** Tokenizer configuration. */
export interface TokenizerConfig {
  /** Use the built-in English stopword list, or provide your own. */
  stopwords: boolean | readonly string[]
}

// ---------------------------------------------------------------------------
// Embeddings
// ---------------------------------------------------------------------------

/** Provider-independent embedding interface. */
export interface EmbeddingProvider {
  /** Stable model identity. Cache keys include it; embeddings never mix models. */
  id: string
  /** Vector dimensionality of this provider. */
  dim: number
  /** Embed a batch of texts. Order of results matches input order. */
  embed(texts: readonly string[]): Promise<Float32Array[]>
}

/** Result of embedding and indexing all pending chunks. */
export interface EmbedIndexResult {
  modelId: string
  embedded: number
  cacheHits: number
  skipped: number
}

/** Embedding cache statistics. */
export interface CacheStats {
  lookups: number
  hits: number
  misses: number
  /** Stored cache entries (all models). */
  entries: number
  /** Provider calls avoided since the engine was created. */
  providerCallsAvoided: number
  providerCallsMade: number
}

// ---------------------------------------------------------------------------
// Query pipeline
// ---------------------------------------------------------------------------

/** Metadata filter: field → value or operator expression. */
export type MetadataFilter = Readonly<Record<string, MetadataValue | FilterExpression>>

/** Operator expression over a metadata field. */
export interface FilterExpression {
  readonly $eq?: MetadataValue
  readonly $ne?: MetadataValue
  readonly $gt?: MetadataScalar
  readonly $gte?: MetadataScalar
  readonly $lt?: MetadataScalar
  readonly $lte?: MetadataScalar
  readonly $in?: ReadonlyArray<MetadataScalar>
  readonly $exists?: boolean
  readonly $contains?: MetadataScalar
}

/** Retrieval mode. */
export type RetrievalMode = 'auto' | 'lexical' | 'vector' | 'hybrid'

/** Fusion strategy. */
export type FusionStrategy =
  | { kind: 'rrf'; k?: number }
  | {
      kind: 'weighted'
      /** Weight of the lexical list (>= 0; at least one weight > 0). */
      lexicalWeight?: number
      /** Weight of the vector list (>= 0; at least one weight > 0). */
      vectorWeight?: number
    }

/** Result granularity: matched chunks, or their parent context chunks. */
export type RetrievalGranularity = 'child' | 'parent'

/** Search options (all optional; engine defaults apply). */
export interface SearchOptions {
  /** Maximum results. Default 10. */
  topK?: number
  /** Candidate list size for lexical/vector retrieval before fusion. Default 50. */
  candidateK?: number
  /** Retrieval mode. Default 'auto'. */
  mode?: RetrievalMode
  /** Metadata filter applied before retrieval (both lists). */
  filter?: MetadataFilter
  /** Fusion strategy. Default `{ kind: 'rrf', k: 60 }`. */
  fusion?: FusionStrategy
  /** Optional reranker applied to the fused top `rerankK` candidates. */
  reranker?: Reranker
  /** How many fused candidates enter reranking. Default 25. */
  rerankK?: number
  /** Return parent chunk content instead of matched child chunks. Default 'child'. */
  granularity?: RetrievalGranularity
  /** Include per-result explanations. Default true. */
  explain?: boolean
  /** Include pipeline debug info (timings, tokens, counts). Default false. */
  debug?: boolean
}

/** Per-result score breakdown. */
export interface ScoreExplanation {
  /** Lexical list entry if the chunk was retrieved lexically. */
  lexical: ListEntry | null
  /** Vector list entry if the chunk was retrieved by vector search. */
  vector: ListEntry | null
  /** Fusion method and final score. */
  fusion: {
    kind: 'rrf' | 'weighted'
    score: number
    /** Contribution of each list to the fused score. */
    lexicalContribution: number
    vectorContribution: number
  }
  /** Reranker score if a reranker ran. */
  rerank: { id: string; score: number; originalPosition: number } | null
}

/** Position of a chunk inside one retrieval list. */
export interface ListEntry {
  /** 1-based rank within the list. */
  rank: number
  /** Raw score in the list's own scale (NOT comparable across lists). */
  score: number
  /** Weighted-fusion min-max normalized score in [0, 1] (null for RRF). */
  normalized: number | null
}

/** One search hit. */
export interface SearchHit {
  /** Chunk id (child, or parent when granularity = 'parent'). */
  chunkId: string
  /** Parent chunk id when this hit is a child chunk; null for parents. */
  parentId: string | null
  /** The child chunk that actually matched (equals `chunkId` at 'child' granularity). */
  matchedChildId: string
  documentId: string
  source: string
  title: string | null
  content: string
  charStart: number
  charEnd: number
  /** Final fused score (and rerank score when applied). */
  score: number
  chunkMetadata: Metadata
  documentMetadata: Metadata
  explanation: ScoreExplanation | null
}

/** Debug info for one executed search. */
export interface SearchDebug {
  normalizedQuery: string
  tokens: readonly string[]
  mode: RetrievalMode
  /** Mode actually used ('auto' resolves against available embeddings). */
  effectiveMode: 'lexical' | 'vector' | 'hybrid'
  lexicalCandidates: number
  vectorCandidates: number
  fusedCandidates: number
  rerankApplied: string | null
  timings: {
    normalizationMs: number
    lexicalMs: number
    vectorMs: number
    fusionMs: number
    rerankMs: number
    totalMs: number
  }
  bm25: { k1: number; b: number; documents: number; avgDocLength: number }
  notes: readonly string[]
}

/** Complete search result. */
export interface SearchResult {
  query: string
  hits: readonly SearchHit[]
  debug: SearchDebug | null
}

// ---------------------------------------------------------------------------
// Reranking
// ---------------------------------------------------------------------------

/** Candidate handed to a reranker. */
export interface RerankCandidate {
  chunkId: string
  content: string
}

/** Reranker output for one candidate. */
export interface RerankedCandidate {
  chunkId: string
  /** Reranker score; higher = more relevant. Scale is reranker-specific. */
  score: number
}

/** Provider-independent reranking port. */
export interface Reranker {
  /** Stable reranker identity (surfaced in explanations/debug). */
  id: string
  /**
   * Score candidates against the query. The engine re-sorts by score
   * (descending, ties broken deterministically by chunk id).
   */
  rerank(
    query: string,
    candidates: readonly RerankCandidate[]
  ): Promise<readonly RerankedCandidate[]>
}

// ---------------------------------------------------------------------------
// BM25
// ---------------------------------------------------------------------------

/** Okapi BM25 parameters. */
export interface Bm25Config {
  /** Term-frequency saturation. Default 1.2. */
  k1: number
  /** Length-normalization strength in [0, 1]. Default 0.75. */
  b: number
}

/** Pure BM25 score components (unit-testable). */
export interface Bm25Stats {
  /** Total number of indexed chunks. */
  documentCount: number
  /** Number of chunks containing the term. */
  documentFrequency: number
  /** Average chunk token count. */
  averageDocumentLength: number
  /** Chunk token count. */
  documentLength: number
}

// ---------------------------------------------------------------------------
// Engine
// ---------------------------------------------------------------------------

/** Engine configuration. All fields optional except storage. */
export interface EngineConfig {
  /** SQLite database file path, or ':memory:'. Required. */
  storage: { path: string }
  chunking?: Partial<ChunkingConfig>
  normalization?: Partial<NormalizationConfig>
  tokenizer?: Partial<TokenizerConfig>
  bm25?: Partial<Bm25Config>
  /** Embedding provider. Omit for lexical-only operation. */
  embedding?: EmbeddingProvider
  /**
   * Embed new chunks automatically during ingestion when a provider is set.
   * Default true. When false, call `engine.embed()` explicitly.
   */
  autoEmbed?: boolean
  /** Default search options. */
  searchDefaults?: SearchOptions
}

/** Snapshot of engine/database state. */
export interface EngineStatus {
  databasePath: string
  schemaVersion: number
  documents: number
  parentChunks: number
  childChunks: number
  indexedTokens: number
  distinctTerms: number
  embeddings: ReadonlyArray<{ modelId: string; dim: number; count: number }>
  cacheEntries: number
  sqliteVersion: string
}
