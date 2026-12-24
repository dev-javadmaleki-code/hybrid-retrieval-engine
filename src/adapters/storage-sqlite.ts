/**
 * SQLite-backed storage: documents, chunks, the BM25 inverted index, vector
 * blobs, and the persistent embedding cache.
 *
 * Uses Node's built-in `node:sqlite` (DatabaseSync) — zero native
 * dependencies. Note that `node:sqlite` is experimental on Node 22 (it emits
 * an `ExperimentalWarning`); it runs without warnings on Node 24+. See
 * docs/DECISIONS.md.
 *
 * Vector storage keeps embeddings as Float32 BLOBs and performs exact
 * brute-force cosine similarity in TypeScript (see docs/DECISIONS.md for the
 * rationale). The engine works fully in lexical-only mode when no embeddings
 * exist.
 *
 * @module
 */

import { createHash } from 'node:crypto'
import { DatabaseSync } from 'node:sqlite'

import { FilterError, StorageError } from '../core/errors.js'
import type {
  Chunk,
  FilterExpression,
  Metadata,
  MetadataFilter,
  MetadataScalar,
} from '../core/types.js'

/** Current schema version. */
const SCHEMA_VERSION = 1

const SCHEMA_SQL = `
CREATE TABLE IF NOT EXISTS schema_info (
  key TEXT PRIMARY KEY,
  value TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS documents (
  id TEXT PRIMARY KEY,
  source TEXT NOT NULL,
  source_kind TEXT NOT NULL,
  title TEXT,
  metadata TEXT NOT NULL,
  content_hash TEXT NOT NULL,
  created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS chunks (
  id TEXT PRIMARY KEY,
  document_id TEXT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
  parent_id TEXT REFERENCES chunks(id) ON DELETE SET NULL,
  ordinal INTEGER NOT NULL,
  content TEXT NOT NULL,
  char_start INTEGER NOT NULL,
  char_end INTEGER NOT NULL,
  token_count INTEGER NOT NULL,
  is_parent INTEGER NOT NULL DEFAULT 0,
  metadata TEXT NOT NULL,
  UNIQUE (document_id, ordinal)
);
CREATE INDEX IF NOT EXISTS chunks_document_idx ON chunks(document_id);
CREATE INDEX IF NOT EXISTS chunks_parent_idx ON chunks(parent_id);

CREATE TABLE IF NOT EXISTS terms (
  term TEXT NOT NULL,
  chunk_id TEXT NOT NULL REFERENCES chunks(id) ON DELETE CASCADE,
  tf INTEGER NOT NULL,
  PRIMARY KEY (term, chunk_id)
) WITHOUT ROWID;

CREATE TABLE IF NOT EXISTS embeddings (
  chunk_id TEXT NOT NULL REFERENCES chunks(id) ON DELETE CASCADE,
  model_id TEXT NOT NULL,
  dim INTEGER NOT NULL,
  content_hash TEXT NOT NULL,
  vector BLOB NOT NULL,
  created_at TEXT NOT NULL,
  PRIMARY KEY (chunk_id, model_id)
);

CREATE TABLE IF NOT EXISTS embedding_cache (
  cache_key TEXT PRIMARY KEY,
  model_id TEXT NOT NULL,
  content_hash TEXT NOT NULL,
  dim INTEGER NOT NULL,
  vector BLOB NOT NULL,
  created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS embedding_cache_model_idx ON embedding_cache(model_id);
`

/** A stored chunk row joined with its document fields. */
export interface StoredChunk {
  id: string
  documentId: string
  parentId: string | null
  ordinal: number
  content: string
  charStart: number
  charEnd: number
  tokenCount: number
  isParent: boolean
  metadata: Metadata
  source: string
  title: string | null
  documentMetadata: Metadata
}

/** A document row. */
export interface StoredDocument {
  id: string
  source: string
  sourceKind: string
  title: string | null
  metadata: Metadata
  contentHash: string
  createdAt: string
}

/** Compiled metadata filter: SQL fragment + bound parameters. */
interface CompiledFilter {
  readonly sql: string
  readonly params: Array<string | number | null>
}

const EMPTY_FILTER: CompiledFilter = { sql: '', params: [] }

/** Valid metadata field name (after any `doc.` prefix): JSON-path-safe. */
const FIELD_NAME_PATTERN = /^[A-Za-z0-9][A-Za-z0-9 _.-]*$/

/**
 * Compile a metadata filter into a SQL predicate over the `chunks` (`c`) and
 * `documents` (`d`) tables. Fields prefixed with `doc.` target document
 * metadata; unprefixed fields target chunk metadata. Values are bound as
 * parameters — never interpolated — and field names are validated and quoted
 * inside the JSON path.
 */
export function compileFilter(filter: MetadataFilter): CompiledFilter {
  const conditions: string[] = []
  const params: Array<string | number | null> = []

  for (const [field, expression] of Object.entries(filter)) {
    const isDocumentField = field.startsWith('doc.')
    const name = isDocumentField ? field.slice(4) : field
    if (!FIELD_NAME_PATTERN.test(name)) {
      throw new FilterError(
        `Invalid metadata field name: ${JSON.stringify(name)}. ` +
          'Allowed: letters, digits, space, underscore, dash, dot (after an optional "doc." prefix).'
      )
    }
    const target = `json_extract(${isDocumentField ? 'd' : 'c'}.metadata, '$."${name}"')`
    conditions.push(...compileField(name, target, expression, params))
  }
  if (conditions.length === 0) return EMPTY_FILTER
  return { sql: ` AND ${conditions.join(' AND ')}`, params }
}

function compileField(
  name: string,
  target: string,
  expression: MetadataFilter[string],
  params: Array<string | number | null>
): string[] {
  const conditions: string[] = []

  // Array value: containment semantics (matches $contains on arrays).
  if (Array.isArray(expression)) {
    return compileContains(name, target, expression as ReadonlyArray<MetadataScalar>, params)
  }

  // Operator expression: an object with $-prefixed keys.
  const isOperatorExpression =
    expression !== null && typeof expression === 'object' && !Array.isArray(expression)
  if (!isOperatorExpression) {
    return [compileComparison(target, '=', expression as MetadataScalar, params)]
  }

  const ops = expression as FilterExpression
  const entries = Object.entries(ops)
  if (entries.length === 0) {
    throw new FilterError(`Filter on field "${name}" is empty (no operators)`)
  }
  for (const [op, value] of entries) {
    switch (op) {
      case '$eq':
        conditions.push(compileComparison(target, '=', value as MetadataScalar, params))
        break
      case '$ne':
        conditions.push(compileComparison(target, '!=', value as MetadataScalar, params))
        break
      case '$gt':
        conditions.push(compileComparison(target, '>', value as MetadataScalar, params))
        break
      case '$gte':
        conditions.push(compileComparison(target, '>=', value as MetadataScalar, params))
        break
      case '$lt':
        conditions.push(compileComparison(target, '<', value as MetadataScalar, params))
        break
      case '$lte':
        conditions.push(compileComparison(target, '<=', value as MetadataScalar, params))
        break
      case '$in': {
        const values = value as ReadonlyArray<MetadataScalar>
        if (!Array.isArray(values) || values.length === 0) {
          throw new FilterError(`$in on field "${name}" requires a non-empty array`)
        }
        const placeholders = values.map(() => '?').join(', ')
        for (const v of values) params.push(toSqlScalar(v))
        conditions.push(`${target} IN (${placeholders})`)
        break
      }
      case '$exists':
        conditions.push(value === false ? `${target} IS NULL` : `${target} IS NOT NULL`)
        break
      case '$contains':
        conditions.push(...compileContains(name, target, value as MetadataScalar, params))
        break
      default:
        throw new FilterError(
          `Unknown filter operator "${op}" on field "${name}". ` +
            'Supported: $eq, $ne, $gt, $gte, $lt, $lte, $in, $exists, $contains.'
        )
    }
  }
  return conditions
}

function compileContains(
  name: string,
  target: string,
  value: ReadonlyArray<MetadataScalar> | MetadataScalar,
  params: Array<string | number | null>
): string[] {
  if (Array.isArray(value)) {
    if (value.length === 0) {
      throw new FilterError(`Array filter on field "${name}" is empty`)
    }
    // Field contains any of the given elements. json_each over a scalar
    // yields that scalar itself, so containment falls back to equality on
    // non-array fields (documented behaviour).
    const conditions = value.map((v) => {
      params.push(toSqlScalar(v))
      return `EXISTS (SELECT 1 FROM json_each(${target}) je WHERE je.value = ?)`
    })
    return [conditions.length === 1 ? conditions[0]! : `(${conditions.join(' OR ')})`]
  }
  if (typeof value === 'string') {
    params.push(escapeLike(value))
    return [`${target} LIKE '%' || ? || '%' ESCAPE '\\'`]
  }
  // Scalar containment on a non-string value: equality.
  return [compileComparison(target, '=', value as MetadataScalar, params)]
}

function compileComparison(
  target: string,
  operator: string,
  value: MetadataScalar,
  params: Array<string | number | null>
): string {
  if (value === null) {
    return operator === '=' ? `${target} IS NULL` : `${target} IS NOT NULL`
  }
  params.push(toSqlScalar(value))
  return `${target} ${operator} ?`
}

/** Map a metadata scalar to a SQLite scalar (booleans → 0/1, like json_extract). */
function toSqlScalar(value: MetadataScalar): string | number | null {
  if (value === null) return null
  if (typeof value === 'boolean') return value ? 1 : 0
  return value
}

/** Escape LIKE wildcards in a user-supplied pattern. */
function escapeLike(value: string): string {
  return value.replace(/[\\%_]/g, (ch) => `\\${ch}`)
}

function parseMetadata(json: string): Metadata {
  return JSON.parse(json) as Metadata
}

function rowToChunk(row: Record<string, unknown>): StoredChunk {
  return {
    id: row.id as string,
    documentId: row.document_id as string,
    parentId: (row.parent_id as string | null) ?? null,
    ordinal: row.ordinal as number,
    content: row.content as string,
    charStart: row.char_start as number,
    charEnd: row.char_end as number,
    tokenCount: row.token_count as number,
    isParent: row.is_parent === 1,
    metadata: parseMetadata(row.metadata as string),
    source: row.source as string,
    title: (row.title as string | null) ?? null,
    documentMetadata: parseMetadata(row.doc_metadata as string),
  }
}

/**
 * Local SQLite persistence for the retrieval engine. All statements are
 * prepared once and reused; document replacement cascades to chunks, terms,
 * and embeddings.
 */
export class SqliteStore {
  private readonly db: DatabaseSync
  private readonly statements: Map<string, import('node:sqlite').StatementSync> = new Map()
  private closed = false

  constructor(path: string) {
    try {
      this.db = new DatabaseSync(path)
      if (path !== ':memory:') {
        this.db.exec('PRAGMA journal_mode = WAL;')
      }
      this.db.exec('PRAGMA foreign_keys = ON;')
      this.db.exec(SCHEMA_SQL)
      const row = this.db
        .prepare('SELECT value FROM schema_info WHERE key = ?')
        .get('schema_version') as { value: string } | undefined
      if (row === undefined) {
        this.db
          .prepare('INSERT INTO schema_info (key, value) VALUES (?, ?)')
          .run('schema_version', String(SCHEMA_VERSION))
      } else if (Number(row.value) !== SCHEMA_VERSION) {
        throw new StorageError('Unsupported database schema version', {
          found: Number(row.value),
          expected: SCHEMA_VERSION,
        })
      }
    } catch (error) {
      if (error instanceof StorageError) throw error
      throw new StorageError('Failed to open or initialize SQLite database', { path }, error)
    }
  }

  /** Close the underlying database connection. Idempotent. */
  close(): void {
    if (this.closed) return
    this.closed = true
    this.db.close()
  }

  /** SQLite library version (for status output). */
  sqliteVersion(): string {
    const row = this.prepare('SELECT sqlite_version() AS v').get() as { v: string }
    return row.v
  }

  private prepare(sql: string): import('node:sqlite').StatementSync {
    let statement = this.statements.get(sql)
    if (statement === undefined) {
      statement = this.db.prepare(sql)
      this.statements.set(sql, statement)
    }
    return statement
  }

  // -------------------------------------------------------------------------
  // Documents
  // -------------------------------------------------------------------------

  /** Insert or replace a document. Returns true when an existing id was replaced. */
  upsertDocument(document: StoredDocument): boolean {
    const existing = this.prepare('SELECT 1 AS x FROM documents WHERE id = ?').get(document.id)
    if (existing !== undefined) {
      // ON DELETE CASCADE removes chunks → terms + embeddings.
      this.prepare('DELETE FROM documents WHERE id = ?').run(document.id)
    }
    this.prepare(
      `INSERT INTO documents (id, source, source_kind, title, metadata, content_hash, created_at)
       VALUES (?, ?, ?, ?, ?, ?, ?)`
    ).run(
      document.id,
      document.source,
      document.sourceKind,
      document.title,
      JSON.stringify(document.metadata),
      document.contentHash,
      document.createdAt
    )
    return existing !== undefined
  }

  getDocument(id: string): StoredDocument | null {
    const row = this.prepare(
      'SELECT id, source, source_kind, title, metadata, content_hash, created_at FROM documents WHERE id = ?'
    ).get(id) as Record<string, unknown> | undefined
    if (row === undefined) return null
    return {
      id: row.id as string,
      source: row.source as string,
      sourceKind: row.source_kind as string,
      title: (row.title as string | null) ?? null,
      metadata: parseMetadata(row.metadata as string),
      contentHash: row.content_hash as string,
      createdAt: row.created_at as string,
    }
  }

  /** Remove a document by id (cascades). Returns true when a document existed. */
  removeDocument(id: string): boolean {
    const result = this.prepare('DELETE FROM documents WHERE id = ?').run(id)
    return result.changes > 0
  }

  countDocuments(): number {
    const row = this.prepare('SELECT COUNT(*) AS n FROM documents').get() as { n: number | bigint }
    return Number(row.n)
  }

  // -------------------------------------------------------------------------
  // Chunks + terms
  // -------------------------------------------------------------------------

  /**
   * Insert chunks (children of the same document) and their term postings in
   * one transaction.
   *
   * @param chunks Chunks in document order.
   * @param postings Term → tf map per child chunk (parallel array; entries may
   * be null for parents).
   */
  insertChunks(
    chunks: readonly Chunk[],
    postings: ReadonlyArray<Map<string, number> | null>
  ): void {
    if (chunks.length !== postings.length) {
      throw new StorageError('chunks and postings length mismatch', {
        chunks: chunks.length,
        postings: postings.length,
      })
    }
    this.db.exec('BEGIN')
    try {
      const insertChunk = this.prepare(
        `INSERT INTO chunks (id, document_id, parent_id, ordinal, content, char_start, char_end, token_count, is_parent, metadata)
         VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)`
      )
      const insertTerm = this.prepare('INSERT INTO terms (term, chunk_id, tf) VALUES (?, ?, ?)')
      for (let i = 0; i < chunks.length; i++) {
        const chunk = chunks[i]
        const posting = postings[i]
        if (chunk === undefined || posting === undefined) continue
        insertChunk.run(
          chunk.id,
          chunk.documentId,
          chunk.parentId,
          chunk.ordinal,
          chunk.content,
          chunk.charStart,
          chunk.charEnd,
          chunk.tokenCount,
          chunk.isParent ? 1 : 0,
          JSON.stringify(chunk.metadata)
        )
        if (!chunk.isParent && posting !== null) {
          for (const [term, tf] of posting) {
            insertTerm.run(term, chunk.id, tf)
          }
        }
      }
      this.db.exec('COMMIT')
    } catch (error) {
      this.db.exec('ROLLBACK')
      throw new StorageError('Failed to insert chunks', { count: chunks.length }, error)
    }
  }

  /** Fetch chunks by id (any kind), joined with document fields. */
  getChunksByIds(ids: readonly string[]): StoredChunk[] {
    if (ids.length === 0) return []
    const placeholders = ids.map(() => '?').join(', ')
    const rows = this.prepare(
      `SELECT c.id, c.document_id, c.parent_id, c.ordinal, c.content, c.char_start, c.char_end,
              c.token_count, c.is_parent, c.metadata,
              d.source, d.title, d.metadata AS doc_metadata
       FROM chunks c JOIN documents d ON d.id = c.document_id
       WHERE c.id IN (${placeholders})`
    ).all(...ids) as Array<Record<string, unknown>>
    const byId = new Map(rows.map((row) => [row.id as string, rowToChunk(row)]))
    // Preserve caller order.
    return ids.map((id) => byId.get(id)).filter((c): c is StoredChunk => c !== undefined)
  }

  /** Child chunks that do not yet have a valid embedding for `modelId`. */
  pendingEmbeddingChunks(
    modelId: string
  ): Array<{ id: string; content: string; contentHash: string }> {
    const rows = this.prepare(
      `SELECT c.id AS id, c.content AS content
       FROM chunks c
       WHERE c.is_parent = 0 AND NOT EXISTS (
         SELECT 1 FROM embeddings e WHERE e.chunk_id = c.id AND e.model_id = ?
       )
       ORDER BY c.document_id, c.ordinal`
    ).all(modelId) as Array<Record<string, unknown>>
    return rows.map((row) => ({
      id: row.id as string,
      content: row.content as string,
      contentHash: hashContent(row.content as string),
    }))
  }

  /** Store an embedding for a chunk under a model. */
  upsertEmbedding(
    chunkId: string,
    modelId: string,
    dim: number,
    contentHash: string,
    vector: Float32Array
  ): void {
    this.prepare(
      `INSERT INTO embeddings (chunk_id, model_id, dim, content_hash, vector, created_at)
       VALUES (?, ?, ?, ?, ?, ?)
       ON CONFLICT (chunk_id, model_id) DO UPDATE SET
         dim = excluded.dim, content_hash = excluded.content_hash,
         vector = excluded.vector, created_at = excluded.created_at`
    ).run(chunkId, modelId, dim, contentHash, toBlob(vector), new Date().toISOString())
  }

  /** Number of embeddings stored for a model (0 when the model is unknown). */
  countEmbeddings(modelId: string): number {
    const row = this.prepare('SELECT COUNT(*) AS n FROM embeddings WHERE model_id = ?').get(
      modelId
    ) as { n: number | bigint }
    return Number(row.n)
  }

  // -------------------------------------------------------------------------
  // Embedding cache (content-hash keyed, persistent)
  // -------------------------------------------------------------------------

  /** Look up a cached embedding. Returns null on miss. */
  cacheLookup(modelId: string, contentHash: string): { dim: number; vector: Float32Array } | null {
    const key = cacheKey(modelId, contentHash)
    const row = this.prepare('SELECT dim, vector FROM embedding_cache WHERE cache_key = ?').get(
      key
    ) as { dim: number; vector: Uint8Array } | undefined
    if (row === undefined) return null
    return { dim: row.dim, vector: fromBlob(row.vector) }
  }

  /** Store a cache entry (overwrite allowed). */
  cacheStore(modelId: string, contentHash: string, dim: number, vector: Float32Array): void {
    this.prepare(
      `INSERT INTO embedding_cache (cache_key, model_id, content_hash, dim, vector, created_at)
       VALUES (?, ?, ?, ?, ?, ?)
       ON CONFLICT (cache_key) DO UPDATE SET
         dim = excluded.dim, vector = excluded.vector, created_at = excluded.created_at`
    ).run(
      cacheKey(modelId, contentHash),
      modelId,
      contentHash,
      dim,
      toBlob(vector),
      new Date().toISOString()
    )
  }

  /** Invalidate cache entries; all constraints optional. */
  cacheInvalidate(criteria: { modelId?: string; contentHash?: string }): number {
    const conditions: string[] = []
    const params: Array<string> = []
    if (criteria.modelId !== undefined) {
      conditions.push('model_id = ?')
      params.push(criteria.modelId)
    }
    if (criteria.contentHash !== undefined) {
      conditions.push('content_hash = ?')
      params.push(criteria.contentHash)
    }
    if (conditions.length === 0) {
      const result = this.prepare('DELETE FROM embedding_cache').run()
      return Number(result.changes)
    }
    const result = this.prepare(
      `DELETE FROM embedding_cache WHERE ${conditions.join(' AND ')}`
    ).run(...params)
    return Number(result.changes)
  }

  countCacheEntries(): number {
    const row = this.prepare('SELECT COUNT(*) AS n FROM embedding_cache').get() as {
      n: number | bigint
    }
    return Number(row.n)
  }

  // -------------------------------------------------------------------------
  // Retrieval
  // -------------------------------------------------------------------------

  /** Corpus-wide BM25 statistics over indexed (child) chunks. */
  bm25CorpusStats(): { documents: number; avgDocLength: number } {
    const row = this.prepare(
      'SELECT COUNT(*) AS n, COALESCE(AVG(token_count), 0) AS avgdl FROM chunks WHERE is_parent = 0'
    ).get() as { n: number | bigint; avgdl: number }
    return { documents: Number(row.n), avgDocLength: row.avgdl }
  }

  /** Corpus-wide document frequency for each query term. */
  documentFrequencies(terms: readonly string[]): Map<string, number> {
    if (terms.length === 0) return new Map()
    const placeholders = terms.map(() => '?').join(', ')
    const rows = this.prepare(
      `SELECT term, COUNT(DISTINCT chunk_id) AS df FROM terms WHERE term IN (${placeholders}) GROUP BY term`
    ).all(...terms) as Array<{ term: string; df: number | bigint }>
    return new Map(rows.map((row) => [row.term, Number(row.df)]))
  }

  /**
   * Run a BM25 query: sum of per-term Okapi contributions per chunk, filtered
   * by the metadata filter, ranked by score. `weightedTerms` pairs each term
   * with its precomputed idf.
   */
  bm25Search(
    weightedTerms: ReadonlyArray<{ term: string; idf: number }>,
    params: { k1: number; b: number; avgDocLength: number; limit: number },
    filter?: MetadataFilter
  ): Array<{ chunkId: string; score: number }> {
    if (weightedTerms.length === 0) return []
    const compiled = filter === undefined ? EMPTY_FILTER : compileFilter(filter)
    const values = weightedTerms.map(() => '(?, ?)').join(', ')
    const sql = `
      WITH q(term, idf) AS (VALUES ${values})
      SELECT t.chunk_id AS chunk_id,
             SUM(q.idf * (t.tf * (? + 1)) / (t.tf + ? * (1 - ? + ? * c.token_count / ?))) AS score
      FROM terms t
      JOIN q ON q.term = t.term
      JOIN chunks c ON c.id = t.chunk_id
      JOIN documents d ON d.id = c.document_id
      WHERE c.is_parent = 0${compiled.sql}
      GROUP BY t.chunk_id
      ORDER BY score DESC
      LIMIT ?`
    const bindParams: Array<string | number | null> = []
    for (const { term, idf } of weightedTerms) bindParams.push(term, idf)
    bindParams.push(params.k1, params.k1, params.b, params.b, params.avgDocLength)
    // Filter parameters bind between the WHERE placeholders and LIMIT.
    bindParams.push(...compiled.params)
    bindParams.push(params.limit)
    const rows = this.prepare(sql).all(...bindParams) as Array<{
      chunk_id: string
      score: number
    }>
    return rows.map((row) => ({ chunkId: row.chunk_id, score: row.score }))
  }

  /**
   * Load all embeddings of a model whose chunks pass the filter. Cosine
   * scoring happens in TypeScript (exact brute-force; see docs/DECISIONS.md).
   */
  loadVectors(
    modelId: string,
    dim: number,
    filter?: MetadataFilter
  ): Array<{ chunkId: string; vector: Float32Array }> {
    const compiled = filter === undefined ? EMPTY_FILTER : compileFilter(filter)
    const rows = this.prepare(
      `SELECT e.chunk_id AS chunk_id, e.vector AS vector
       FROM embeddings e
       JOIN chunks c ON c.id = e.chunk_id
       JOIN documents d ON d.id = c.document_id
       WHERE e.model_id = ? AND e.dim = ? AND c.is_parent = 0${compiled.sql}`
    ).all(modelId, dim, ...compiled.params) as Array<{ chunk_id: string; vector: Uint8Array }>
    return rows.map((row) => ({ chunkId: row.chunk_id, vector: fromBlob(row.vector) }))
  }

  /** Embeddings grouped by model id, with dims (for status). */
  embeddingModels(): Array<{ modelId: string; dim: number; count: number }> {
    const rows = this.prepare(
      'SELECT model_id, dim, COUNT(*) AS count FROM embeddings GROUP BY model_id, dim ORDER BY model_id'
    ).all() as Array<{ model_id: string; dim: number; count: number | bigint }>
    return rows.map((row) => ({ modelId: row.model_id, dim: row.dim, count: Number(row.count) }))
  }

  // -------------------------------------------------------------------------
  // Stats
  // -------------------------------------------------------------------------

  /** Aggregate storage statistics (for `status`). */
  stats(): {
    documents: number
    parentChunks: number
    childChunks: number
    indexedTokens: number
    distinctTerms: number
    cacheEntries: number
    schemaVersion: number
  } {
    const row = this.prepare(
      `SELECT
         (SELECT COUNT(*) FROM documents) AS documents,
         (SELECT COUNT(*) FROM chunks WHERE is_parent = 1) AS parent_chunks,
         (SELECT COUNT(*) FROM chunks WHERE is_parent = 0) AS child_chunks,
         (SELECT COALESCE(SUM(tf), 0) FROM terms) AS indexed_tokens,
         (SELECT COUNT(DISTINCT term) FROM terms) AS distinct_terms,
         (SELECT COUNT(*) FROM embedding_cache) AS cache_entries,
         (SELECT CAST(value AS INTEGER) FROM schema_info WHERE key = 'schema_version') AS schema_version`
    ).get() as Record<string, number | bigint>
    return {
      documents: Number(row.documents ?? 0),
      parentChunks: Number(row.parent_chunks ?? 0),
      childChunks: Number(row.child_chunks ?? 0),
      indexedTokens: Number(row.indexed_tokens ?? 0),
      distinctTerms: Number(row.distinct_terms ?? 0),
      cacheEntries: Number(row.cache_entries ?? 0),
      schemaVersion: Number(row.schema_version ?? SCHEMA_VERSION),
    }
  }
}

/** Deterministic content hash used for cache identity and invalidation. */
export function hashContent(content: string): string {
  return createHash('sha256').update(content, 'utf8').digest('hex')
}

/** Encode a Float32Array as a SQLite BLOB. */
function toBlob(vector: Float32Array): Uint8Array {
  return new Uint8Array(vector.buffer, vector.byteOffset, vector.byteLength)
}

/** Decode a SQLite BLOB as a Float32Array (copy — safe against buffer reuse). */
function fromBlob(blob: Uint8Array): Float32Array {
  const copy = new Uint8Array(blob.byteLength)
  copy.set(blob)
  return new Float32Array(copy.buffer)
}

/** Cache key: model identity + content hash — never shared across models. */
export function cacheKey(modelId: string, contentHash: string): string {
  return `${modelId}::${contentHash}`
}
