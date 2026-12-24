/**
 * Document persistence for the hybrid engine.
 *
 * Two interchangeable {@link DocumentStore} implementations:
 * - {@link InMemoryStore} — a plain `Map`, always available.
 * - {@link SQLiteStore} — durable storage backed by the built-in `node:sqlite`
 *   (Node >= 22.5). The import is performed lazily inside async methods, so
 *   this module (and everything that depends on it) still loads and runs on
 *   Node 20, where `node:sqlite` does not exist.
 */

import type { DatabaseSync, StatementSync } from 'node:sqlite'
import type { Document } from './types.js'

/** Storage abstraction used by {@link HybridEngine}. */
export interface DocumentStore {
  /** Upsert documents by id (an existing id is replaced). */
  add(docs: Document[]): Promise<void>
  /** Fetch one document, or `undefined` when the id is unknown. */
  get(id: string): Promise<Document | undefined>
  /** All documents in insertion order. */
  getAll(): Promise<Document[]>
  /** Remove a document; unknown ids are a no-op. */
  remove(id: string): Promise<void>
  /** Remove every document. */
  clear(): Promise<void>
  /** Release underlying resources, when the store owns any. Optional. */
  close?(): Promise<void>
}

interface DocumentRow {
  id: string
  text: string
  metadata: string | null
}

function decodeRow(row: DocumentRow): Document {
  return {
    id: row.id,
    text: row.text,
    metadata:
      row.metadata === null ? undefined : (JSON.parse(row.metadata) as Record<string, unknown>),
  }
}

/**
 * Runtime module specifier for `node:sqlite`. The indirection through a
 * variable is deliberate: bundlers rewrite *literal* `import('node:sqlite')`
 * specifiers to the bare name `sqlite`, which Node only exposes behind the
 * `node:` prefix — so the literal form silently breaks in bundled output.
 */
const NODE_SQLITE_SPECIFIER = 'node:sqlite'

/** Lazily import `node:sqlite`; throws when the runtime lacks it. */
async function loadNodeSqlite(): Promise<typeof import('node:sqlite')> {
  return (await import(NODE_SQLITE_SPECIFIER)) as typeof import('node:sqlite')
}

/** Insertion-ordered in-memory store: the default persistence layer. */
export class InMemoryStore implements DocumentStore {
  private readonly docs = new Map<string, Document>()

  async add(docs: Document[]): Promise<void> {
    for (const doc of docs) {
      this.docs.set(doc.id, doc)
    }
  }

  async get(id: string): Promise<Document | undefined> {
    return this.docs.get(id)
  }

  async getAll(): Promise<Document[]> {
    return [...this.docs.values()]
  }

  async remove(id: string): Promise<void> {
    this.docs.delete(id)
  }

  async clear(): Promise<void> {
    this.docs.clear()
  }
}

/**
 * Check whether the running Node.js provides `node:sqlite`. Use this to pick
 * a store at runtime (`SQLiteStore` requires Node >= 22.5; on older runtimes
 * fall back to {@link InMemoryStore}).
 */
export async function isSqliteAvailable(): Promise<boolean> {
  try {
    await loadNodeSqlite()
    return true
  } catch {
    return false
  }
}

/** Prepared statements cached per open database connection. */
interface SQLiteStatements {
  upsert: StatementSync
  get: StatementSync
  getAll: StatementSync
  remove: StatementSync
  clear: StatementSync
}

/**
 * Durable SQLite-backed store.
 *
 * - Table: `documents (id TEXT PRIMARY KEY, text TEXT NOT NULL, metadata TEXT)`
 *   with JSON-encoded metadata (`undefined` stored as SQL `NULL`).
 * - `getAll()` returns rows in insertion order (`ORDER BY rowid`); upserting
 *   an existing id rewrites it in place and keeps its original position.
 * - `":memory:"` opens an in-memory database — handy for tests.
 * - Every method lazily initializes the connection and prepared statements on
 *   first use; `close()` releases them and the next call reopens the file.
 */
export class SQLiteStore implements DocumentStore {
  private readonly path: string
  private database: DatabaseSync | null = null
  private statements: SQLiteStatements | null = null
  private opening: Promise<void> | null = null

  constructor(path: string) {
    if (typeof path !== 'string' || path.length === 0) {
      throw new RangeError('SQLiteStore requires a non-empty file path (or ":memory:")')
    }
    this.path = path
  }

  async add(docs: Document[]): Promise<void> {
    if (docs.length === 0) return
    await this.init()
    for (const doc of docs) {
      this.statements?.upsert.run(
        doc.id,
        doc.text,
        doc.metadata === undefined ? null : JSON.stringify(doc.metadata)
      )
    }
  }

  async get(id: string): Promise<Document | undefined> {
    await this.init()
    const row = this.statements?.get.get(id) as DocumentRow | undefined
    return row === undefined ? undefined : decodeRow(row)
  }

  async getAll(): Promise<Document[]> {
    await this.init()
    const rows = this.statements?.getAll.all() as unknown as DocumentRow[]
    return rows.map(decodeRow)
  }

  async remove(id: string): Promise<void> {
    await this.init()
    this.statements?.remove.run(id)
  }

  async clear(): Promise<void> {
    await this.init()
    this.statements?.clear.run()
  }

  async close(): Promise<void> {
    this.statements = null
    if (this.database) {
      this.database.close()
      this.database = null
    }
    this.opening = null
  }

  /**
   * Open the database (or wait for an in-flight open) and prepare statements.
   * `node:sqlite` is imported dynamically so this module remains loadable on
   * Node 20; a failed open resets state so the next call retries.
   */
  private async init(): Promise<void> {
    if (this.database) return
    if (!this.opening) {
      this.opening = this.open().catch((error: unknown) => {
        this.opening = null
        throw error
      })
    }
    await this.opening
  }

  private async open(): Promise<void> {
    let DatabaseSync: typeof import('node:sqlite').DatabaseSync
    try {
      ;({ DatabaseSync } = await loadNodeSqlite())
    } catch {
      throw new Error(
        'node:sqlite is unavailable in this Node.js runtime (requires Node >= 22.5.0); ' +
          'use InMemoryStore or check isSqliteAvailable() first'
      )
    }
    const database = new DatabaseSync(this.path)
    database.exec(
      'CREATE TABLE IF NOT EXISTS documents (' +
        'id TEXT PRIMARY KEY,' +
        'text TEXT NOT NULL,' +
        'metadata TEXT' +
        ')'
    )
    this.statements = {
      upsert: database.prepare(
        'INSERT INTO documents (id, text, metadata) VALUES (?, ?, ?) ' +
          'ON CONFLICT(id) DO UPDATE SET text = excluded.text, metadata = excluded.metadata'
      ),
      get: database.prepare('SELECT id, text, metadata FROM documents WHERE id = ?'),
      getAll: database.prepare('SELECT id, text, metadata FROM documents ORDER BY rowid'),
      remove: database.prepare('DELETE FROM documents WHERE id = ?'),
      clear: database.prepare('DELETE FROM documents'),
    }
    this.database = database
  }
}
