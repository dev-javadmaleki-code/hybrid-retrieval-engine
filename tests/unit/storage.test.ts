import { afterAll, describe, expect, it } from 'vitest'
import { mkdtempSync, rmSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { InMemoryStore, SQLiteStore, isSqliteAvailable } from '../../src/index.js'
import type { Document, DocumentStore } from '../../src/index.js'

const doc = (id: string, text: string, metadata?: Record<string, unknown>): Document => ({
  id,
  text,
  metadata,
})

const DOCS: Document[] = [
  doc('a', 'sqlite storage engine', { kind: 'db', nested: { page: 1 } }),
  doc('b', 'hybrid retrieval engine'),
  doc('c', 'the quick brown fox', { kind: 'corpus' }),
]

/** Exercises the full DocumentStore contract for one implementation. */
function roundtripSuite(makeStore: () => DocumentStore | Promise<DocumentStore>): void {
  describe('document store contract', () => {
    it('round-trips documents through add/get/getAll', async () => {
      const store = await makeStore()
      await store.add(DOCS)
      expect(await store.get('a')).toEqual(DOCS[0])
      expect(await store.get('missing')).toBeUndefined()
      expect(await store.getAll()).toEqual(DOCS)
    })

    it('returns documents in insertion order', async () => {
      const store = await makeStore()
      await store.add([doc('z', 'first in'), doc('a', 'second in')])
      expect((await store.getAll()).map((d) => d.id)).toEqual(['z', 'a'])
    })

    it('round-trips metadata including nested values', async () => {
      const store = await makeStore()
      await store.add([DOCS[0]!, DOCS[1]!])
      const a = await store.get('a')
      expect(a?.metadata).toEqual({ kind: 'db', nested: { page: 1 } })
      const b = await store.get('b')
      expect(b?.metadata).toBeUndefined()
    })

    it('upserts by id, replacing text and metadata in place', async () => {
      const store = await makeStore()
      await store.add([doc('a', 'old text', { v: 1 }), doc('b', 'keeper')])
      await store.add([doc('a', 'new text', { v: 2 })])
      const all = await store.getAll()
      expect(all).toHaveLength(2)
      expect((await store.get('a'))?.text).toBe('new text')
      expect((await store.get('a'))?.metadata).toEqual({ v: 2 })
      // Original insertion position is preserved.
      expect(all.map((d) => d.id)).toEqual(['a', 'b'])
    })

    it('removes documents and treats unknown ids as no-ops', async () => {
      const store = await makeStore()
      await store.add(DOCS)
      await store.remove('b')
      expect(await store.get('b')).toBeUndefined()
      expect((await store.getAll()).map((d) => d.id)).toEqual(['a', 'c'])
      await store.remove('never-existed')
      expect(await store.getAll()).toHaveLength(2)
    })

    it('clears all documents', async () => {
      const store = await makeStore()
      await store.add(DOCS)
      await store.clear()
      expect(await store.getAll()).toEqual([])
      expect(await store.get('a')).toBeUndefined()
    })

    it('treats add([]) as a no-op', async () => {
      const store = await makeStore()
      await store.add([])
      expect(await store.getAll()).toEqual([])
    })
  })
}

describe('InMemoryStore', () => {
  roundtripSuite(() => new InMemoryStore())

  it('shares nothing between instances', async () => {
    const first = new InMemoryStore()
    const second = new InMemoryStore()
    await first.add([doc('a', 'text')])
    expect(await second.getAll()).toEqual([])
  })
})

const sqliteReady = await isSqliteAvailable()
const nodeMajor = Number(process.versions.node.split('.')[0] ?? '0')

describe.skipIf(!sqliteReady)('SQLiteStore', () => {
  const tempDir = mkdtempSync(join(tmpdir(), 'hybrid-retrieval-engine-'))

  afterAll(() => {
    rmSync(tempDir, { recursive: true, force: true })
  })

  roundtripSuite(() => new SQLiteStore(join(tempDir, `roundtrip-${crypto.randomUUID()}.db`)))

  it('is available on Node >= 22.5', async () => {
    // The suite itself is skipped when node:sqlite is missing; this test pins
    // the relationship between availability and the runtime version.
    expect(await isSqliteAvailable()).toBe(nodeMajor >= 22)
  })

  it('persists documents across close and reopen', async () => {
    const path = join(tempDir, 'persist.db')
    const first = new SQLiteStore(path)
    await first.add(DOCS)
    await first.close()

    const second = new SQLiteStore(path)
    expect(await second.getAll()).toEqual(DOCS)
    expect(await second.get('a')).toEqual(DOCS[0])
    await second.close()
  })

  it('reopens automatically after close when a method is called', async () => {
    const store = new SQLiteStore(join(tempDir, 'reopen.db'))
    await store.add([doc('a', 'first text')])
    await store.close()
    await store.add([doc('b', 'after reopen')])
    expect((await store.getAll()).map((d) => d.id)).toEqual(['a', 'b'])
  })

  it('supports separate :memory: databases per instance', async () => {
    const first = new SQLiteStore(':memory:')
    const second = new SQLiteStore(':memory:')
    await first.add([doc('a', 'only in first')])
    expect(await second.getAll()).toEqual([])
    await first.close()
    await second.close()
  })

  it('rejects an empty path', () => {
    expect(() => new SQLiteStore('')).toThrow(RangeError)
  })
})

describe.skipIf(sqliteReady)('SQLiteStore on runtimes without node:sqlite', () => {
  it('isSqliteAvailable reports false', async () => {
    expect(await isSqliteAvailable()).toBe(false)
  })

  it('fails with a clear error instead of crashing the module', async () => {
    const store = new SQLiteStore(':memory:')
    await expect(store.getAll()).rejects.toThrow(/node:sqlite is unavailable/)
  })
})
