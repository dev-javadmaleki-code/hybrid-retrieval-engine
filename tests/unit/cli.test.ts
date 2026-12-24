import { mkdtemp, rm, writeFile } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { afterAll, beforeAll, describe, expect, it } from 'vitest'

import { runCli } from '../../src/cli/main.js'
import { minimalPdf } from '../fixtures/fixtures.js'

/** Capturing CLI IO — no output reaches the test runner's console. */
class Io {
  readonly out: string[] = []
  readonly err: string[] = []
  write = {
    out: (line: string): void => {
      this.out.push(line)
    },
    err: (line: string): void => {
      this.err.push(line)
    },
  }
  get outText(): string {
    return this.out.join('\n')
  }
  get errText(): string {
    return this.err.join('\n')
  }
}

let dir: string

beforeAll(async () => {
  dir = await mkdtemp(join(tmpdir(), 'hybrid-cli-'))
  await writeFile(
    join(dir, 'lexical.md'),
    '# Lexical Notes\n\nBM25 ranks term matches with saturation and length normalization.\n'
  )
  await writeFile(join(dir, 'vectors.txt'), 'Cosine similarity compares dense vector embeddings.\n')
  await writeFile(join(dir, 'doc.pdf'), minimalPdf(['CLI PDF ingestion fixture.']))
})

afterAll(async () => {
  await rm(dir, { recursive: true, force: true })
})

describe('hybrid-retrieval CLI', () => {
  it('shows usage and exits 2 without a command, 0 with help', async () => {
    const none = new Io()
    expect(await runCli([], none.write)).toBe(2)
    expect(none.outText).toContain('Usage:')

    const help = new Io()
    expect(await runCli(['--help'], help.write)).toBe(0)
    expect(help.outText).toContain('hybrid-retrieval')

    const unknown = new Io()
    expect(await runCli(['warp'], unknown.write)).toBe(2)
    expect(unknown.errText).toContain('Unknown command')
  })

  it('prints a semantic version for version commands', async () => {
    for (const command of ['version', '--version']) {
      const io = new Io()
      expect(await runCli([command], io.write)).toBe(0)
      expect(io.outText).toMatch(/^\d+\.\d+\.\d+$/)
    }
  })

  it('validates index/search arguments', async () => {
    const noDb = new Io()
    expect(await runCli(['index', 'x.md'], noDb.write)).toBe(2)
    expect(noDb.errText).toContain('--db')

    const noFiles = new Io()
    expect(await runCli(['index', '--db', join(dir, 'a.db')], noFiles.write)).toBe(2)
    expect(noFiles.errText).toContain('at least one file')

    const badEmbedding = new Io()
    expect(
      await runCli(
        ['index', '--db', join(dir, 'b.db'), '--embedding', 'gpt', 'x.md'],
        badEmbedding.write
      )
    ).toBe(2)
    expect(badEmbedding.errText).toContain('--embedding')

    const badMeta = new Io()
    expect(
      await runCli(['index', '--db', join(dir, 'c.db'), '--meta', 'broken', 'x.md'], badMeta.write)
    ).toBe(2)
    expect(badMeta.errText).toContain('key=value')

    const badFusion = new Io()
    expect(
      await runCli(
        ['search', 'q', '--db', join(dir, 'd.db'), '--fusion', 'quantum'],
        badFusion.write
      )
    ).toBe(2)
    expect(badFusion.errText).toContain('--fusion')

    const badMode = new Io()
    expect(
      await runCli(['search', 'q', '--db', join(dir, 'e.db'), '--mode', 'turbo'], badMode.write)
    ).toBe(2)
    expect(badMode.errText).toContain('--mode')

    const badRerank = new Io()
    expect(
      await runCli(['search', 'q', '--db', join(dir, 'f.db'), '--rerank', 'gpt'], badRerank.write)
    ).toBe(2)
    expect(badRerank.errText).toContain('--rerank')
  })

  it('fails with exit 1 for unreadable inputs', async () => {
    const io = new Io()
    expect(
      await runCli(['index', join(dir, 'missing.md'), '--db', join(dir, 'g.db')], io.write)
    ).toBe(1)
    expect(io.errText).toContain('cannot read')
  })

  it('runs a full index → search → status round trip over text, markdown and PDF', async () => {
    const db = join(dir, 'roundtrip.db')

    const index = new Io()
    expect(
      await runCli(
        [
          'index',
          join(dir, 'lexical.md'),
          join(dir, 'vectors.txt'),
          join(dir, 'doc.pdf'),
          '--db',
          db,
          '--json',
        ],
        index.write
      )
    ).toBe(0)
    const payload = JSON.parse(index.outText) as {
      totals: { documents: number; children: number }
    }
    expect(payload.totals.documents).toBe(3)
    expect(payload.totals.children).toBeGreaterThanOrEqual(3)

    const search = new Io()
    expect(await runCli(['search', 'BM25 saturation ranking', '--db', db], search.write)).toBe(0)
    expect(search.outText).toContain('score=')
    // The markdown H1 becomes the title, which the renderer prefers.
    expect(search.outText).toContain('Lexical Notes')

    const vectorSearch = new Io()
    expect(
      await runCli(
        ['search', 'cosine vector embeddings', '--db', db, '--top', '1'],
        vectorSearch.write
      )
    ).toBe(0)
    expect(vectorSearch.outText).toContain('1. score=')

    const reranked = new Io()
    expect(
      await runCli(
        ['search', 'term matches', '--db', db, '--rerank', 'mock', '--debug'],
        reranked.write
      )
    ).toBe(0)
    expect(reranked.outText).toContain('reranker=mock-token-overlap-v1')

    const status = new Io()
    expect(await runCli(['status', '--db', db], status.write)).toBe(0)
    expect(status.outText).toContain('documents: 3')
    expect(status.outText).toContain('schema:')

    const jsonStatus = new Io()
    expect(await runCli(['status', '--db', db, '--json'], jsonStatus.write)).toBe(0)
    const parsed = JSON.parse(jsonStatus.outText) as { documents: number }
    expect(parsed.documents).toBe(3)
  })

  it('rejects searches without a query or database', async () => {
    const noQuery = new Io()
    expect(await runCli(['search', '--db', join(dir, 'h.db')], noQuery.write)).toBe(2)
    expect(noQuery.errText).toContain('query')

    const noDb = new Io()
    expect(await runCli(['search', 'anything'], noDb.write)).toBe(2)
    expect(noDb.errText).toContain('--db')
  })

  it('supports weighted fusion and parent granularity flags', async () => {
    const db = join(dir, 'flags.db')
    const index = new Io()
    expect(await runCli(['index', join(dir, 'lexical.md'), '--db', db], index.write)).toBe(0)

    const weighted = new Io()
    expect(
      await runCli(
        [
          'search',
          'saturation',
          '--db',
          db,
          '--fusion',
          'weighted',
          '--lexical-weight',
          '0.8',
          '--vector-weight',
          '0.2',
          '--parent',
          '--no-explain',
        ],
        weighted.write
      )
    ).toBe(0)
    expect(weighted.outText).toContain('score=')
  })
})
