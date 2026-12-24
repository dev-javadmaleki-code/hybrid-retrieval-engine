#!/usr/bin/env node
/**
 * `hybrid-retrieval` — professional CLI over a local retrieval database.
 *
 * Subcommands:
 *   index <files...>   ingest files (.md → markdown, .pdf → pdf, else text)
 *   search <query>     run the hybrid retrieval pipeline
 *   status             database statistics
 *
 * The CLI is offline by design: it uses the deterministic mock embedding
 * provider (`--embedding mock`, the default) or no embeddings at all
 * (`--embedding none`). External embedding APIs are reachable through the
 * library API, not the CLI.
 *
 * @module
 */

import { readFile, stat } from 'node:fs/promises'
import { extname, resolve } from 'node:path'
import { parseArgs } from 'node:util'

import { createMockEmbeddingProvider } from '../adapters/embeddings-mock.js'
import { createMockReranker } from '../adapters/reranker-mock.js'
import { createEngine, type HybridRetrievalEngine } from '../core/engine.js'
import { HybridRetrievalError } from '../core/errors.js'
import type {
  EngineConfig,
  IngestionSource,
  MetadataValue,
  SearchOptions,
  SourceKind,
} from '../core/types.js'
import packageJson from '../../package.json' with { type: 'json' }

/** CLI output abstraction (injectable for tests). */
export interface CliIo {
  out(line: string): void
  err(line: string): void
}

const defaultIo: CliIo = {
  out: (line) => process.stdout.write(`${line}\n`),
  err: (line) => process.stderr.write(`${line}\n`),
}

const USAGE = `hybrid-retrieval — local-first hybrid retrieval engine (BM25 + vectors + RRF)

Usage:
  hybrid-retrieval index <files...> --db <path> [options]
  hybrid-retrieval search <query> --db <path> [options]
  hybrid-retrieval status --db <path> [options]

Common options:
  --db <path>          SQLite database file (required)
  --json               machine-readable output
  --help               show this help

index options:
  --chunk-size <n>     max chunk size in characters (default 1000)
  --overlap <n>        max overlap between chunks (default 120)
  --max-parent <n>     max parent (context) chunk size (default 6000)
  --embedding <kind>   mock | none  (default mock)
  --no-embed           index lexical structures only
  --meta <k=v> ...     document metadata (repeatable)
  --title <title>      document title

search options:
  --top <n>            max results (default 10)
  --mode <mode>        auto | lexical | hybrid | vector (default auto)
  --filter <json>      metadata filter, e.g. '{"doc.tag":"api"}'
  --rerank mock        enable the deterministic mock reranker
  --parent             return parent context chunks instead of matched chunks
  --fusion <kind>      rrf | weighted (default rrf)
  --rrf-k <n>          RRF constant (default 60)
  --lexical-weight <n> weighted fusion: lexical weight (default 0.5)
  --vector-weight <n>  weighted fusion: vector weight (default 0.5)
  --debug              print pipeline debug info (timings, tokens, counts)
  --no-explain         omit per-result score explanations`

/** Exit codes. */
export const EXIT_OK = 0
export const EXIT_ERROR = 1
export const EXIT_USAGE = 2

/** Refuse absurdly large inputs; the CLI is a local tool, not a crawler. */
const MAX_INPUT_BYTES = 256 * 1024 * 1024

/** Raised for option/argument misuse; maps to the usage exit code. */
class CliUsageError extends Error {}

interface ParsedArgv {
  positionals: string[]
  values: Record<string, string | number | boolean | string[] | undefined>
}

function parseArgv(
  args: readonly string[],
  optionSpec: Record<string, 'string' | 'number' | 'boolean' | 'array'>
): ParsedArgv {
  // node:util parseArgs accepts only 'string' | 'boolean' option types
  // (plus `multiple` for repeatable strings), so 'number' and 'array' are
  // expressed through the primitive types and converted below.
  const options: Record<string, { type: 'string' | 'boolean'; multiple?: boolean }> = {}
  const numberKeys = new Set<string>()
  for (const [name, kind] of Object.entries(optionSpec)) {
    if (kind === 'number') {
      options[name] = { type: 'string' }
      numberKeys.add(name)
    } else if (kind === 'array') {
      options[name] = { type: 'string', multiple: true }
    } else {
      options[name] = { type: kind }
    }
  }
  try {
    const parsed = parseArgs({
      args: [...args],
      // The option map is dynamic per subcommand; parseArgs' literal types
      // cannot express that shape, hence one deliberate cast — the values are
      // then validated by strict parsing and explicit typeof checks below.
      options: options as unknown as NonNullable<Parameters<typeof parseArgs>[0]>['options'],
      allowPositionals: true,
    })
    const values = parsed.values as ParsedArgv['values']
    for (const key of numberKeys) {
      const raw = values[key]
      if (raw === undefined) continue
      if (typeof raw !== 'string') continue
      const numeric = Number(raw)
      if (Number.isNaN(numeric)) {
        throw new CliUsageError(`--${key} expects a number, got ${JSON.stringify(raw)}`)
      }
      values[key] = numeric
    }
    return {
      positionals: parsed.positionals as string[],
      values,
    }
  } catch (error) {
    if (error instanceof CliUsageError) throw error
    throw new CliUsageError((error as Error).message)
  }
}

/**
 * Run the CLI. Returns the process exit code; all output goes through `io`
 * (stdout/stderr by default) so tests can capture everything.
 *
 * @param argv Argument vector without the executable path, e.g. `['search', 'q', '--db', 'x.db']`.
 */
export async function runCli(argv: readonly string[], io: CliIo = defaultIo): Promise<number> {
  const [command, ...rest] = argv
  if (command === undefined || command === 'help' || command === '--help' || command === '-h') {
    io.out(USAGE)
    return command === undefined ? EXIT_USAGE : EXIT_OK
  }

  try {
    switch (command) {
      case 'index':
        return await runIndex(rest, io)
      case 'search':
        return await runSearch(rest, io)
      case 'status':
        return await runStatus(rest, io)
      case 'version':
      case '--version':
        io.out(packageJson.version)
        return EXIT_OK
      default:
        io.err(`Unknown command: ${JSON.stringify(command)}`)
        io.err(USAGE)
        return EXIT_USAGE
    }
  } catch (error) {
    if (error instanceof CliUsageError) {
      io.err(`usage error: ${error.message}`)
      return EXIT_USAGE
    }
    if (error instanceof HybridRetrievalError) {
      io.err(`error [${error.code}]: ${error.message}`)
      if (error.cause instanceof Error) {
        io.err(`  caused by: ${error.cause.message}`)
      }
    } else if (error instanceof Error) {
      io.err(`error: ${error.message}`)
    } else {
      io.err(`error: ${String(error)}`)
    }
    return EXIT_ERROR
  }
}

async function runIndex(args: readonly string[], io: CliIo): Promise<number> {
  const parsed = parseArgv(args, {
    db: 'string',
    'chunk-size': 'number',
    overlap: 'number',
    'max-parent': 'number',
    embedding: 'string',
    meta: 'array',
    title: 'string',
    json: 'boolean',
    embed: 'boolean',
    'no-embed': 'boolean',
  })
  const db = requiredString(parsed, 'db', io)
  if (db === null) return EXIT_USAGE
  const files = parsed.positionals
  if (files.length === 0) {
    io.err('usage error: index requires at least one file')
    return EXIT_USAGE
  }
  const embedding = stringOption(parsed, 'embedding', 'mock')
  if (embedding !== 'mock' && embedding !== 'none') {
    io.err(`usage error: --embedding must be 'mock' or 'none', got ${JSON.stringify(embedding)}`)
    return EXIT_USAGE
  }

  const metadata = parseMetadataPairs(arrayOption(parsed, 'meta'), io)
  if (metadata === null) return EXIT_USAGE

  const config: EngineConfig = {
    storage: { path: db },
    chunking: {
      ...numberOption(parsed, 'chunk-size', { key: 'chunkSize' }),
      ...numberOption(parsed, 'overlap', { key: 'chunkOverlap' }),
      ...numberOption(parsed, 'max-parent', { key: 'maxParentChars' }),
    },
    ...(embedding === 'mock' ? { embedding: createMockEmbeddingProvider() } : {}),
    autoEmbed: parsed.values['no-embed'] !== true && parsed.values['embed'] !== false,
  }

  const engine = createEngine(config)
  try {
    const results = []
    for (const file of files) {
      const source = await readSource(file, metadata, stringOption(parsed, 'title', undefined), io)
      if (source === null) return EXIT_ERROR
      results.push(await engine.ingest(source))
    }
    const totals = results.reduce(
      (acc, r) => ({
        documents: acc.documents + 1,
        children: acc.children + r.childChunks,
        parents: acc.parents + r.parentChunks,
        embedded: acc.embedded + r.chunksEmbedded,
        cacheHits: acc.cacheHits + r.cacheHits,
        chars: acc.chars + r.characters,
      }),
      { documents: 0, children: 0, parents: 0, embedded: 0, cacheHits: 0, chars: 0 }
    )
    if (parsed.values['json'] === true) {
      io.out(JSON.stringify({ indexed: results, totals }, null, 2))
    } else {
      io.out(
        `Indexed ${totals.documents} document(s): ` +
          `${totals.children} chunk(s) (${totals.parents} parent block(s)), ` +
          `${totals.embedded} newly embedded, ${totals.cacheHits} cache hit(s), ` +
          `${totals.chars} characters.`
      )
    }
    return EXIT_OK
  } finally {
    engine.close()
  }
}

async function readSource(
  file: string,
  metadata: Record<string, MetadataValue>,
  title: string | undefined,
  io: CliIo
): Promise<IngestionSource | null> {
  const path = resolve(file)
  let kind: SourceKind
  switch (extname(path).toLowerCase()) {
    case '.md':
    case '.markdown':
      kind = 'markdown'
      break
    case '.pdf':
      kind = 'pdf'
      break
    default:
      kind = 'text'
  }
  try {
    const info = await stat(path)
    if (!info.isFile()) {
      io.err(`index: not a file: ${file}`)
      return null
    }
    if (info.size > MAX_INPUT_BYTES) {
      io.err(`index: file too large (> ${MAX_INPUT_BYTES} bytes): ${file}`)
      return null
    }
    const content = await readFile(path)
    return kind === 'pdf'
      ? { kind, content: new Uint8Array(content), source: file, metadata, title }
      : { kind, content: content.toString('utf8'), source: file, metadata, title }
  } catch (error) {
    io.err(`index: cannot read ${file}: ${(error as Error).message}`)
    return null
  }
}

async function runSearch(args: readonly string[], io: CliIo): Promise<number> {
  const parsed = parseArgv(args, {
    db: 'string',
    top: 'number',
    mode: 'string',
    filter: 'string',
    rerank: 'string',
    fusion: 'string',
    'rrf-k': 'number',
    'lexical-weight': 'number',
    'vector-weight': 'number',
    debug: 'boolean',
    explain: 'boolean',
    'no-explain': 'boolean',
    parent: 'boolean',
    json: 'boolean',
  })
  const db = requiredString(parsed, 'db', io)
  if (db === null) return EXIT_USAGE
  const query = parsed.positionals.join(' ').trim()
  if (query.length === 0) {
    io.err('usage error: search requires a query')
    return EXIT_USAGE
  }

  let filter: SearchOptions['filter']
  const filterRaw = parsed.values['filter']
  if (typeof filterRaw === 'string') {
    try {
      filter = JSON.parse(filterRaw) as SearchOptions['filter']
    } catch {
      io.err(`usage error: --filter is not valid JSON: ${filterRaw}`)
      return EXIT_USAGE
    }
  }

  const rerankRaw = parsed.values['rerank']
  let reranker
  if (rerankRaw !== undefined && rerankRaw !== 'mock') {
    io.err(`usage error: --rerank supports only 'mock', got ${JSON.stringify(rerankRaw)}`)
    return EXIT_USAGE
  }
  if (rerankRaw === 'mock') {
    reranker = createMockReranker()
  }

  const fusionKind = stringOption(parsed, 'fusion', 'rrf')
  let fusion: SearchOptions['fusion']
  if (fusionKind === 'rrf') {
    fusion = { kind: 'rrf', ...numberOption(parsed, 'rrf-k', { key: 'k' }) }
  } else if (fusionKind === 'weighted') {
    fusion = {
      kind: 'weighted',
      ...numberOption(parsed, 'lexical-weight', { key: 'lexicalWeight' }),
      ...numberOption(parsed, 'vector-weight', { key: 'vectorWeight' }),
    }
  } else {
    io.err(`usage error: --fusion must be rrf or weighted, got ${JSON.stringify(fusionKind)}`)
    return EXIT_USAGE
  }

  const modeRaw = parsed.values['mode']
  if (
    modeRaw !== undefined &&
    modeRaw !== 'auto' &&
    modeRaw !== 'lexical' &&
    modeRaw !== 'vector' &&
    modeRaw !== 'hybrid'
  ) {
    io.err(`usage error: --mode must be auto|lexical|vector|hybrid, got ${JSON.stringify(modeRaw)}`)
    return EXIT_USAGE
  }

  const options: SearchOptions = {
    topK: numberOption(parsed, 'top', { key: 'topK' }).topK,
    ...(modeRaw !== undefined ? { mode: modeRaw as SearchOptions['mode'] } : {}),
    ...(filter !== undefined ? { filter } : {}),
    fusion,
    ...(reranker !== undefined ? { reranker } : {}),
    ...(parsed.values['parent'] === true ? { granularity: 'parent' } : {}),
    explain: parsed.values['no-explain'] !== true,
    debug: parsed.values['debug'] === true,
  }

  const engine = createEngine({ storage: { path: db }, embedding: createMockEmbeddingProvider() })
  try {
    const result = await engine.search(query, options)
    if (parsed.values['json'] === true) {
      io.out(
        JSON.stringify(
          {
            query: result.query,
            hits: result.hits,
            ...(result.debug !== null ? { debug: result.debug } : {}),
          },
          null,
          2
        )
      )
    } else {
      renderHits(result, io)
      if (result.debug !== null) {
        renderDebug(result.debug, io)
      }
    }
    return EXIT_OK
  } finally {
    engine.close()
  }
}

function renderHits(result: Awaited<ReturnType<HybridRetrievalEngine['search']>>, io: CliIo): void {
  if (result.hits.length === 0) {
    io.out('No results.')
    return
  }
  result.hits.forEach((hit, index) => {
    const score = hit.score.toFixed(4)
    const source = hit.title ?? hit.source
    const range = `[${hit.charStart}..${hit.charEnd}]`
    const rerankNote =
      hit.explanation !== null && hit.explanation.rerank !== null ? ' (reranked)' : ''
    io.out(`${index + 1}. score=${score}${rerankNote} ${source} ${range}`)
    const preview = hit.content.length > 160 ? `${hit.content.slice(0, 160)}…` : hit.content
    for (const line of preview.split('\n')) {
      const trimmed = line.trim()
      if (trimmed.length > 0) io.out(`   ${trimmed}`)
    }
    const explanation = hit.explanation
    if (explanation !== null) {
      const parts: string[] = []
      if (explanation.lexical !== null) {
        parts.push(
          `lexical rank=${explanation.lexical.rank} score=${explanation.lexical.score.toFixed(4)}`
        )
      }
      if (explanation.vector !== null) {
        parts.push(
          `vector rank=${explanation.vector.rank} score=${explanation.vector.score.toFixed(4)}`
        )
      }
      if (parts.length > 0) {
        io.out(`   [${parts.join(' | ')}]`)
      }
    }
  })
}

function renderDebug(
  debug: NonNullable<Awaited<ReturnType<HybridRetrievalEngine['search']>>['debug']>,
  io: CliIo
): void {
  const t = debug.timings
  io.out('---')
  io.out(`mode=${debug.effectiveMode} tokens=[${debug.tokens.join(', ')}]`)
  io.out(
    `candidates: lexical=${debug.lexicalCandidates} vector=${debug.vectorCandidates} fused=${debug.fusedCandidates}` +
      (debug.rerankApplied !== null ? ` reranker=${debug.rerankApplied}` : '')
  )
  io.out(
    `timings(ms): normalize=${t.normalizationMs} lexical=${t.lexicalMs} vector=${t.vectorMs} ` +
      `fusion=${t.fusionMs} rerank=${t.rerankMs} total=${t.totalMs}`
  )
  if (debug.notes.length > 0) {
    io.out(`notes: ${debug.notes.join('; ')}`)
  }
}

async function runStatus(args: readonly string[], io: CliIo): Promise<number> {
  const parsed = parseArgv(args, { db: 'string', json: 'boolean' })
  const db = requiredString(parsed, 'db', io)
  if (db === null) return EXIT_USAGE
  const engine = createEngine({ storage: { path: db } })
  try {
    const status = engine.status()
    if (parsed.values['json'] === true) {
      io.out(JSON.stringify(status, null, 2))
    } else {
      io.out(`database:  ${status.databasePath}`)
      io.out(`schema:    v${status.schemaVersion} (sqlite ${status.sqliteVersion})`)
      io.out(`documents: ${status.documents}`)
      io.out(
        `chunks:    ${status.childChunks} retrievable + ${status.parentChunks} parent block(s)`
      )
      io.out(`terms:     ${status.distinctTerms} distinct (${status.indexedTokens} postings)`)
      if (status.embeddings.length === 0) {
        io.out('embeddings: none (lexical-only)')
      } else {
        for (const model of status.embeddings) {
          io.out(`embeddings: ${model.count} @ dim ${model.dim} (${model.modelId})`)
        }
      }
      io.out(`cache:     ${status.cacheEntries} entries`)
    }
    return EXIT_OK
  } finally {
    engine.close()
  }
}

// ---------------------------------------------------------------------------
// Option helpers
// ---------------------------------------------------------------------------

function requiredString(parsed: ParsedArgv, key: string, io: CliIo): string | null {
  const value = parsed.values[key]
  if (typeof value !== 'string' || value.length === 0) {
    io.err(`usage error: missing required option --${key}`)
    return null
  }
  return value
}

function stringOption(
  parsed: ParsedArgv,
  key: string,
  fallback: string | undefined
): string | undefined {
  const value = parsed.values[key]
  return typeof value === 'string' ? value : fallback
}

function arrayOption(parsed: ParsedArgv, key: string): string[] {
  const value = parsed.values[key]
  return Array.isArray(value) ? value : []
}

/** Spread helper: `{...numberOption(parsed, 'top', {key: 'topK'})}`. */
function numberOption(
  parsed: ParsedArgv,
  key: string,
  target: { key: string }
): Record<string, number> {
  const value = parsed.values[key]
  if (typeof value !== 'number') return {}
  return { [target.key]: value }
}

function parseMetadataPairs(
  pairs: readonly string[],
  io: CliIo
): Record<string, MetadataValue> | null {
  const metadata: Record<string, MetadataValue> = {}
  for (const pair of pairs) {
    const equals = pair.indexOf('=')
    if (equals <= 0) {
      io.err(`usage error: --meta expects key=value pairs, got ${JSON.stringify(pair)}`)
      return null
    }
    const key = pair.slice(0, equals)
    const raw = pair.slice(equals + 1)
    metadata[key] = parseScalar(raw)
  }
  return metadata
}

function parseScalar(raw: string): MetadataValue {
  if (raw === 'true') return true
  if (raw === 'false') return false
  if (raw === 'null') return null
  if (/^-?\d+(\.\d+)?$/.test(raw)) return Number(raw)
  return raw
}

async function main(): Promise<void> {
  // Exiting a piped consumer (`… | head`) must not crash the CLI with EPIPE.
  process.stdout?.on?.('error', (error: NodeJS.ErrnoException) => {
    if (error.code === 'EPIPE') process.exit(0)
  })
  process.exitCode = await runCli(process.argv.slice(2))
}

// Run only when executed as the CLI entry (matches both `node dist/cli/main.js`
// and npm bin symlinks whose realpath resolves to this file).
if (process.argv[1] !== undefined && /cli[\\/]main\.[cm]?js$/.test(process.argv[1])) {
  await main()
}
