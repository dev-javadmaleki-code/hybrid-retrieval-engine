/**
 * hybrid-retrieval-engine benchmark suite.
 *
 * Run with:  npm run build && npm run bench
 *
 * Uses tinybench directly (warm-up iterations before measurement; results
 * report ops/sec, mean, standard deviation and percentiles). All benchmarks
 * exercise the public API from dist/index.js against synthetic corpora:
 * 1,000 documents of ~40 tokens drawn from a 512-word vocabulary, so every
 * query term hits a realistic number of postings.
 */
import { Bench } from 'tinybench'
import {
  BM25Index,
  HashingEmbedder,
  HybridEngine,
  reciprocalRankFusion,
  tokenize,
} from '../dist/index.js'

const VOCAB = Array.from({ length: 512 }, (_, i) => `w${i}`)
const CORPUS_SIZE = 1_000
const DOC_WORDS = 40

/** Deterministic corpus: word i appears with a zipf-ish skew. */
function buildDocs() {
  const docs = []
  let state = 42
  const next = () => {
    state = (state * 1_103_515_245 + 12_345) % 2 ** 31
    return state
  }
  for (let i = 0; i < CORPUS_SIZE; i++) {
    const words = []
    for (let j = 0; j < DOC_WORDS; j++) {
      const r = next()
      // zipf: small ids much more frequent than large ones
      const id = Math.min(VOCAB.length - 1, Math.floor((r / 2 ** 31) ** 2.2 * VOCAB.length))
      words.push(VOCAB[id])
    }
    docs.push({ id: `doc-${i}`, text: words.join(' '), metadata: { n: i } })
  }
  return docs
}

const DOCS = buildDocs()
const QUERY_3TERM = 'w3 w17 w130'
const QUERY_1TERM = 'w3'

const bench = new Bench({ warmupIterations: 10, time: 500 })

// ── Lexical stage ────────────────────────────────────────────────────────────

const prebuilt = new BM25Index()
prebuilt.add(DOCS)

bench
  .add('BM25 index build (1,000 docs)', () => {
    const index = new BM25Index()
    index.add(DOCS)
  })
  .add('BM25 search, single term (indexed)', () => {
    const hits = prebuilt.search(QUERY_1TERM, 10)
    if (hits.length === 0) throw new Error('search must find documents')
  })
  .add('BM25 search, 3-term query (indexed)', () => {
    const hits = prebuilt.search(QUERY_3TERM, 10)
    if (hits.length === 0) throw new Error('search must find documents')
  })
  .add('linear-scan baseline, 3-term substring (1,000 docs)', () => {
    const terms = QUERY_3TERM.split(' ')
    let hits = 0
    for (const doc of DOCS) {
      for (const term of terms) {
        if (doc.text.includes(term)) {
          hits++
          break
        }
      }
    }
    if (hits === 0) throw new Error('baseline must find documents')
  })

// ── Hybrid pipeline (engine with hashing embedder) ───────────────────────────

async function buildEngine() {
  const engine = new HybridEngine({ embed: new HashingEmbedder({ dim: 256 }) })
  await engine.upsert(DOCS)
  return engine
}

const engine = await buildEngine()

bench
  .add('engine search, bm25 mode (indexed)', async () => {
    const hits = await engine.search(QUERY_3TERM, { mode: 'bm25', k: 10 })
    if (hits.length === 0) throw new Error('bm25 search must find documents')
  })
  .add('engine search, hybrid mode (indexed)', async () => {
    const hits = await engine.search(QUERY_3TERM, { mode: 'hybrid', k: 10 })
    if (hits.length === 0) throw new Error('hybrid search must find documents')
  })
  .add('engine search with metadata filter (indexed)', async () => {
    const hits = await engine.search(QUERY_1TERM, {
      mode: 'bm25',
      k: 10,
      filter: (doc) => (doc.metadata?.n ?? 0) % 2 === 0,
    })
    if (hits.length === 0) throw new Error('filtered search must find documents')
  })

// ── Fusion stage ─────────────────────────────────────────────────────────────

function rankedList(size, offset) {
  const list = []
  for (let i = 0; i < size; i++) list.push({ id: `d${(i + offset) % 2_000}`, score: 1 / (i + 1) })
  return list
}
const LIST_A = rankedList(1_000, 0)
const LIST_B = rankedList(1_000, 350)

bench.add('reciprocalRankFusion, 2 × 1,000 ranked lists', () => {
  const fused = reciprocalRankFusion([LIST_A, LIST_B], { k: 60 })
  if (fused.length === 0) throw new Error('fusion must produce results')
})

// ── Tokenization stage ───────────────────────────────────────────────────────

const LONG_TEXT = Array.from({ length: 250 }, (_, i) => DOCS[i % DOCS.length]?.text ?? '')
  .join(' ')
  .slice(0, 25_000)

bench.add('tokenize 25 KB of text', () => {
  const tokens = tokenize(LONG_TEXT)
  if (tokens.length === 0) throw new Error('tokenizer must produce tokens')
})

await bench.run()

console.log(
  `corpus: ${CORPUS_SIZE.toLocaleString()} docs × ${DOC_WORDS} tokens (512-word zipf vocabulary)\n`
)
const header =
  'benchmark'.padEnd(46) +
  'ops/sec'.padStart(12) +
  '  avg (ms)'.padStart(12) +
  '  p99 (ms)'.padStart(10)
console.log(header)
console.log('-'.repeat(header.length))
for (const task of bench.tasks) {
  const result = task.result
  if (result === undefined || result.state !== 'completed') {
    console.log(`${task.name.padEnd(46)}${result?.state ?? 'skipped'}`)
    continue
  }
  const ops = Math.round(result.throughput.mean)
  console.log(
    task.name.padEnd(46) +
      ops.toLocaleString().padStart(12) +
      result.latency.mean.toFixed(4).padStart(12) +
      result.latency.p99.toFixed(4).padStart(10)
  )
}
