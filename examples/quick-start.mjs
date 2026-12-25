/**
 * Quick start: hybrid BM25 + vector retrieval with RRF fusion.
 *
 * Run:  npm run build && node examples/quick-start.mjs
 */
import { BM25Index, HashingEmbedder, HybridEngine, reciprocalRankFusion } from '../dist/index.js'

const docs = [
  { id: 'sqlite', text: 'SQLite stores embeddings in a single file' },
  { id: 'postgres', text: 'Postgres keeps vectors with pgvector' },
  { id: 'hybrid', text: 'hybrid search combines keyword matching and vector similarity' },
]

// --- 1. Pure lexical ranking ---------------------------------------------
const bm25 = new BM25Index()
bm25.add(docs)
console.log('BM25 top hit for "keyword matching":', bm25.search('keyword matching', 1))

// --- 2. Hybrid fusion (BM25 + hashing vectors + RRF) ---------------------
const engine = new HybridEngine({ embed: new HashingEmbedder({ dims: 256 }) })
await engine.upsert(docs)

for (const mode of ['hybrid', 'bm25', 'vector']) {
  const hits = await engine.search('vector storage', { k: 2, mode })
  console.log(
    `mode=${mode}:`,
    hits.map((h) => `${h.id} (${h.score.toFixed(3)}, [${h.sources.join('+')}])`)
  )
}

// --- 3. RRF fusion of any ranked lists -----------------------------------
const fused = reciprocalRankFusion([
  [
    { docId: 'a', score: 0.9 },
    { docId: 'b', score: 0.4 },
  ],
  [
    { docId: 'b', score: 0.8 },
    { docId: 'c', score: 0.5 },
  ],
])
console.log(
  'RRF fusion ranks doc b first:',
  fused.map((d) => `${d.docId}:${d.score.toFixed(3)}`)
)
