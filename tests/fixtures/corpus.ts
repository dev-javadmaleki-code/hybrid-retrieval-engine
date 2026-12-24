import type { Document } from '../../src/types.js'

/**
 * Integration corpus (~10 documents) designed so that hybrid retrieval
 * demonstrably beats either single stage:
 *
 * - `sqlite-notes` is the *exact keyword* document: it repeats the corpus-rare
 *   term `sqlite` (df = 2), so idf-weighted BM25 ranks it first, while the
 *   idf-blind hashing embedder ranks it mid-pack because its mass is
 *   concentrated on a single query unigram.
 * - `hybrid-design` is the *topically related* document: it carries the
 *   corpus-common terms `hybrid` / `retrieval` / `engine` / `storage` (df = 6
 *   each) plus the query bigrams `hybrid retrieval` / `retrieval engine`, so
 *   cosine similarity ranks it first while BM25 discounts its low-idf terms
 *   below the sqlite-heavy docs.
 * - Distractors are single-stage specialists: sqlite-heavy docs that win BM25
 *   only, and common-term docs that win cosine only, plus near-irrelevant
 *   docs that carry just one or two common terms to keep their idf low.
 *
 * The query mixes both vocabularies: "hybrid retrieval engine with sqlite
 * storage".
 */
export const HYBRID_QUERY = 'hybrid retrieval engine with sqlite storage'

export const CORPUS: Document[] = [
  {
    id: 'sqlite-notes',
    text: 'sqlite notes: sqlite locks, sqlite pages, sqlite journals, sqlite checkpoints, sqlite vacuum',
    metadata: { category: 'database', year: 2024 },
  },
  {
    id: 'hybrid-design',
    text: 'hybrid retrieval engine storage patterns fuse keyword rankings with vector rankings',
    metadata: { category: 'search', year: 2025 },
  },
  {
    id: 'sqlite-migration',
    text: 'sqlite migration checklist: sqlite backup steps, sqlite restore drills, sqlite vacuum runs',
    metadata: { category: 'database', year: 2023 },
  },
  {
    id: 'hybrid-cars',
    text: 'hybrid engine cars with storage space reviewed for families',
    metadata: { category: 'automotive', year: 2024 },
  },
  {
    id: 'engine-racks',
    text: 'engine storage racks and retrieval winches for warehouse floors',
    metadata: { category: 'logistics', year: 2022 },
  },
  {
    id: 'search-guide',
    text: 'search engine storage optimization and retrieval guide for cloud indices',
    metadata: { category: 'search', year: 2023 },
  },
  {
    id: 'sourdough',
    text: 'hybrid sourdough starter experiments with rye flour and timing',
    metadata: { category: 'cooking', year: 2025 },
  },
  {
    id: 'pantry',
    text: 'storage and retrieval tips for hybrid vegetable varieties, drying racks, and cool pantries',
    metadata: { category: 'cooking', year: 2021 },
  },
  {
    id: 'cognition',
    text: 'memory retrieval studies measure recall latency, the engine of episodic memory, across groups',
    metadata: { category: 'psychology', year: 2024 },
  },
  {
    id: 'steamships',
    text: 'hybrid steam engine and sail rigs on trade routes with cargo storage and retrieval across oceans',
    metadata: { category: 'history', year: 2020 },
  },
]

/** Documents the hybrid stage is expected to surface together in its top 2. */
export const KEYWORD_DOC = 'sqlite-notes'
export const SEMANTIC_DOC = 'hybrid-design'
