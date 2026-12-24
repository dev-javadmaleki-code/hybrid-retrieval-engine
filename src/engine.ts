/**
 * The `HybridEngine` orchestrates the full retrieval pipeline: a persistent
 * {@link DocumentStore}, a BM25 lexical index, a vector index over embeddings
 * from an {@link EmbeddingFunction}, and reciprocal-rank fusion of the two
 * ranked candidate lists into the final top-k.
 */

import { BM25Index } from './bm25.js'
import { reciprocalRankFusion } from './rrf.js'
import { InMemoryStore } from './storage.js'
import type { DocumentStore } from './storage.js'
import { removeStopwords, tokenize } from './tokenizer.js'
import type {
  BM25Options,
  Document,
  HybridEngineOptions,
  RetrievalSource,
  SearchHit,
  SearchMode,
  SearchOptions,
} from './types.js'
import { HashingEmbedder, topK } from './vector.js'
import type { EmbeddingFunction } from './vector.js'

/** Default number of results returned by {@link HybridEngine.search}. */
const DEFAULT_K = 10
/** Default BM25 oversampling factor (`k * 50` candidates before fusion). */
const DEFAULT_CANDIDATE_MULTIPLIER = 50
/** Fixed vector-stage candidate pool (spec: "vector top-50"). */
const VECTOR_CANDIDATES = 50
/** Snippet window size, in tokens. */
const SNIPPET_WINDOW = 24

/**
 * Local-first hybrid retrieval engine.
 *
 * ```ts
 * const engine = new HybridEngine()
 * await engine.upsert([{ id: 'a', text: 'SQLite storage for embeddings' }])
 * const hits = await engine.search('sqlite embeddings')
 * ```
 */
export class HybridEngine {
  private readonly store: DocumentStore
  private readonly embed: EmbeddingFunction
  private readonly bm25Options: BM25Options
  private bm25: BM25Index
  private readonly rrfK: number
  private readonly weights: number[]
  private vectors = new Map<string, number[]>()

  constructor(opts: HybridEngineOptions = {}) {
    this.store = opts.store ?? new InMemoryStore()
    this.embed = opts.embed ?? new HashingEmbedder()
    this.bm25Options = opts.bm25 ?? {}
    this.bm25 = new BM25Index(this.bm25Options)
    this.rrfK = opts.rrfK ?? 60
    this.weights = opts.weights ?? [0.5, 0.5]

    if (!Number.isFinite(this.rrfK) || this.rrfK < 0) {
      throw new RangeError(`rrfK must be a finite number >= 0, got ${this.rrfK}`)
    }
    if (this.weights.length !== 2) {
      throw new RangeError(
        `weights must contain exactly two entries [bm25Weight, vectorWeight], ` +
          `got ${this.weights.length}`
      )
    }
    for (const [index, weight] of this.weights.entries()) {
      if (!Number.isFinite(weight) || weight < 0) {
        throw new RangeError(`weights[${index}] must be a finite number >= 0, got ${weight}`)
      }
    }
  }

  /**
   * Insert or replace documents (matching ids are updated in place), then
   * rebuild both retrieval indexes from the full store contents. Rebuilding
   * keeps BM25 statistics (df, avgdl) and embeddings consistent after any
   * mutation; see the README's performance section for the trade-offs.
   */
  async upsert(docs: Document[]): Promise<void> {
    await this.store.add(docs)
    const all = await this.store.getAll()

    const index = new BM25Index(this.bm25Options)
    index.add(all)
    this.bm25 = index

    const vectors = new Map<string, number[]>()
    if (all.length > 0) {
      const embeddings = await this.embed.embed(all.map((doc) => doc.text))
      if (embeddings.length !== all.length) {
        throw new RangeError(
          `embed function returned ${embeddings.length} vectors for ${all.length} texts`
        )
      }
      for (const [i, doc] of all.entries()) {
        const vector = embeddings[i]
        if (!vector) continue
        vectors.set(doc.id, vector)
      }
    }
    this.vectors = vectors
  }

  /**
   * Search the corpus.
   *
   * - `'hybrid'` (default): BM25 top `k × candidateMultiplier` and vector
   *   top-50 candidates are fused with weighted RRF; the fused order is then
   *   filtered and truncated to `k`.
   * - `'bm25'` / `'vector'`: the single index answers directly (scores are
   *   raw BM25 / cosine values and are not comparable across modes). The
   *   vector stage only returns strictly positive similarities.
   *
   * Hits carry `sources` (which stages surfaced the document), the stored
   * text/metadata, and a `snippet` built from the best ~24-token window with
   * query-term matches wrapped in `[[ ]]`.
   *
   * Queries whose BM25-visible term set is empty (blank, punctuation-only,
   * or stopword-only) return no results in every mode.
   */
  async search(query: string, opts: SearchOptions = {}): Promise<SearchHit[]> {
    const k = opts.k ?? DEFAULT_K
    if (!Number.isInteger(k) || k < 1) {
      throw new RangeError(`k must be an integer >= 1, got ${k}`)
    }
    const mode: SearchMode = opts.mode ?? 'hybrid'
    const multiplier = opts.candidateMultiplier ?? DEFAULT_CANDIDATE_MULTIPLIER
    if (!Number.isFinite(multiplier) || multiplier < 1) {
      throw new RangeError(`candidateMultiplier must be a number >= 1, got ${multiplier}`)
    }

    const queryTerms = this.queryTerms(query)
    if (queryTerms.size === 0) return []

    if (mode === 'bm25') {
      const scored = this.bm25.search(query, Math.max(k * multiplier, k))
      return this.toHits(scored, ['bm25'], k, queryTerms, opts.filter)
    }

    const queryVector = (await this.embed.embed([query]))[0]
    if (!queryVector) {
      throw new RangeError('embed function returned no vector for the query')
    }

    if (mode === 'vector') {
      const scored = this.vectorCandidates(queryVector, k)
      return this.toHits(scored, ['vector'], k, queryTerms, opts.filter)
    }

    // Hybrid: oversampled candidate lists -> weighted RRF -> filter -> top k.
    const bm25List = this.bm25.search(query, Math.max(k * multiplier, k))
    const vectorList = this.vectorCandidates(queryVector, k)
    const fused = reciprocalRankFusion([bm25List, vectorList], {
      k: this.rrfK,
      weights: this.weights,
    })

    const bm25Ids = new Set(bm25List.map((doc) => doc.docId))
    const vectorIds = new Set(vectorList.map((doc) => doc.docId))
    const sources = (docId: string): RetrievalSource[] => {
      const list: RetrievalSource[] = []
      if (bm25Ids.has(docId)) list.push('bm25')
      if (vectorIds.has(docId)) list.push('vector')
      return list
    }

    const hits: SearchHit[] = []
    for (const scored of fused) {
      if (hits.length >= k) break
      const doc = await this.store.get(scored.docId)
      if (!doc) continue // removed from the store without a rebuild
      if (opts.filter && !opts.filter(doc)) continue
      hits.push({
        id: doc.id,
        score: scored.score,
        text: doc.text,
        metadata: doc.metadata === undefined ? undefined : { ...doc.metadata },
        sources: sources(doc.id),
        snippet: buildSnippet(doc.text, queryTerms),
      })
    }
    return hits
  }

  /**
   * Vector-stage candidate list: cosine top-50 (at least `k`), keeping only
   * strictly positive similarities — documents with zero or negative cosine
   * have no similarity signal and would only inject noise into the fusion.
   */
  private vectorCandidates(queryVector: number[], k: number) {
    return topK(this.vectors, queryVector, Math.max(VECTOR_CANDIDATES, k)).filter(
      (doc) => doc.score > 0
    )
  }

  /**
   * Terms of the query as seen by the BM25 stage (and by snippet
   * highlighting): tokenized, and stopword-filtered when the BM25 index is
   * configured to drop stopwords.
   */
  private queryTerms(query: string): Set<string> {
    const tokens = tokenize(query)
    const visible = this.bm25Options.removeStopwords === false ? tokens : removeStopwords(tokens)
    return new Set(visible.map((token) => token.term))
  }

  /** Materialize scored docs into hits with filter + truncation. */
  private async toHits(
    scored: { docId: string; score: number }[],
    sources: RetrievalSource[],
    k: number,
    queryTerms: Set<string>,
    filter?: (doc: Document) => boolean
  ): Promise<SearchHit[]> {
    const hits: SearchHit[] = []
    for (const candidate of scored) {
      if (hits.length >= k) break
      const doc = await this.store.get(candidate.docId)
      if (!doc) continue
      if (filter && !filter(doc)) continue
      hits.push({
        id: doc.id,
        score: candidate.score,
        text: doc.text,
        metadata: doc.metadata === undefined ? undefined : { ...doc.metadata },
        sources: [...sources],
        snippet: buildSnippet(doc.text, queryTerms),
      })
    }
    return hits
  }
}

/**
 * Build a snippet from the highest-scoring window of ~24 tokens: the window
 * with the most query-term matches (earliest window wins ties), rendered with
 * matched tokens wrapped in `[[ ]]`. Documents with no matches use the first
 * window; texts with no tokens at all produce an empty string.
 */
export function buildSnippet(
  text: string,
  queryTerms: Set<string>,
  windowSize = SNIPPET_WINDOW
): string {
  const tokens = tokenize(text)
  if (tokens.length === 0) return ''

  const size = Math.min(windowSize, tokens.length)
  const matched: number[] = tokens.map((token) => (queryTerms.has(token.term) ? 1 : 0))

  let bestStart = 0
  let running = matched.slice(0, size).reduce((sum, value) => sum + value, 0)
  let bestScore = running
  for (let start = 1; start + size <= tokens.length; start++) {
    running -= matched[start - 1] ?? 0
    running += matched[start + size - 1] ?? 0
    if (running > bestScore) {
      bestScore = running
      bestStart = start
    }
  }

  return tokens
    .slice(bestStart, bestStart + size)
    .map((token) => (queryTerms.has(token.term) ? `[[${token.raw}]]` : token.raw))
    .join(' ')
}
