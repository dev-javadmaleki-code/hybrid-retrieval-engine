/**
 * Okapi BM25 lexical index with an inverted-postings in-memory layout:
 * `term → docId → term frequency`. Documents can be added, replaced (same id),
 * and removed; `avgdl` is maintained incrementally so scoring stays O(matching
 * postings) per query.
 */

import type { BM25Options, Document, ScoredDoc } from './types.js'
import { removeStopwords, tokenize } from './tokenizer.js'

/** Sentinel returned when a query produces no usable terms. */
const EMPTY: ScoredDoc[] = []

/**
 * BM25 (Okapi) relevance index.
 *
 * Score for document `d` and query `Q`:
 *
 * ```
 * score(d, Q) = Σ_{t ∈ Q} idf(t) · tf(t, d) · (k1 + 1) /
 *                              (tf(t, d) + k1 · (1 − b + b · |d| / avgdl))
 * idf(t)      = ln(1 + (N − df + 0.5) / (df + 0.5))
 * ```
 *
 * The `+1` inside the logarithm keeps idf strictly positive (the classic
 * Robertson formula can go negative for terms appearing in more than half the
 * corpus), `k1` saturates term frequency, and `b` interpolates between no
 * length normalization (`0`) and full TF normalization by document length
 * relative to the average (`1`).
 */
export class BM25Index {
  private readonly k1: number
  private readonly b: number
  private readonly dropStopwords: boolean

  /** term → docId → term frequency. */
  private readonly postings = new Map<string, Map<string, number>>()
  /** docId → indexed token count (post stopword removal). */
  private readonly docLengths = new Map<string, number>()
  /** docId → indexed terms, kept so `remove` stays O(terms in doc). */
  private readonly docTerms = new Map<string, Set<string>>()
  private docCount = 0
  private totalLength = 0

  constructor(opts: BM25Options = {}) {
    const { k1 = 1.2, b = 0.75, removeStopwords = true } = opts
    if (!Number.isFinite(k1) || k1 < 0) {
      throw new RangeError(`k1 must be a finite number >= 0, got ${k1}`)
    }
    if (!Number.isFinite(b) || b < 0 || b > 1) {
      throw new RangeError(`b must be a finite number in [0, 1], got ${b}`)
    }
    this.k1 = k1
    this.b = b
    this.dropStopwords = removeStopwords
  }

  /** Number of indexed documents. */
  get size(): number {
    return this.docCount
  }

  /**
   * Index (or replace, when the id already exists) a batch of documents.
   * Re-indexing an id is an upsert: the previous version is removed first.
   */
  add(docs: Document[]): void {
    for (const doc of docs) {
      this.remove(doc.id)
      const tokens = this.visibleTokens(doc.text)
      this.docLengths.set(doc.id, tokens.length)
      this.totalLength += tokens.length
      this.docCount += 1

      const terms = new Set<string>()
      for (const token of tokens) {
        let postings = this.postings.get(token.term)
        if (!postings) {
          postings = new Map()
          this.postings.set(token.term, postings)
        }
        postings.set(doc.id, (postings.get(doc.id) ?? 0) + 1)
        terms.add(token.term)
      }
      this.docTerms.set(doc.id, terms)
    }
  }

  /** Remove a document from the index; unknown ids are a no-op. */
  remove(id: string): void {
    if (!this.docTerms.has(id)) return
    const terms = this.docTerms.get(id) ?? new Set<string>()
    for (const term of terms) {
      const postings = this.postings.get(term)
      if (!postings) continue
      postings.delete(id)
      if (postings.size === 0) this.postings.delete(term)
    }
    this.docTerms.delete(id)
    const length = this.docLengths.get(id) ?? 0
    this.docLengths.delete(id)
    this.totalLength -= length
    this.docCount -= 1
  }

  /**
   * Score documents against `query` and return the top `limit` hits
   * (default `10`) sorted by descending score, ties broken by docId for
   * determinism. Documents matching no query term are never returned.
   */
  search(query: string, limit = 10): ScoredDoc[] {
    const queryTokens = this.visibleTokens(query)
    if (queryTokens.length === 0) return EMPTY

    const scores = new Map<string, number>()
    for (const token of queryTokens) {
      const postings = this.postings.get(token.term)
      if (!postings || postings.size === 0) continue
      const df = postings.size
      const idf = Math.log(1 + (this.docCount - df + 0.5) / (df + 0.5))
      for (const [docId, tf] of postings) {
        const docLength = this.docLengths.get(docId) ?? 0
        const avgdl = this.docCount > 0 ? this.totalLength / this.docCount : 0
        const relativeLength = avgdl > 0 ? docLength / avgdl : 1
        const denominator = tf + this.k1 * (1 - this.b + this.b * relativeLength)
        const contribution = (idf * tf * (this.k1 + 1)) / denominator
        scores.set(docId, (scores.get(docId) ?? 0) + contribution)
      }
    }

    return [...scores.entries()]
      .map(([docId, score]) => ({ docId, score }))
      .sort((a, b) => b.score - a.score || (a.docId < b.docId ? -1 : 1))
      .slice(0, Math.max(0, limit))
  }

  /** Tokens of `text` as seen by this index (optionally stopword-filtered). */
  private visibleTokens(text: string) {
    const tokens = tokenize(text)
    return this.dropStopwords ? removeStopwords(tokens) : tokens
  }
}
