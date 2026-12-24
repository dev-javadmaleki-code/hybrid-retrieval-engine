/**
 * Deterministic, Unicode-aware tokenizer for lexical indexing and query
 * parsing.
 *
 * Tokens are maximal runs of Unicode letters or numbers (`\p{L}\p{N}`); every
 * other character is a separator. An optional English stopword list is applied
 * after splitting; stopword removal affects term frequencies, document lengths,
 * and therefore BM25 statistics consistently.
 *
 * @module
 */

import type { TokenizerConfig } from './types.js'

/**
 * Small, conservative English stopword list. Kept intentionally short so
 * domain-specific corpora are not over-pruned.
 */
export const ENGLISH_STOPWORDS: ReadonlySet<string> = new Set([
  'a',
  'an',
  'and',
  'are',
  'as',
  'at',
  'be',
  'but',
  'by',
  'for',
  'if',
  'in',
  'into',
  'is',
  'it',
  'its',
  'no',
  'not',
  'of',
  'on',
  'or',
  'such',
  'that',
  'the',
  'their',
  'then',
  'there',
  'these',
  'they',
  'this',
  'to',
  'was',
  'will',
  'with',
])

/** Default tokenizer configuration: built-in stopwords enabled. */
export const DEFAULT_TOKENIZER: TokenizerConfig = {
  stopwords: true,
}

/** Resolved stopword set: `null` when stopword removal is disabled. */
export type ResolvedStopwords = ReadonlySet<string> | null

/** Resolve a tokenizer config into a concrete stopword set. */
export function resolveStopwords(config: Partial<TokenizerConfig> | undefined): ResolvedStopwords {
  const stopwords = config?.stopwords ?? DEFAULT_TOKENIZER.stopwords
  if (stopwords === false) return null
  if (stopwords === true) return ENGLISH_STOPWORDS
  return new Set(stopwords)
}

/**
 * Split already-normalized text into tokens (letters/numbers runs), dropping
 * stopwords.
 */
export function tokenize(text: string, stopwords: ResolvedStopwords): string[] {
  const raw = text.split(/[^\p{L}\p{N}]+/u)
  if (stopwords === null) {
    return raw.filter((t) => t.length > 0)
  }
  const out: string[] = []
  for (const t of raw) {
    if (t.length > 0 && !stopwords.has(t)) out.push(t)
  }
  return out
}

/**
 * Count token occurrences into a term → frequency map.
 *
 * @param tokens Token list (already stopword-filtered).
 */
export function termFrequencies(tokens: readonly string[]): Map<string, number> {
  const tf = new Map<string, number>()
  for (const t of tokens) {
    tf.set(t, (tf.get(t) ?? 0) + 1)
  }
  return tf
}
