/**
 * Tokenization utilities shared by the BM25 and vector retrieval stages.
 *
 * The tokenizer is deliberately simple and deterministic: ASCII lowercasing,
 * alphanumeric run splitting (Unicode letters and digits are kept), and
 * single-code-point tokens for CJK ideographs and kana so that Chinese,
 * Japanese, and Korean text still produces useful unigram/bigram features.
 */

/** A single token with its original casing and its position in the stream. */
export interface Token {
  /** The token exactly as it appeared in the source text. */
  raw: string
  /** Normalized form: ASCII-lowercased, otherwise unchanged. */
  term: string
  /** Zero-based index of the token within the token stream. */
  position: number
}

/**
 * Default English stopword list (~50 entries) used by
 * {@link removeStopwords} when no custom list is supplied.
 */
export const DEFAULT_STOPWORDS: readonly string[] = [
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
  'were',
  'will',
  'with',
  'about',
  'after',
  'all',
  'also',
  'any',
  'because',
  'can',
  'could',
  'from',
  'had',
  'has',
  'have',
  'how',
  'when',
  'where',
  'which',
  'who',
  'you',
  'your',
]

/** Unicode code-point ranges treated as CJK ideographs or kana. */
const CJK_RANGES: ReadonlyArray<readonly [number, number]> = [
  [0x3041, 0x30ff], // Hiragana + Katakana
  [0x31f0, 0x31ff], // Katakana phonetic extensions
  [0x3400, 0x4dbf], // CJK Unified Ideographs Extension A
  [0x4e00, 0x9fff], // CJK Unified Ideographs
  [0xf900, 0xfaff], // CJK Compatibility Ideographs
]

function isCjk(codePoint: number): boolean {
  return CJK_RANGES.some(([lo, hi]) => codePoint >= lo && codePoint <= hi)
}

function isAlphanumeric(char: string): boolean {
  // Unicode letters (\p{L}, incl. marks) and digits (\p{N}); underscore is
  // deliberately excluded so punctuation always splits runs.
  return /\p{L}|\p{N}/u.test(char)
}

function lowerAscii(char: string): string {
  const code = char.charCodeAt(0)
  if (code >= 65 && code <= 90) {
    return String.fromCharCode(code + 32)
  }
  return char
}

/**
 * Tokenize `text` into a positional token stream.
 *
 * Rules:
 * - Runs of Unicode letters/digits form one token (`"v2"` → `v2`).
 * - Each CJK ideograph/kana code point is its own token, so
 *   `"人工智能"` yields the tokens `人`, `工`, `智`, `能`.
 * - Punctuation, symbols, and whitespace separate tokens; consecutive
 *   whitespace is collapsed by construction.
 * - `term` is the ASCII-lowercased form of `raw`; non-ASCII characters are
 *   left untouched to stay locale-free and deterministic.
 *
 * @example
 * tokenize('Hello, v2 世界') // [{ raw: 'Hello', term: 'hello', position: 0 }, ...]
 */
export function tokenize(text: string): Token[] {
  const tokens: Token[] = []
  let raw = ''
  const flush = (): void => {
    if (raw.length === 0) return
    tokens.push({ raw, term: raw.split('').map(lowerAscii).join(''), position: tokens.length })
    raw = ''
  }

  for (const char of text) {
    const codePoint = char.codePointAt(0) ?? 0
    if (isCjk(codePoint)) {
      flush()
      tokens.push({ raw: char, term: lowerAscii(char), position: tokens.length })
    } else if (isAlphanumeric(char)) {
      raw += char
    } else {
      flush()
    }
  }
  flush()
  return tokens
}

/**
 * Remove tokens whose `term` appears in `stopwords` (defaults to
 * {@link DEFAULT_STOPWORDS}). Positions of surviving tokens are preserved so
 * downstream code can still reason about original ordering.
 *
 * @example
 * removeStopwords(tokenize('the quick brown fox')).map((t) => t.term)
 * // ['quick', 'brown', 'fox']
 */
export function removeStopwords(tokens: Token[], stopwords?: string[]): Token[] {
  const blocklist = new Set(stopwords ?? DEFAULT_STOPWORDS)
  return tokens.filter((token) => !blocklist.has(token.term))
}

/**
 * Produce the space-joined bigrams of an ordered term list, e.g.
 * `['new', 'york', 'city']` → `['new york', 'york city']`. Because terms never
 * contain spaces, the join is collision-free. Lists with fewer than two terms
 * yield an empty array.
 */
export function bigrams(terms: string[]): string[] {
  const result: string[] = []
  for (let i = 0; i + 1 < terms.length; i++) {
    const left = terms[i]
    const right = terms[i + 1]
    if (left === undefined || right === undefined) continue
    result.push(`${left} ${right}`)
  }
  return result
}
