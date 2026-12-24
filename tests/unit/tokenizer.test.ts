import { describe, expect, it } from 'vitest'
import * as fc from 'fast-check'
import { DEFAULT_STOPWORDS, bigrams, removeStopwords, tokenize } from '../../src/index.js'

const terms = (text: string): string[] => tokenize(text).map((token) => token.term)

describe('tokenize', () => {
  it('lowercases ASCII letters', () => {
    expect(terms('Hello WORLD')).toEqual(['hello', 'world'])
  })

  it('splits runs on punctuation and symbols', () => {
    expect(terms("don't-stop/here")).toEqual(['don', 't', 'stop', 'here'])
  })

  it('splits runs on emoji and keeps surrounding tokens', () => {
    expect(terms('hey😀you')).toEqual(['hey', 'you'])
  })

  it('keeps unicode letters as part of runs', () => {
    expect(terms('café naïve')).toEqual(['café', 'naïve'])
  })

  it('does not case-fold non-ASCII characters', () => {
    const [token] = tokenize('ÉCOLE')
    expect(token?.raw).toBe('ÉCOLE')
    expect(token?.term).toBe('École')
  })

  it('keeps digits and alphanumeric runs together', () => {
    expect(terms('v2 release 2024')).toEqual(['v2', 'release', '2024'])
  })

  it('emits one token per CJK ideograph', () => {
    expect(terms('人工智能')).toEqual(['人', '工', '智', '能'])
  })

  it('emits one token per kana code point', () => {
    expect(terms('こんにちは')).toEqual(['こ', 'ん', 'に', 'ち', 'は'])
  })

  it('splits CJK-adjacent latin into separate tokens', () => {
    expect(terms('AI人工智能search')).toEqual(['ai', '人', '工', '智', '能', 'search'])
  })

  it('collapses consecutive whitespace of every kind', () => {
    expect(terms('a \n\t \r b')).toEqual(['a', 'b'])
  })

  it('returns an empty stream for the empty string', () => {
    expect(tokenize('')).toEqual([])
  })

  it('returns an empty stream for punctuation-only input', () => {
    expect(tokenize('!!! ... ???')).toEqual([])
  })

  it('preserves original casing in raw and normalizes term', () => {
    const [token] = tokenize('Café')
    expect(token).toEqual({ raw: 'Café', term: 'café', position: 0 })
  })

  it('assigns strictly increasing zero-based positions', () => {
    const tokens = tokenize('the quick, brown fox!')
    expect(tokens.map((token) => token.position)).toEqual([0, 1, 2, 3])
  })

  it('is deterministic: repeated calls produce identical output', () => {
    expect(tokenize('Hello, 世界 v2')).toEqual(tokenize('Hello, 世界 v2'))
  })

  it('property: terms are non-empty, positionally ordered, and ASCII-lowercased', () => {
    const asciiText = fc
      .string({ minLength: 0, maxLength: 80 })
      .filter((s) => /^[\x20-\x7e]*$/.test(s))
    fc.assert(
      fc.property(asciiText, (text) => {
        const tokens = tokenize(text)
        let lastPosition = -1
        for (const token of tokens) {
          expect(token.raw.length).toBeGreaterThan(0)
          expect(token.term).toBe(token.raw.toLowerCase())
          expect(token.position).toBeGreaterThan(lastPosition)
          lastPosition = token.position
          expect(token.term).toMatch(/^[a-z0-9]+$/)
        }
      })
    )
  })
})

describe('removeStopwords', () => {
  it('drops default English stopwords', () => {
    expect(
      removeStopwords(tokenize('the quick brown fox is not a dog')).map((t) => t.term)
    ).toEqual(['quick', 'brown', 'fox', 'dog'])
    expect(removeStopwords(tokenize('the quick brown fox')).map((t) => t.term)).toEqual([
      'quick',
      'brown',
      'fox',
    ])
  })

  it('accepts a custom stopword list', () => {
    const kept = removeStopwords(tokenize('foo bar baz'), ['bar', 'baz'])
    expect(kept.map((token) => token.term)).toEqual(['foo'])
  })

  it('keeps every token when given an empty custom list', () => {
    const tokens = tokenize('the quick brown fox')
    expect(removeStopwords(tokens, []).map((t) => t.term)).toEqual(['the', 'quick', 'brown', 'fox'])
  })

  it('preserves the original positions of surviving tokens', () => {
    const kept = removeStopwords(tokenize('the quick and brown'))
    expect(kept.map((token) => token.position)).toEqual([1, 3])
  })

  it('returns an empty array when every token is a stopword', () => {
    expect(removeStopwords(tokenize('the of and'))).toEqual([])
  })
})

describe('DEFAULT_STOPWORDS', () => {
  it('is an English stopword list of roughly 50 entries', () => {
    expect(DEFAULT_STOPWORDS.length).toBeGreaterThanOrEqual(45)
    expect(DEFAULT_STOPWORDS.length).toBeLessThanOrEqual(60)
    expect(DEFAULT_STOPWORDS).toContain('the')
    expect(DEFAULT_STOPWORDS).toContain('and')
    expect(DEFAULT_STOPWORDS).toContain('which')
  })
})

describe('bigrams', () => {
  it('joins adjacent terms with a single space', () => {
    expect(bigrams(['new', 'york', 'city'])).toEqual(['new york', 'york city'])
  })

  it('returns nothing for fewer than two terms', () => {
    expect(bigrams([])).toEqual([])
    expect(bigrams(['solo'])).toEqual([])
  })

  it('is deterministic for CJK unigrams', () => {
    expect(bigrams(['人', '工', '智', '能'])).toEqual(['人 工', '工 智', '智 能'])
  })
})
