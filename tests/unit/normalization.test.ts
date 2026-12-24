import { describe, expect, it } from 'vitest'

import {
  DEFAULT_NORMALIZATION,
  normalizeText,
  resolveNormalizationConfig,
} from '../../src/core/normalization.js'

describe('normalizeText', () => {
  it('applies NFKC by default (compatibility decomposition)', () => {
    // U+FB01 (ﬁ ligature) → NFKC → "fi"
    expect(normalizeText('\uFB01le', DEFAULT_NORMALIZATION)).toBe('file')
    // Full-width Ａ → A
    expect(normalizeText('\uFF21', DEFAULT_NORMALIZATION)).toBe('a')
  })

  it('case-folds ASCII and German sharp s', () => {
    expect(normalizeText('Straße', DEFAULT_NORMALIZATION)).toBe('strasse')
    expect(normalizeText('HELLO World', DEFAULT_NORMALIZATION)).toBe('hello world')
  })

  it('case-folds the long-s-with-dot special case beyond toLowerCase', () => {
    // U+1E9B (ẛ) is unchanged by toLowerCase; full case fold maps it to ṡ.
    expect(normalizeText('\u1E9B', DEFAULT_NORMALIZATION)).toBe('\u1E61')
  })

  it('trims and collapses internal whitespace', () => {
    expect(normalizeText('  a\tb  \n c  ', DEFAULT_NORMALIZATION)).toBe('a b c')
  })

  it('is idempotent', () => {
    const input = '  MiXeD\tContent ﬁ  '
    const once = normalizeText(input, DEFAULT_NORMALIZATION)
    expect(normalizeText(once, DEFAULT_NORMALIZATION)).toBe(once)
  })

  it('respects disabled steps', () => {
    const config = resolveNormalizationConfig({
      nfkc: false,
      caseFold: false,
      trim: false,
      collapseWhitespace: false,
    })
    expect(normalizeText('  MiXeD  Content ', config)).toBe('  MiXeD  Content ')
  })

  it('trim without collapse keeps internal whitespace', () => {
    const config = resolveNormalizationConfig({ collapseWhitespace: false })
    expect(normalizeText(' a  b ', config)).toBe('a  b')
  })

  it('NFKC can be disabled independently', () => {
    const config = resolveNormalizationConfig({ nfkc: false })
    // The ligature is preserved; case folding still applies.
    expect(normalizeText('\uFB01le', config)).toBe('\uFB01le')
  })

  it('resolveNormalizationConfig fills defaults from partial input', () => {
    expect(resolveNormalizationConfig(undefined)).toEqual(DEFAULT_NORMALIZATION)
    expect(resolveNormalizationConfig({ trim: false })).toEqual({
      ...DEFAULT_NORMALIZATION,
      trim: false,
    })
  })
})
