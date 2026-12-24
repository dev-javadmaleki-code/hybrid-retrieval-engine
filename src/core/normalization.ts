/**
 * Query/text normalization: NFKC, case folding, whitespace control.
 *
 * Applied to queries and indexed text before tokenization. Every step is
 * configurable; all steps are pure functions over strings.
 *
 * Case folding uses `String.prototype.toLowerCase` plus a small documented
 * set of full Unicode case folds (ß → ss) because `toLowerCase` is not a
 * complete case fold. This keeps normalization deterministic and Unicode-aware
 * without pulling in a full case-folding table.
 *
 * @module
 */

import type { NormalizationConfig } from './types.js'

/** Documented full case folds beyond what `toLowerCase` provides. */
const FULL_CASE_FOLDS: Readonly<Record<string, string>> = {
  ß: 'ss',
  ẛ: 'ṡ',
}

/** Default normalization configuration. */
export const DEFAULT_NORMALIZATION: NormalizationConfig = {
  nfkc: true,
  caseFold: true,
  trim: true,
  collapseWhitespace: true,
}

/** Resolve a partial normalization config against defaults. */
export function resolveNormalizationConfig(
  partial: Partial<NormalizationConfig> | undefined
): NormalizationConfig {
  return { ...DEFAULT_NORMALIZATION, ...partial }
}

/**
 * Normalize a string under the given configuration.
 *
 * Steps (in order): NFKC → case fold → internal whitespace collapse → trim.
 */
export function normalizeText(text: string, config: NormalizationConfig): string {
  let out = text
  if (config.nfkc) {
    out = out.normalize('NFKC')
  }
  if (config.caseFold) {
    out = out.toLowerCase().replace(/ẛ|ß/g, (ch) => FULL_CASE_FOLDS[ch] ?? ch)
  }
  if (config.collapseWhitespace) {
    out = out.replace(/\s+/g, ' ')
  }
  if (config.trim) {
    out = out.trim()
  }
  return out
}
