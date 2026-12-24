/**
 * Plain-text ingestion: the whole input becomes one section (the engine's
 * parent-block splitting still bounds parent chunks).
 *
 * @module
 */

import type { ParsedContent } from '../core/types.js'

export interface TextParseOptions {
  /** Optional document title. */
  title?: string
}

/**
 * Parse plain text into a single-section {@link ParsedContent}.
 *
 * @param content Raw text. Empty/whitespace-only input is allowed and yields
 * zero chunks downstream.
 */
export function parseText(content: string, options: TextParseOptions = {}): ParsedContent {
  if (typeof content !== 'string') {
    throw new TypeError(`parseText expects a string, got ${typeof content}`)
  }
  return {
    text: content,
    sections:
      content.length === 0
        ? []
        : [
            {
              content,
              charStart: 0,
              charEnd: content.length,
              headingPath: [],
              metadata: {},
            },
          ],
    sourceKind: 'text',
    title: options.title,
  }
}
