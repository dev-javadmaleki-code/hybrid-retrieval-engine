/**
 * Recursive, layout-aware chunking with parent–child relationships.
 *
 * Chunking proceeds in three levels:
 *
 * 1. **Document → sections** — performed by the ingestion parsers (markdown
 *    headings, PDF pages, whole text). Sections tile the document exactly.
 * 2. **Section → parents** — context blocks of at most `maxParentChars`
 *    characters, split at paragraph boundaries. Parents are stored for
 *    "retrieve small, return big" workflows (`granularity: 'parent'`).
 * 3. **Parent → children** — recursive splitting by separator priority
 *    (paragraph → line → sentence-ish → space → hard split), then greedy
 *    merging into chunks of at most `chunkSize` characters with at most
 *    `chunkOverlap` characters carried into the next chunk.
 *
 * Invariants maintained by construction (and checked by property tests):
 *
 * - **No content loss** — every character of the source text is covered by at
 *   least one child chunk.
 * - **Size bound** — every child chunk is at most `chunkSize` characters.
 * - **Exact slices** — every chunk's content equals
 *   `documentText.slice(charStart, charEnd)`; chunks never invent content.
 * - **Overlap bound** — consecutive child chunks within one parent overlap by
 *   at most `chunkOverlap` characters (overlap can be smaller when an
 *   unbreakable piece forces a boundary; never negative — no gaps).
 *
 * @module
 */

import { createHash } from 'node:crypto'

import { ConfigurationError } from './errors.js'
import type { Chunk, ChunkingConfig, ChunkingResult, ParsedDocument } from './types.js'

/** Default separator priority: most structural first. */
export const DEFAULT_SEPARATORS: readonly string[] = ['\n\n', '\n', '. ', ' ']

/** Default chunking configuration. */
export const DEFAULT_CHUNKING: ChunkingConfig = {
  chunkSize: 1000,
  chunkOverlap: 120,
  separators: DEFAULT_SEPARATORS,
  maxParentChars: 6000,
}

/** A contiguous slice of source text with absolute offsets. */
interface Piece {
  readonly start: number
  readonly end: number
  readonly content: string
}

/** A character range within the document text. */
interface Range {
  readonly start: number
  readonly end: number
}

/** Resolved chunker options. */
export interface ChunkerOptions {
  chunking: ChunkingConfig
  /**
   * Token counter used to fill `Chunk.tokenCount` (the indexed, post-stopword
   * token count). Supplied by the engine so tokenizer configuration stays
   * consistent between indexing and querying.
   */
  countTokens: (content: string) => number
}

/**
 * Validate and resolve a partial chunking config against defaults.
 *
 * `chunkOverlap` scales with `chunkSize` when only the size is overridden:
 * the default overlap (120 at the default size of 1000) is capped at
 * `floor(chunkSize / 8)` so that a smaller requested size never collides with
 * the default overlap. An explicitly provided overlap is validated strictly.
 */
export function resolveChunkingConfig(
  partial: Partial<ChunkingConfig> | undefined = {}
): ChunkingConfig {
  const chunkSize = partial.chunkSize ?? DEFAULT_CHUNKING.chunkSize
  const config = {
    ...DEFAULT_CHUNKING,
    ...partial,
    chunkOverlap:
      partial.chunkOverlap ?? Math.min(DEFAULT_CHUNKING.chunkOverlap, Math.floor(chunkSize / 8)),
  }
  const { chunkOverlap, maxParentChars } = config
  if (!Number.isInteger(chunkSize) || chunkSize < 16) {
    throw new ConfigurationError('chunkSize must be an integer >= 16', { chunkSize })
  }
  if (!Number.isInteger(chunkOverlap) || chunkOverlap < 0) {
    throw new ConfigurationError('chunkOverlap must be an integer >= 0', { chunkOverlap })
  }
  if (chunkOverlap >= chunkSize) {
    throw new ConfigurationError('chunkOverlap must be smaller than chunkSize', {
      chunkOverlap,
      chunkSize,
    })
  }
  if (!Number.isInteger(maxParentChars) || maxParentChars < chunkSize) {
    throw new ConfigurationError('maxParentChars must be an integer >= chunkSize', {
      maxParentChars,
      chunkSize,
    })
  }
  for (const sep of config.separators) {
    if (typeof sep !== 'string' || sep.length === 0) {
      throw new ConfigurationError('separators must be non-empty strings', { separator: sep })
    }
  }
  return config
}

/**
 * Split `text` into pieces at `separator` occurrences, keeping the separator
 * attached to the end of the preceding piece. Pieces tile `text` exactly.
 */
function splitKeepingSeparator(text: string, separator: string): Piece[] {
  const pieces: Piece[] = []
  let start = 0
  let index = text.indexOf(separator, start)
  while (index !== -1) {
    const end = index + separator.length
    pieces.push({ start, end, content: text.slice(start, end) })
    start = end
    index = text.indexOf(separator, start)
  }
  if (start < text.length) {
    pieces.push({ start, end: text.length, content: text.slice(start) })
  }
  return pieces
}

/**
 * Hard-split unbreakable text into slices of at most `chunkSize` characters
 * where consecutive slices share `chunkOverlap` characters (step =
 * `chunkSize − chunkOverlap`). Used only when no configured separator occurs.
 */
function hardSplit(text: string, base: number, chunkSize: number, overlap: number): Piece[] {
  const step = Math.max(1, chunkSize - overlap)
  const pieces: Piece[] = []
  let offset = 0
  while (offset < text.length) {
    const end = Math.min(offset + chunkSize, text.length)
    pieces.push({ start: base + offset, end: base + end, content: text.slice(offset, end) })
    if (end >= text.length) break
    offset += step
  }
  return pieces
}

/**
 * Recursively split text into pieces of at most `chunkSize` characters,
 * preferring earlier (more structural) separators, falling back to a hard
 * split when no separator occurs in the text. All offsets are absolute
 * (`base` + local offset).
 */
function recursiveSplit(
  text: string,
  base: number,
  separators: readonly string[],
  chunkSize: number,
  overlap: number
): Piece[] {
  if (text.length <= chunkSize) {
    return text.length === 0 ? [] : [{ start: base, end: base + text.length, content: text }]
  }
  let separator: string | null = null
  for (const sep of separators) {
    if (text.includes(sep)) {
      separator = sep
      break
    }
  }
  if (separator === null) {
    return hardSplit(text, base, chunkSize, overlap)
  }
  const rest = separators.slice(separators.indexOf(separator) + 1)
  const pieces: Piece[] = []
  for (const piece of splitKeepingSeparator(text, separator)) {
    if (piece.content.length <= chunkSize) {
      pieces.push(piece)
    } else {
      pieces.push(...recursiveSplit(piece.content, base + piece.start, rest, chunkSize, overlap))
    }
  }
  return pieces
}

/**
 * Greedily merge pieces into chunk ranges of at most `chunkSize` characters.
 * When a chunk is emitted, up to `chunkOverlap` characters of trailing pieces
 * are carried into the next chunk (trimmed from the front until they fit
 * alongside the next piece).
 */
function chunkRange(text: string, base: number, config: ChunkingConfig): Range[] {
  const { chunkSize, chunkOverlap, separators } = config
  const pieces = recursiveSplit(text, base, separators, chunkSize, chunkOverlap)
  const ranges: Range[] = []
  let current: Piece[] = []
  let currentLength = 0

  const emitCurrent = (): void => {
    const first = current[0]
    const last = current[current.length - 1]
    if (first !== undefined && last !== undefined) {
      ranges.push({ start: first.start, end: last.end })
    }
  }

  for (const piece of pieces) {
    if (currentLength + piece.content.length > chunkSize && current.length > 0) {
      emitCurrent()

      // Carry trailing pieces totalling <= chunkOverlap characters…
      const carry: Piece[] = []
      let carryLength = 0
      for (let i = current.length - 1; i >= 0; i--) {
        const candidate = current[i]
        if (candidate === undefined || carryLength + candidate.content.length > chunkOverlap) {
          break
        }
        carry.unshift(candidate)
        carryLength += candidate.content.length
      }
      // …and trim the carry from the front until it fits with the next piece.
      while (carry.length > 0 && carryLength + piece.content.length > chunkSize) {
        const dropped = carry.shift()
        if (dropped === undefined) break
        carryLength -= dropped.content.length
      }
      current = carry
      currentLength = carryLength
    }
    current.push(piece)
    currentLength += piece.content.length
  }
  if (current.length > 0) {
    emitCurrent()
  }
  return ranges.filter((r) => r.end > r.start)
}

/** Split a section into parent block ranges of at most `maxParentChars`. */
function parentRanges(content: string, base: number, config: ChunkingConfig): Range[] {
  if (content.length <= config.maxParentChars) {
    return content.length === 0 ? [] : [{ start: base, end: base + content.length }]
  }
  // Split at paragraph boundaries first (recursive split with paragraph-only
  // priority), then merge into blocks of at most maxParentChars without overlap.
  const paragraphs = splitKeepingSeparator(content, '\n\n')
  const ranges: Range[] = []
  let start = -1
  let end = -1
  for (const paragraph of paragraphs) {
    const absolute = { start: base + paragraph.start, end: base + paragraph.end }
    if (start === -1) {
      start = absolute.start
      end = absolute.end
    } else if (absolute.end - start <= config.maxParentChars) {
      end = absolute.end
    } else {
      ranges.push({ start, end })
      start = absolute.start
      end = absolute.end
    }
  }
  if (start !== -1) ranges.push({ start, end })
  return ranges.filter((r) => r.end > r.start)
}

/** Deterministic chunk id: sha256(document id + NUL + zero-padded ordinal). */
function chunkId(documentId: string, ordinal: number): string {
  return createHash('sha256')
    .update(`${documentId}\u0000${String(ordinal).padStart(6, '0')}`)
    .digest('hex')
}

/**
 * Chunk a parsed document into parent and child chunks.
 *
 * Parents cover sections (bounded by `maxParentChars`); children tile each
 * parent with the configured size and overlap. Both kinds receive metadata
 * describing the section they came from (format, heading path, page).
 */
export function chunkDocument(document: ParsedDocument, options: ChunkerOptions): ChunkingResult {
  const chunks: Chunk[] = []

  for (let sectionIndex = 0; sectionIndex < document.sections.length; sectionIndex++) {
    const section = document.sections[sectionIndex]
    if (section === undefined || section.charEnd <= section.charStart) continue

    const sectionMeta = {
      format: document.sourceKind,
      heading: section.headingPath.length > 0 ? section.headingPath.join(' > ') : null,
      page: section.page ?? null,
      sectionOrdinal: sectionIndex,
      ...section.metadata,
    }

    const parents = parentRanges(section.content, section.charStart, options.chunking)
    for (let blockIndex = 0; blockIndex < parents.length; blockIndex++) {
      const parent = parents[blockIndex]
      if (parent === undefined) continue
      const parentMeta = { ...sectionMeta, blockOrdinal: blockIndex, role: 'parent' }
      const parentChunk: Chunk = {
        id: '',
        documentId: document.id,
        parentId: null,
        ordinal: 0,
        content: document.text.slice(parent.start, parent.end),
        charStart: parent.start,
        charEnd: parent.end,
        tokenCount: options.countTokens(document.text.slice(parent.start, parent.end)),
        isParent: true,
        metadata: parentMeta,
      }
      chunks.push(parentChunk)

      const childRanges = chunkRange(
        document.text.slice(parent.start, parent.end),
        parent.start,
        options.chunking
      )
      for (const range of childRanges) {
        chunks.push({
          id: '',
          documentId: document.id,
          parentId: null, // linked to the parent once ids are assigned
          ordinal: 0,
          content: document.text.slice(range.start, range.end),
          charStart: range.start,
          charEnd: range.end,
          tokenCount: options.countTokens(document.text.slice(range.start, range.end)),
          isParent: false,
          metadata: { ...sectionMeta, blockOrdinal: blockIndex, role: 'child' },
        })
      }
    }
  }

  // Assign ordinals in document order and derive deterministic ids, then link
  // children to the most recent parent chunk.
  let parentId: string | null = null
  for (let i = 0; i < chunks.length; i++) {
    const chunk = chunks[i]
    if (chunk === undefined) continue
    chunk.ordinal = i
    chunk.id = chunkId(document.id, i)
    if (chunk.isParent) {
      parentId = chunk.id
    } else {
      chunk.parentId = parentId
    }
  }

  return {
    chunks,
    parents: chunks.filter((c) => c.isParent).length,
    children: chunks.filter((c) => !c.isParent).length,
  }
}
