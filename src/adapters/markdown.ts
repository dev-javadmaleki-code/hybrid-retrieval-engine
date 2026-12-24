/**
 * Markdown ingestion: a small, dependency-free parser.
 *
 * Recognizes:
 *
 * - **ATX headings** (`#` … `######`) as section boundaries, outside fenced
 *   code blocks. Sections tile the document exactly; a heading line belongs to
 *   the section it opens. Content before the first heading becomes a preamble
 *   section with an empty heading path.
 * - **Fenced code blocks** (``` or ~~~): heading detection is disabled inside
 *   fences; fence count is exposed as section metadata (`codeBlocks`).
 * - **Lists** (bullet `-`/`*`/`+` and ordered `1.`): item counts are exposed as
 *   section metadata (`listItems`).
 *
 * Section metadata is merged into every chunk derived from the section, so it
 * is filterable (`{ codeBlocks: { $gt: 0 } }`, `{ listItems: { $gte: 3 } }`).
 *
 * @module
 */

import type { DocumentSection, ParsedContent } from '../core/types.js'

export interface MarkdownParseOptions {
  /** Optional document title (falls back to the first H1, if any). */
  title?: string
}

interface HeadingInfo {
  readonly level: number
  readonly text: string
  /** Character offset where the heading's line starts. */
  readonly lineStart: number
  /** Character offset where the heading's line ends (exclusive, before the newline). */
  readonly lineEnd: number
}

const ATX_HEADING = /^(#{1,6})\s+(.*)$/
const FENCE_OPEN = /^(\s*)(```+|~~~+)/
const LIST_ITEM = /^\s*(?:[-*+]\s+|\d+[.)]\s+)/

/** Detect the fence marker length/type of a line, or null when not a fence. */
function fenceMarker(line: string): string | null {
  const match = FENCE_OPEN.exec(line)
  if (match === null) return null
  return match[2] ?? null
}

/** Find all heading lines outside fenced code blocks, with their offsets. */
function findHeadings(text: string): HeadingInfo[] {
  const headings: HeadingInfo[] = []
  let offset = 0
  let inFence = false
  let fence: string | null = null

  for (const line of text.split('\n')) {
    const lineStart = offset
    const lineEnd = lineStart + line.length
    offset = lineEnd + 1 // + newline

    const marker = fenceMarker(line)
    if (inFence && fence !== null && marker !== null && marker.startsWith(fence)) {
      inFence = false
      fence = null
      continue
    }
    if (!inFence && marker !== null) {
      inFence = true
      fence = marker
      continue
    }
    if (inFence) continue

    const match = ATX_HEADING.exec(line)
    if (match !== null) {
      headings.push({
        level: match[1]?.length ?? 1,
        text: (match[2] ?? '').trim(),
        lineStart,
        lineEnd,
      })
    }
  }
  return headings
}

/** Count list items and closed code fences within a content slice. */
function structuralCounts(content: string): { listItems: number; codeBlocks: number } {
  let listItems = 0
  let codeBlocks = 0
  let inFence = false
  let fence: string | null = null
  for (const line of content.split('\n')) {
    const marker = fenceMarker(line)
    if (inFence && fence !== null && marker !== null && marker.startsWith(fence)) {
      inFence = false
      fence = null
      continue
    }
    if (!inFence && marker !== null) {
      inFence = true
      fence = marker
      codeBlocks++
      continue
    }
    if (!inFence && LIST_ITEM.exec(line) !== null) {
      listItems++
    }
  }
  return { listItems, codeBlocks }
}

/** Heading path for a heading at the given index, given all headings. */
function headingPath(headings: readonly HeadingInfo[], index: number): string[] {
  const stack: string[] = []
  const current = headings[index]
  if (current === undefined) return stack
  for (let i = 0; i <= index; i++) {
    const heading = headings[i]
    if (heading === undefined) continue
    while (stack.length >= heading.level) stack.pop()
    stack.push(heading.text)
  }
  return stack.slice(0, current.level)
}

/**
 * Parse markdown into heading-based sections. Sections tile `text` exactly
 * (section i spans from its heading line to just before the next heading, or
 * to the end of the document). An empty preamble is omitted.
 *
 * @param content Markdown source.
 */
export function parseMarkdown(content: string, options: MarkdownParseOptions = {}): ParsedContent {
  if (typeof content !== 'string') {
    throw new TypeError(`parseMarkdown expects a string, got ${typeof content}`)
  }
  const headings = findHeadings(content)
  const sections: DocumentSection[] = []

  const boundaries: Array<{ start: number; headingIndex: number | null }> = []
  if (headings.length > 0) {
    const first = headings[0]
    if (first !== undefined && first.lineStart > 0) {
      boundaries.push({ start: 0, headingIndex: null })
    }
    for (let i = 0; i < headings.length; i++) {
      const heading = headings[i]
      if (heading !== undefined) boundaries.push({ start: heading.lineStart, headingIndex: i })
    }
  } else {
    if (content.length > 0) boundaries.push({ start: 0, headingIndex: null })
  }

  for (let i = 0; i < boundaries.length; i++) {
    const boundary = boundaries[i]
    if (boundary === undefined) continue
    const next = boundaries[i + 1]
    const end = next?.start ?? content.length
    if (end <= boundary.start) continue
    const sectionContent = content.slice(boundary.start, end)
    if (sectionContent.trim().length === 0) continue

    const { listItems, codeBlocks } = structuralCounts(sectionContent)
    sections.push({
      content: sectionContent,
      charStart: boundary.start,
      charEnd: end,
      headingPath:
        boundary.headingIndex === null ? [] : headingPath(headings, boundary.headingIndex),
      metadata: { listItems, codeBlocks },
    })
  }

  const firstH1 = headings.find((h) => h.level === 1)
  return {
    text: content,
    sections,
    sourceKind: 'markdown',
    title: options.title ?? firstH1?.text,
  }
}
