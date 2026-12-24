import { describe, expect, it } from 'vitest'

import { tokenize } from '../../src/core/tokenizer.js'
import type { ParsedDocument } from '../../src/core/types.js'

import {
  chunkDocument,
  DEFAULT_CHUNKING,
  resolveChunkingConfig,
} from '../../src/core/chunker.js'

function docFromText(text: string): ParsedDocument {
  return {
    id: 'doc-1',
    text,
    sections: [
      { content: text, charStart: 0, charEnd: text.length, headingPath: [], metadata: {} },
    ],
    source: 'test://doc-1',
    sourceKind: 'text',
    metadata: {},
  }
}

const NO_TOKENS = () => 0

describe('resolveChunkingConfig', () => {
  it('applies defaults for missing fields', () => {
    expect(resolveChunkingConfig(undefined)).toEqual(DEFAULT_CHUNKING)
  })

  it('rejects chunkSize below 16', () => {
    expect(() => resolveChunkingConfig({ chunkSize: 10 })).toThrow(/chunkSize/)
    expect(() => resolveChunkingConfig({ chunkSize: 1.5 })).toThrow(/chunkSize/)
  })

  it('rejects negative or non-integer overlap', () => {
    expect(() => resolveChunkingConfig({ chunkOverlap: -1 })).toThrow(/chunkOverlap/)
    expect(() => resolveChunkingConfig({ chunkOverlap: 0.5 })).toThrow(/chunkOverlap/)
  })

  it('rejects overlap >= chunkSize', () => {
    expect(() => resolveChunkingConfig({ chunkSize: 100, chunkOverlap: 100 })).toThrow(
      /chunkOverlap/
    )
  })

  it('rejects maxParentChars < chunkSize', () => {
    expect(() => resolveChunkingConfig({ maxParentChars: 10 })).toThrow(/maxParentChars/)
  })

  it('rejects empty separators', () => {
    expect(() => resolveChunkingConfig({ separators: ['ok', ''] })).toThrow(/separators/)
  })
})

describe('chunkDocument', () => {
  it('returns a single parent + child for short text', () => {
    const text = 'Short paragraph.'
    const result = chunkDocument(docFromText(text), {
      chunking: resolveChunkingConfig(),
      countTokens: NO_TOKENS,
    })
    expect(result.parents).toBe(1)
    expect(result.children).toBe(1)
    const child = result.chunks.find((c) => !c.isParent)
    expect(child?.content).toBe(text)
    expect(child?.charStart).toBe(0)
    expect(child?.charEnd).toBe(text.length)
  })

  it('produces chunks that are exact slices of the source text', () => {
    const text =
      'First paragraph with enough words. Second sentence here.\n\nSecond paragraph that ' +
      'adds more content to force a split into multiple chunks of reasonable size.\n\n' +
      'Third paragraph with even more text so that chunking actually has something to do here.'
    const result = chunkDocument(docFromText(text), {
      chunking: resolveChunkingConfig({ chunkSize: 60, chunkOverlap: 10 }),
      countTokens: NO_TOKENS,
    })
    expect(result.children).toBeGreaterThan(1)
    for (const chunk of result.chunks) {
      if (chunk.isParent) continue
      expect(chunk.content).toBe(text.slice(chunk.charStart, chunk.charEnd))
    }
  })

  it('respects the chunk size bound', () => {
    const text = Array.from({ length: 30 }, (_, i) => `Sentence number ${i} with some words.`).join(
      ' '
    )
    const config = resolveChunkingConfig({ chunkSize: 80, chunkOverlap: 15 })
    const result = chunkDocument(docFromText(text), { chunking: config, countTokens: NO_TOKENS })
    for (const chunk of result.chunks) {
      if (!chunk.isParent) {
        expect(chunk.content.length).toBeLessThanOrEqual(80)
      }
    }
  })

  it('overlaps consecutive child chunks by at most the configured overlap', () => {
    const text = Array.from({ length: 20 }, (_, i) => `Paragraph ${i} ${'word '.repeat(8)}`).join(
      '\n\n'
    )
    const overlap = 20
    const config = resolveChunkingConfig({ chunkSize: 100, chunkOverlap: overlap })
    const result = chunkDocument(docFromText(text), { chunking: config, countTokens: NO_TOKENS })
    const children = result.chunks.filter((c) => !c.isParent)
    for (let i = 1; i < children.length; i++) {
      const prev = children[i - 1]
      const curr = children[i]
      if (prev === undefined || curr === undefined) continue
      expect(curr.charStart).toBeLessThanOrEqual(prev.charEnd)
      expect(prev.charEnd - curr.charStart).toBeLessThanOrEqual(overlap)
    }
  })

  it('loses no content: child ranges cover the whole text', () => {
    const text = Array.from({ length: 15 }, (_, i) => `Paragraph ${i} ${'data '.repeat(10)}`).join(
      '\n\n'
    )
    const config = resolveChunkingConfig({ chunkSize: 90, chunkOverlap: 12 })
    const result = chunkDocument(docFromText(text), { chunking: config, countTokens: NO_TOKENS })
    const children = result.chunks.filter((c) => !c.isParent)
    expect(children[0]?.charStart).toBe(0)
    expect(children[children.length - 1]?.charEnd).toBe(text.length)
    for (let i = 1; i < children.length; i++) {
      const prev = children[i - 1]
      const curr = children[i]
      if (prev === undefined || curr === undefined) continue
      expect(curr.charStart).toBeLessThanOrEqual(prev.charEnd)
    }
  })

  it('hard-splits unbreakable long tokens with overlap', () => {
    const token = 'x'.repeat(300)
    const config = resolveChunkingConfig({ chunkSize: 100, chunkOverlap: 25 })
    const result = chunkDocument(docFromText(token), { chunking: config, countTokens: NO_TOKENS })
    const children = result.chunks.filter((c) => !c.isParent)
    expect(children.length).toBeGreaterThanOrEqual(3)
    for (const chunk of children) {
      expect(chunk.content.length).toBeLessThanOrEqual(100)
    }
    // Consecutive slices share exactly chunkSize - (chunkSize - overlap) = overlap chars.
    const first = children[0]
    const second = children[1]
    if (first !== undefined && second !== undefined) {
      expect(second.charStart).toBe(first.charEnd - 25)
    }
  })

  it('links children to their parent chunk', () => {
    const text = `# Section\n\n${'Body text. '.repeat(40)}`
    const doc: ParsedDocument = {
      id: 'doc-2',
      text,
      sections: [
        {
          content: text,
          charStart: 0,
          charEnd: text.length,
          headingPath: ['Section'],
          metadata: {},
        },
      ],
      source: 'test://doc-2',
      sourceKind: 'markdown',
      metadata: {},
    }
    const result = chunkDocument(doc, {
      chunking: resolveChunkingConfig({ chunkSize: 60 }),
      countTokens: NO_TOKENS,
    })
    const parent = result.chunks.find((c) => c.isParent)
    const child = result.chunks.find((c) => !c.isParent)
    expect(parent).toBeDefined()
    expect(child?.parentId).toBe(parent?.id)
    expect(parent?.parentId).toBeNull()
    // Parent covers at least its children.
    if (parent !== undefined && child !== undefined) {
      expect(parent.charStart).toBeLessThanOrEqual(child.charStart)
      expect(parent.charEnd).toBeGreaterThanOrEqual(child.charEnd)
    }
  })

  it('preserves section metadata and heading paths in chunk metadata', () => {
    const text = 'Body content.'
    const doc: ParsedDocument = {
      id: 'doc-3',
      text,
      sections: [
        {
          content: text,
          charStart: 0,
          charEnd: text.length,
          headingPath: ['Root', 'Child'],
          page: 7,
          metadata: { custom: 'value' },
        },
      ],
      source: 'test://doc-3',
      sourceKind: 'pdf',
      metadata: {},
    }
    const result = chunkDocument(doc, {
      chunking: resolveChunkingConfig(),
      countTokens: NO_TOKENS,
    })
    for (const chunk of result.chunks) {
      expect(chunk.metadata['format']).toBe('pdf')
      expect(chunk.metadata['heading']).toBe('Root > Child')
      expect(chunk.metadata['page']).toBe(7)
      expect(chunk.metadata['custom']).toBe('value')
      expect(chunk.metadata['role']).toBe(chunk.isParent ? 'parent' : 'child')
    }
  })

  it('splits oversized sections into multiple bounded parents at paragraph boundaries', () => {
    const paragraphs = Array.from({ length: 40 }, (_, i) => `P${i} ${'filler '.repeat(30)}`)
    const text = paragraphs.join('\n\n')
    const doc: ParsedDocument = {
      id: 'doc-4',
      text,
      sections: [
        { content: text, charStart: 0, charEnd: text.length, headingPath: [], metadata: {} },
      ],
      source: 'test://doc-4',
      sourceKind: 'text',
      metadata: {},
    }
    const result = chunkDocument(doc, {
      chunking: resolveChunkingConfig({ chunkSize: 100, maxParentChars: 500 }),
      countTokens: NO_TOKENS,
    })
    const parents = result.chunks.filter((c) => c.isParent)
    expect(parents.length).toBeGreaterThan(1)
    for (const parent of parents) {
      expect(parent.content.length).toBeLessThanOrEqual(500)
    }
    // Parents tile the section exactly.
    let covered = 0
    for (const parent of parents) {
      expect(parent.charStart).toBe(covered)
      covered = parent.charEnd
    }
    expect(covered).toBe(text.length)
  })

  it('assigns deterministic ids and consecutive ordinals', () => {
    const text = 'Some text to chunk. ' + 'More words here. '.repeat(20)
    const doc = docFromText(text)
    const a = chunkDocument(doc, {
      chunking: resolveChunkingConfig({ chunkSize: 50 }),
      countTokens: NO_TOKENS,
    })
    const b = chunkDocument(doc, {
      chunking: resolveChunkingConfig({ chunkSize: 50 }),
      countTokens: NO_TOKENS,
    })
    expect(a.chunks.map((c) => c.id)).toEqual(b.chunks.map((c) => c.id))
    expect(a.chunks.map((c) => c.ordinal)).toEqual(a.chunks.map((_, i) => i))
  })

  it('computes token counts through the injected counter', () => {
    const result = chunkDocument(docFromText('Hello world.'), {
      chunking: resolveChunkingConfig(),
      countTokens: (content) => tokenize(content.toLowerCase(), null).length,
    })
    const child = result.chunks.find((c) => !c.isParent)
    expect(child?.tokenCount).toBe(2)
  })

  it('handles empty documents', () => {
    const result = chunkDocument(docFromText(''), {
      chunking: resolveChunkingConfig(),
      countTokens: NO_TOKENS,
    })
    expect(result.chunks).toEqual([])
    expect(result.parents).toBe(0)
    expect(result.children).toBe(0)
  })
})
