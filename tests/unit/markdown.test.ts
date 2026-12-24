import { describe, expect, it } from 'vitest'

import { parseMarkdown } from '../../src/adapters/markdown.js'
import { SAMPLE_MARKDOWN, SAMPLE_MARKDOWN_2 } from '../fixtures/fixtures.js'

describe('parseMarkdown', () => {
  it('splits sections at ATX headings and tiles the text exactly', () => {
    const content = 'Preamble text.\n\n# One\n\nBody one.\n\n## Two\n\nBody two.\n'
    const parsed = parseMarkdown(content)
    expect(parsed.sections.map((s) => s.content[0])).toEqual(['P', '#', '#'])
    // Tiling: no gaps, no overlaps.
    let cursor = 0
    for (const section of parsed.sections) {
      expect(section.charStart).toBe(cursor)
      cursor = section.charEnd
    }
    expect(cursor).toBe(content.length)
  })

  it('computes heading paths hierarchically', () => {
    const parsed = parseMarkdown(SAMPLE_MARKDOWN)
    const paths = parsed.sections.filter((s) => s.headingPath.length > 0).map((s) => s.headingPath)
    expect(paths).toContainEqual(['Hybrid Retrieval'])
    expect(paths).toContainEqual(['Hybrid Retrieval', 'Vector Search'])
    expect(paths).toContainEqual(['Hybrid Retrieval', 'Fusion'])
    expect(paths).toContainEqual(['Hybrid Retrieval', 'Fusion', 'Tuning'])
  })

  it('ignores heading-like lines inside fenced code blocks', () => {
    const parsed = parseMarkdown(SAMPLE_MARKDOWN)
    const fenced = parsed.sections.find(
      (s) => s.headingPath.join('/') === 'Hybrid Retrieval/Vector Search'
    )
    expect(fenced?.content).toContain('// # not a heading')
    expect(fenced?.metadata['codeBlocks']).toBe(1)
    // Only the four real headings produced sections.
    expect(parsed.sections.filter((s) => s.headingPath.length > 0).length).toBe(4)
  })

  it('counts list items (bullet and ordered)', () => {
    const parsed = parseMarkdown(SAMPLE_MARKDOWN)
    const fusion = parsed.sections.find(
      (s) => s.headingPath.join('/') === 'Hybrid Retrieval/Fusion'
    )
    expect(fusion?.metadata['listItems']).toBe(4)
  })

  it('omits a whitespace-only preamble', () => {
    const parsed = parseMarkdown('   \n\n# Only heading\n\nContent.')
    expect(parsed.sections.length).toBe(1)
    expect(parsed.sections[0]?.headingPath).toEqual(['Only heading'])
  })

  it('keeps content before the first heading as a preamble section', () => {
    const parsed = parseMarkdown('Intro paragraph.\n\n# Title\n\nBody.')
    expect(parsed.sections[0]?.headingPath).toEqual([])
    expect(parsed.sections[0]?.content).toContain('Intro paragraph.')
    expect(parsed.sections[1]?.headingPath).toEqual(['Title'])
  })

  it('uses the first H1 as the default title', () => {
    expect(parseMarkdown(SAMPLE_MARKDOWN).title).toBe('Hybrid Retrieval')
    expect(parseMarkdown('no headings here').title).toBeUndefined()
    expect(parseMarkdown(SAMPLE_MARKDOWN, { title: 'Custom' }).title).toBe('Custom')
  })

  it('handles documents without any headings', () => {
    // strip every ATX heading line, leaving a headingless document
    const headingless = SAMPLE_MARKDOWN_2.replace(/^#{1,6} .*\n/gm, '')
    const parsed = parseMarkdown(headingless)
    expect(parsed.sections.length).toBe(1)
    expect(parsed.sections[0]?.charStart).toBe(0)
    expect(parsed.sections[0]?.charEnd).toBe(headingless.length)
    expect(parsed.sections[0]?.headingPath).toEqual([])
  })

  it('handles ~~~ fences and closing fences of the same marker only', () => {
    const content = [
      '# T',
      '',
      '~~~',
      '```',
      'still inside ~~~ fence',
      '~~~',
      '',
      'after fence',
    ].join('\n')
    const parsed = parseMarkdown(content)
    expect(parsed.sections.filter((s) => s.headingPath.length > 0).length).toBe(1)
    const section = parsed.sections.find((s) => s.headingPath.length === 1)
    expect(section?.metadata['codeBlocks']).toBe(1)
    expect(section?.content).toContain('still inside ~~~ fence')
    expect(section?.content).toContain('after fence')
  })

  it('handles an unterminated fence gracefully', () => {
    const content = '# Head\n\n```\nno close'
    const parsed = parseMarkdown(content)
    expect(parsed.sections.length).toBe(1)
    expect(parsed.sections[0]?.metadata['codeBlocks']).toBe(1)
  })

  it('returns no sections for empty input', () => {
    const parsed = parseMarkdown('')
    expect(parsed.sections).toEqual([])
    expect(parsed.text).toBe('')
    expect(parsed.sourceKind).toBe('markdown')
  })

  it('accepts deeper nesting (h3 under h1)', () => {
    const content = '# A\n\n## B\n\n### C\n\n'
    const parsed = parseMarkdown(content)
    const c = parsed.sections.find((s) => s.headingPath.join('/') === 'A/B/C')
    expect(c).toBeDefined()
  })

  it('sibling headings reset the path', () => {
    const content = '# A\n\n## B\n\n# C\n\n'
    const parsed = parseMarkdown(content)
    expect(parsed.sections.map((s) => s.headingPath)).toEqual([['A'], ['A', 'B'], ['C']])
  })
})
