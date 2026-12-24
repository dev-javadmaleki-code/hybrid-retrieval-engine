import { describe, expect, it } from 'vitest'

import { parseText } from '../../src/adapters/text.js'

describe('parseText', () => {
  it('wraps the whole input in a single exactly-tiling section', () => {
    const content = 'Plain prose.\nSecond line.\n'
    const parsed = parseText(content)
    expect(parsed.text).toBe(content)
    expect(parsed.sourceKind).toBe('text')
    expect(parsed.title).toBeUndefined()
    expect(parsed.sections.length).toBe(1)
    const section = parsed.sections[0]
    expect(section?.content).toBe(content)
    expect(section?.charStart).toBe(0)
    expect(section?.charEnd).toBe(content.length)
    expect(section?.headingPath).toEqual([])
    expect(section?.metadata).toEqual({})
  })

  it('returns zero sections for empty input', () => {
    const parsed = parseText('')
    expect(parsed.text).toBe('')
    expect(parsed.sections).toEqual([])
  })

  it('keeps whitespace-only input as one section (chunking decides)', () => {
    const parsed = parseText('   \n\t')
    expect(parsed.sections.length).toBe(1)
  })

  it('passes the optional title through', () => {
    expect(parseText('content', { title: 'Notes' }).title).toBe('Notes')
  })

  it('rejects non-string input with a TypeError', () => {
    expect(() => parseText(42 as unknown as string)).toThrow(TypeError)
    expect(() => parseText(null as unknown as string)).toThrow(/string/)
  })
})
