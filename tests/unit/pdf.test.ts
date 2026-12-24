import { describe, expect, it, vi } from 'vitest'

import { IngestionError } from '../../src/core/errors.js'
import { parsePdf } from '../../src/adapters/pdf.js'
import { minimalPdf } from '../fixtures/fixtures.js'

describe('parsePdf (real pdf-parse, offline fixture)', () => {
  it('extracts text from a generated minimal PDF', async () => {
    const lines = [
      'Hybrid Retrieval Engine Test Document',
      'Lexical search uses BM25 scoring.',
      'Vector search uses cosine similarity.',
    ]
    const parsed = await parsePdf(minimalPdf(lines))
    expect(parsed.sourceKind).toBe('pdf')
    expect(parsed.text).toContain('Hybrid Retrieval Engine Test Document')
    expect(parsed.text).toContain('Vector search uses cosine similarity.')
    expect(parsed.sections.length).toBe(1)
    expect(parsed.sections[0]?.page).toBe(1)
    expect(parsed.sections[0]?.metadata['page']).toBe(1)
  })

  it('tiles the document text exactly with its sections', async () => {
    const parsed = await parsePdf(minimalPdf(['one', 'two']))
    let cursor = 0
    for (const section of parsed.sections) {
      expect(section.charStart).toBe(cursor)
      cursor = section.charEnd
    }
    expect(cursor).toBe(parsed.text.length)
  })

  it('wraps parse failures as IngestionError with the cause attached', async () => {
    const garbage = new Uint8Array(Buffer.from('%PDF-1.4 this is not really a pdf at all'))
    await expect(parsePdf(garbage)).rejects.toBeInstanceOf(IngestionError)
    try {
      await parsePdf(garbage)
    } catch (error) {
      const ingestion = error as IngestionError
      expect(ingestion.code).toBe('INGESTION')
      expect(ingestion.context['bytes']).toBe(garbage.byteLength)
      expect(ingestion.cause).toBeDefined()
    }
  })

  it('rejects non-Uint8Array content with a useful error', async () => {
    await expect(parsePdf('not bytes' as unknown as Uint8Array)).rejects.toThrow(/Uint8Array/)
  })

  it('produces a deterministic result for identical bytes', async () => {
    const bytes = minimalPdf(['Stable output expected.'])
    const a = await parsePdf(bytes)
    const b = await parsePdf(bytes)
    expect(a.text).toBe(b.text)
    expect(a.sections.map((s) => s.content)).toEqual(b.sections.map((s) => s.content))
  })
})

describe('parsePdf module-shape handling (mocked module)', () => {
  // After vi.resetModules() the dynamic imports below share ONE fresh module
  // graph; the error classes must be re-imported from that same graph for
  // instanceof checks to hold (a static import binds the previous graph's
  // class identity).
  it('throws PdfDependencyMissingError when the module cannot be imported', async () => {
    vi.resetModules()
    vi.doMock('pdf-parse', () => {
      throw new Error("Cannot find module 'pdf-parse'")
    })
    const { parsePdf: mocked } = await import('../../src/adapters/pdf.js')
    const { PdfDependencyMissingError: Missing } = await import('../../src/core/errors.js')
    type MissingError = InstanceType<typeof Missing>
    await expect(mocked(minimalPdf(['x']))).rejects.toBeInstanceOf(Missing)
    try {
      await mocked(minimalPdf(['x']))
    } catch (error) {
      expect((error as MissingError).code).toBe('PDF_DEPENDENCY_MISSING')
      expect((error as MissingError).message).toContain('npm install pdf-parse')
    }
    vi.doUnmock('pdf-parse')
  })

  it('supports the v1 function export shape (known ESM-quirk version)', async () => {
    vi.resetModules()
    vi.doMock('pdf-parse', () => {
      // v1 shape: default export is a function.
      const fn = (_data: Uint8Array) => Promise.resolve({ text: 'v1 extracted text', numpages: 1 })
      return { default: fn }
    })
    const { parsePdf: mocked } = await import('../../src/adapters/pdf.js')
    const parsed = await mocked(minimalPdf(['ignored by mock']))
    expect(parsed.text).toBe('v1 extracted text')
    expect(parsed.sections[0]?.page).toBe(1)
    vi.doUnmock('pdf-parse')
  })

  it('rejects unsupported module shapes with a clear error', async () => {
    vi.resetModules()
    vi.doMock('pdf-parse', () => ({ somethingElse: true }))
    const { parsePdf: mocked } = await import('../../src/adapters/pdf.js')
    await expect(mocked(minimalPdf(['x']))).rejects.toThrow(/unsupported module shape/i)
    vi.doUnmock('pdf-parse')
  })
})
