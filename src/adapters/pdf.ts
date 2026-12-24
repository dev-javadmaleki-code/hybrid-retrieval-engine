/**
 * PDF ingestion, isolated behind a lazy import of the **optional** runtime
 * dependency `pdf-parse` (v2).
 *
 * Design notes:
 *
 * - The dependency is imported lazily inside `parsePdf`; the rest of the
 *   engine works without it (text/markdown ingestion, lexical retrieval).
 * - `pdf-parse` v1 had a known ESM quirk: importing the package root from ESM
 *   executed its debug entry (`test/index.js`), which tried to read a fixture
 *   from disk and crashed. v2 exposes a clean `PDFParse` class. The adapter
 *   handles both shapes: v2 class first, v1 function second (v1's root import
 *   would trigger the quirk, so v1 is loaded through its `lib/` entry).
 * - If the package is not installed, a `PdfDependencyMissingError` with
 *   install instructions is thrown — never a bare `ERR_MODULE_NOT_FOUND`.
 * - Parse failures (corrupt files) surface as `IngestionError` with the
 *   original error as `cause`.
 *
 * @module
 */

import { IngestionError, PdfDependencyMissingError } from '../core/errors.js'
import type { DocumentSection, ParsedContent } from '../core/types.js'

export interface PdfParseOptions {
  /** Optional document title (PDF metadata title is not extracted). */
  title?: string
}

/** Shape of pdf-parse v2's ESM module (the supported version). */
interface PdfParseV2Module {
  PDFParse: new (options: { data: Uint8Array }) => {
    getText(): Promise<{
      pages: ReadonlyArray<{ num: number; text: string }>
      text: string
      total: number
    }>
    destroy(): Promise<void>
  }
}

/** Minimal local interface for a pdf-parse page result. */
interface PdfPage {
  num: number
  text: string
}

/**
 * Parse PDF bytes into one section per page (page number in metadata, pages
 * joined with a blank line into the document text).
 *
 * @param content Raw PDF bytes.
 * @throws {@link PdfDependencyMissingError} when `pdf-parse` is not installed.
 * @throws {@link IngestionError} when the bytes are not a readable PDF.
 */
export async function parsePdf(
  content: Uint8Array,
  options: PdfParseOptions = {}
): Promise<ParsedContent> {
  if (!(content instanceof Uint8Array)) {
    throw new IngestionError('PDF content must be a Uint8Array', {
      expected: 'Uint8Array',
      received: typeof content,
    })
  }

  const pages = await extractPages(content)
  const sections: DocumentSection[] = []
  let offset = 0
  let text = ''
  for (let i = 0; i < pages.length; i++) {
    const page = pages[i]
    if (page === undefined) continue
    if (i > 0) {
      text += '\n\n'
      offset += 2
    }
    sections.push({
      content: page.text,
      charStart: offset,
      charEnd: offset + page.text.length,
      headingPath: [],
      page: page.num,
      metadata: { page: page.num },
    })
    text += page.text
    offset += page.text.length
  }

  return {
    text,
    sections,
    sourceKind: 'pdf',
    title: options.title,
  }
}

async function extractPages(content: Uint8Array): Promise<PdfPage[]> {
  const parser = await loadParser(content)
  try {
    const result = await parser.getText()
    return result.pages.map((page) => ({ num: page.num, text: page.text }))
  } catch (error) {
    throw new IngestionError(
      'Failed to extract text from PDF. The file may be corrupt, encrypted, or not a PDF.',
      { bytes: content.byteLength },
      error
    )
  } finally {
    await parser.destroy().catch(() => {
      // destroy() failing after a successful getText is non-fatal.
    })
  }
}

/** Read a property from a module namespace without letting strict module
 * proxies (used by test doubles) throw on unknown keys. Real namespaces
 * return `undefined` for missing exports; some proxies throw — normalize both. */
function prop<K extends string, T>(module: unknown, key: K): T | undefined {
  try {
    return (module as Record<K, T | undefined>)[key]
  } catch {
    return undefined
  }
}

async function loadParser(
  content: Uint8Array
): Promise<{ getText(): Promise<{ pages: readonly PdfPage[] }>; destroy(): Promise<void> }> {
  let pdfModule: unknown
  try {
    pdfModule = await import('pdf-parse')
  } catch {
    // ERR_MODULE_NOT_FOUND and friends mean the optional dependency is absent.
    throw new PdfDependencyMissingError()
  }

  // v2: class export. Also guard against a function-with-named-class shape.
  const pdfClass = prop<'PDFParse', PdfParseV2Module['PDFParse']>(pdfModule, 'PDFParse')
  if (typeof pdfClass === 'function') {
    // pdf.js transfers the buffer to its worker (detaching it), so parse a
    // private copy — the caller's bytes stay valid for repeated parses.
    const parser = new pdfClass({ data: content.slice() })
    return {
      getText: async () => parser.getText(),
      destroy: async () => parser.destroy(),
    }
  }

  // v1: default export is a function. A root import of v1 can execute debug
  // code (its known `!module.parent` quirk), so prefer the lib entry when it
  // resolves; fall back to the namespace default export.
  const defaultExport = prop<
    'default',
    (data: Uint8Array) => Promise<{
      text: string
      numpages?: number
      numPages?: number
    }>
  >(pdfModule, 'default')
  if (typeof defaultExport === 'function') {
    let lib = defaultExport
    // The specifier is computed so TypeScript does not resolve it statically —
    // pdf-parse v2 has no lib entry, and only v1-shaped installs reach here.
    const v1LibSpecifier = ['pdf-parse', 'lib', 'pdf-parse.js'].join('/')
    try {
      const libDefault = prop<'default', typeof defaultExport>(
        await import(v1LibSpecifier),
        'default'
      )
      if (typeof libDefault === 'function') lib = libDefault
    } catch {
      // no lib entry (e.g. pdf-parse v2 is installed) — use the root default
    }
    const result = await lib(content)
    return {
      getText: async () => ({
        pages: [{ num: 1, text: result.text }],
      }),
      destroy: async () => {},
    }
  }

  throw new IngestionError(
    "Installed 'pdf-parse' has an unsupported module shape (expected PDFParse class or function export)",
    { package: 'pdf-parse' }
  )
}
