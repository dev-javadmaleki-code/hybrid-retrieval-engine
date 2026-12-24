/**
 * Test fixtures: deterministic generators shared across suites.
 *
 * Everything here is offline and reproducible: seeded PRNGs, hand-built
 * documents, and a programmatic minimal PDF.
 *
 * @module
 */

/**
 * Build a minimal, valid, uncompressed single-page PDF with the given text
 * lines ( Helvetica, one line under the next). Deterministic byte-for-byte.
 */
export function minimalPdf(lines: readonly string[]): Uint8Array {
  const objects: string[] = []
  objects[1] = '<< /Type /Catalog /Pages 2 0 R >>'
  objects[2] = '<< /Type /Pages /Kids [3 0 R] /Count 1 >>'
  objects[3] =
    '<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >>'
  let content = 'BT /F1 12 Tf 72 720 Td 14 TL\n'
  for (const line of lines) {
    const escaped = line.replace(/([()\\])/g, '\\$1')
    content += `(${escaped}) Tj T*\n`
  }
  content += 'ET'
  objects[4] = `<< /Length ${content.length} >>\nstream\n${content}\nendstream`
  objects[5] = '<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>'

  let pdf = '%PDF-1.4\n'
  const offsets: number[] = []
  for (let i = 1; i <= 5; i++) {
    offsets[i] = pdf.length
    pdf += `${i} 0 obj\n${objects[i]}\nendobj\n`
  }
  const xrefStart = pdf.length
  pdf += 'xref\n0 6\n0000000000 65535 f \n'
  for (let i = 1; i <= 5; i++) {
    pdf += `${String(offsets[i]).padStart(10, '0')} 00000 n \n`
  }
  pdf += `trailer\n<< /Size 6 /Root 1 0 R >>\nstartxref\n${xrefStart}\n%%EOF`
  const bytes = new Uint8Array(pdf.length)
  for (let i = 0; i < pdf.length; i++) {
    bytes[i] = pdf.charCodeAt(i) & 0xff
  }
  return bytes
}

/** Deterministic PRNG (mulberry32). Same seed → same sequence, always. */
export function seededRandom(seed: number): () => number {
  let state = seed >>> 0
  return () => {
    state = (state + 0x6d2b79f5) | 0
    let t = Math.imul(state ^ (state >>> 15), 1 | state)
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296
  }
}

/** Vocabulary for synthetic corpora (retrieval-themed, stable). */
const WORDS = [
  'retrieval',
  'lexical',
  'vector',
  'embedding',
  'ranking',
  'fusion',
  'index',
  'query',
  'chunk',
  'document',
  'similarity',
  'cosine',
  'bm25',
  'term',
  'frequency',
  'sqlite',
  'cache',
  'pipeline',
  'reranker',
  'metadata',
  'hybrid',
  'search',
  'engine',
  'score',
  'token',
] as const

/** Deterministic word drawn from the fixed vocabulary. */
export function word(rng: () => number): string {
  const index = Math.floor(rng() * WORDS.length)
  return WORDS[Math.min(index, WORDS.length - 1)] ?? 'retrieval'
}

/** Deterministic sentence of 4–12 vocabulary words. */
export function sentence(rng: () => number): string {
  const length = 4 + Math.floor(rng() * 9)
  const words: string[] = []
  for (let i = 0; i < length; i++) words.push(word(rng))
  const text = words.join(' ')
  return `${text[0]?.toUpperCase()}${text.slice(1)}.`
}

/** Deterministic paragraph of 2–6 sentences. */
export function paragraph(rng: () => number): string {
  const count = 2 + Math.floor(rng() * 5)
  const sentences: string[] = []
  for (let i = 0; i < count; i++) sentences.push(sentence(rng))
  return sentences.join(' ')
}

/** Deterministic document: paragraphs joined by blank lines. */
export function documentText(rng: () => number, paragraphs: number): string {
  const parts: string[] = []
  for (let i = 0; i < paragraphs; i++) parts.push(paragraph(rng))
  return parts.join('\n\n')
}

/** Sample markdown covering headings, fences, and lists. */
export const SAMPLE_MARKDOWN = `# Hybrid Retrieval

BM25 lexical ranking uses term frequency and inverse document frequency.

## Vector Search

Embeddings capture semantic similarity between queries and documents.

\`\`\`ts
// # not a heading
const engine = createEngine({ storage: { path: ':memory:' } })
\`\`\`

## Fusion

- Reciprocal rank fusion is rank-based
- Weighted fusion normalizes scores first
1. One
2. Two

### Tuning

Choose k = 60 for RRF unless you have a reason not to.`

/** A second markdown document (used for multi-document searches). */
export const SAMPLE_MARKDOWN_2 = `# Storage

SQLite is the only persistence layer.

## Caching

Content-hash keys make embedding caches deterministic and portable.`
