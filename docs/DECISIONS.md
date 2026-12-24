# Engineering decisions

Numbered log of significant design decisions, newest last. Each entry states the decision, the reason, and the trade-off accepted.

## D1 — One package, two layers: public library API + retrieval core

**Decision.** Keep the root modules (`engine.ts`, `bm25.ts`, `vector.ts`, `rrf.ts`, `tokenizer.ts`, `storage.ts`) as the documented npm API, and build the richer ingestion/search pipeline (chunker, adapters, CLI) as a separate internal layer under `src/core/` + `src/adapters/` that powers the CLI bin.

**Why.** The library surface is stable, tested, and documented; the core layer grew features (PDF/Markdown ingestion, parent–child chunking, metadata filters, explanations, rerankers) that would have churned the public API.

**Trade-off.** Two parallel module trees coexist (root modules vs `core/`). The CLI depends only on the core; the library never imports the core, so bundling the library stays clean. Full consolidation into one tree is future work; both layers are fully tested (279 cases) and the split is documented here and in the README.

## D2 — RRF as the default fusion, k = 60

**Decision.** `reciprocalRankFusion` with k = 60, using **ranks only**, is the default fusion strategy; weighted fusion (min–max normalized, weights summing to 1) is opt-in.

**Why.** Lexical (BM25 sums, unbounded) and vector (cosines in [-1, 1]) scores are never calibrated against each other. RRF sidesteps calibration entirely — this is the finding of Cormack, Clarke & Buettcher (SIGIR 2009), whose experiments made k = 60 the convention. Weighted fusion normalizes each list to [0, 1], which is deterministic and order-preserving _within_ one system but still not a calibrated probability.

**Trade-off.** RRF cannot exploit score magnitudes when they _are_ meaningful (e.g. two calibrated probabilities).

## D3 — Non-negative idf variant for BM25

**Decision.** `idf(t) = ln(1 + (N − df + 0.5) / (df + 0.5))` (the Lucene/ATIRE variant), not the raw Robertson–Spärck Jones form.

**Why.** The raw form goes negative for terms present in more than half the collection, which _inverts_ their score contribution. Adding 1 inside the logarithm keeps idf strictly positive; Lucene made the same choice for the same reason.

## D4 — Corpus-wide BM25 statistics, filters applied at query time

**Decision.** Document frequency and collection size are computed over all indexed chunks; metadata filters restrict which documents are scored and returned, not the collection statistics.

**Why.** This matches Lucene's behaviour: filtering changes the candidate set, not the corpus the scorer was trained on. Re-deriving statistics per filter would make scores non-comparable across filters.

## D5 — Chunking invariants enforced by construction (and tests)

**Decision.** The chunker guarantees: every character of the source is covered by at least one child chunk (no content loss); every child is at most `chunkSize` characters; every chunk's content is exactly `text.slice(charStart, charEnd)` (no invented content); consecutive children within one parent overlap by at most `chunkOverlap`.

**Why.** These four invariants make chunking a pure, auditable transform — the tests assert them over generated inputs, not just examples.

**Consequence.** The default overlap **scales with the requested `chunkSize`** (`min(120, floor(chunkSize / 8))`) when only the size is overridden: a fixed default of 120 made `chunkSize: 60` unsatisfiable out of the box. Explicit overlaps are validated strictly (`0 ≤ overlap < chunkSize`).

## D6 — Weighted fusion drops candidates present only in zero-weight lists

**Decision.** In weighted fusion, a chunk that appears exclusively in lists whose weight is exactly 0 is excluded from the result.

**Why.** Its fused score is 0 by construction — no measurement of its own — so keeping it only appends noise. With an extreme weight the result is exactly the contributing system's own ranking.

## D7 — PDF via lazy `pdf-parse`, both module shapes, defensive export access

**Decision.** `parsePdf` imports `pdf-parse` lazily (the only runtime dependency); the adapter handles the v2 `PDFParse` class shape and the v1 default-export function shape, reading module exports through a `prop()` helper that survives strict module proxies; parse failures surface as `IngestionError` with the cause attached; a missing install surfaces as `PdfDependencyMissingError` with install instructions — never a bare `ERR_MODULE_NOT_FOUND`.

**Why.** PDF support must not penalize installs that never parse PDFs. v1's known ESM quirk (debug entry executing on root import) is avoided by preferring the `lib/` entry when one exists. The `prop()` defense exists because test doubles wrap module namespaces in proxies that _throw_ on unknown keys, while real namespaces return `undefined`.

**Trade-off.** `parsePdf` parses a **private copy** of the caller's bytes, because pdf.js transfers its input `ArrayBuffer` to a worker (detaching it), which used to make a second parse of the same bytes fail. The copy doubles peak memory for the PDF being parsed; caller-side idempotency is worth more.

## D8 — Embeddings are `Float32Array` end to end

**Decision.** Providers return `Float32Array[]`; cosine similarity operates on `Float32Array`.

**Why.** Embedding vectors are 4× smaller than float64 arrays at 1,000+ dimensions, and the storage layer serializes them anyway.

**Consequence.** Tests compare provider outputs with `toBeCloseTo`, not exact equality — 0.3 is not exactly representable in float32. This is documented in the adapter tests.

## D9 — Persistent embedding cache keyed by content hash

**Decision.** The core engine's embedding cache persists in SQLite keyed by `(model id, content hash)`. Re-ingesting identical content (even under a different document id) hits the cache; cache stats (`lookups`, `hits`, `providerCallsAvoided`) are surfaced through `cacheStats()`.

**Why.** Re-runs of the same corpus over a paid embedding API must not re-bill. Content hashing (not document-id) makes the cache correct across document renames.

## D10 — `node:sqlite` behind a lazy, dynamic import

**Decision.** The root `storage.ts` loads `node:sqlite` through a computed dynamic specifier and exposes an `isSqliteAvailable()` probe; `InMemoryStore` is the fallback.

**Why.** The library declares Node ≥ 20, but `node:sqlite` only exists from Node 22.5 (experimental). The computed specifier also protects the module from bundlers that rewrite `node:` imports to bare specifiers.

## D11 — CLI argument parsing on top of `parseArgs`, numbers parsed manually

**Decision.** `node:util parseArgs` accepts only `string`/`boolean` option types; the CLI declares numbers as strings and converts (with a clear `--x expects a number` usage error), uses `multiple: true` for repeatable options, and implements `--no-explain`/`--no-embed` as explicit boolean flags.

**Why.** `parseArgs` rejects `type: 'number'` outright and has no `--no-` prefix support — the original spec-based configuration made every `index`/`search` invocation exit with a usage error before this fix.

## D12 — CLI bin built with esbuild, library built with tsup

**Decision.** `npm run build` runs tsup for the library ESM+dts, then a direct esbuild pass for `dist/cli/main.js` (the `bin` entry), with `pdf-parse` external.

**Why.** tsup's bundling pipeline rewrote the CLI's static `import from 'node:sqlite'` to a bare `sqlite` specifier that does not resolve at runtime. Direct esbuild preserves the `node:` prefix (verified with a minimal repro). The library output never contained a static `node:sqlite` import, so tsup keeps building it.

## D13 — Deterministic tie-breaking everywhere

**Decision.** All sorts break ties by ascending chunk/document id; the mock embedder is a pure FNV-1a hash; identical inputs must produce identical rankings and reports.

**Why.** A retrieval library whose output changes between runs cannot be regression-tested or trusted in CI gates.
