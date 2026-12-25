# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- Property-based tests (fast-check, 6 properties): RRF matches the score
  formula and is list-order invariant; BM25 term-frequency monotonicity and
  determinism; hybrid engine search determinism with documented SearchHit
  shape (the test categories the portfolio's testing standard requires).
- Contract tests (8 cases) for the public API surface: exports, RRF input
  validation, upsert semantics, tokenizer Token shape, HashingEmbedder
  determinism, engine search result shape.
- Runnable offline examples/ (quick-start: BM25-only, all three hybrid
  modes, standalone RRF) with an examples README.

### Added

- Optional LangChain.js adapters (`hybrid-retrieval-engine/langchain`
  subpath export): `HybridRetriever` (BaseRetriever — engine hits mapped to
  LangChain documents with id/score/sources/snippet metadata, mode and
  filter options) and `HybridEmbeddings` (Embeddings — delegates to any
  EmbeddingFunction). `@langchain/core` is an optional peer dependency;
  9 adapter tests run against the real interfaces.

### Added

- `docs/` engineering documentation set: ARCHITECTURE (two-layer system
  overview with Mermaid diagrams, storage layout, determinism), DECISIONS
  (13-entry numbered decision log), TESTING (policy, suite inventory,
  invariants), BENCHMARKS (measured results), SECURITY (threat model),
  RESEARCH (grounding for RRF, Okapi BM25, parent-child retrieval).
- `benchmarks/run.mjs` — tinybench suite over the public API (BM25 build /
  indexed search vs linear-scan baseline, engine modes, metadata filter,
  RRF fusion, tokenizer) with an `npm run bench` script; measured results
  recorded in docs/BENCHMARKS.md.
- README: Mermaid architecture diagram, documentation index, benchmark
  numbers and reproduce commands.

### Fixed

- CLI was unusable end to end: `node:util parseArgs` only accepts `string`/`boolean`
  option types, but the parser was configured with `number`/`array` — every `index` and
  `search` invocation exited with a confusing usage error. Numbers are now parsed and
  validated after `parseArgs`, repeatable options use `multiple: true`, and `--no-explain`
  / `--no-embed` are accepted as documented (`parseArgs` has no `--no-` prefix support).
- `pdf-parse` is now an actual dependency: the PDF adapter and its tests assumed the
  package, but it was never listed, so every real-PDF parse failed with
  `PdfDependencyMissingError` and `tsc` could not resolve the module.
- The adapter no longer consumes the caller's `Uint8Array`: pdf.js transfers the buffer
  to its worker, which detached it and made a second parse of the same bytes fail. A
  private copy is parsed instead (idempotent ingestion).
- Chunking default overlap no longer collides with a small `chunkSize`: overriding only
  `chunkSize` (e.g. 60) used to throw `chunkOverlap must be smaller than chunkSize`
  because the fixed default overlap was 120. The default overlap now scales with the
  requested size (`min(120, floor(chunkSize / 8))`); explicit overlaps are validated
  strictly as before.
- Weighted fusion drops candidates that appear only in lists with weight exactly 0 —
  their fused score is 0 by construction, so with an extreme weight the result is now
  exactly the contributing system's ranking instead of appending zero-score noise.
- Module-shape handling in the PDF adapter detects the pdf-parse v1 default-export
  function again (an ESM namespace object is never a function itself), reading exports
  defensively so strict test-double proxies cannot break shape detection.

### Added

- `hybrid-retrieval` bin: the CLI is now wired as a real executable (`dist/cli/main.js`,
  built by esbuild in `npm run build`) with `index`/`search`/`status` subcommands,
  markdown/PDF/text ingestion, metadata filters, fusion/rerank/granularity flags, JSON
  output, and EPIPE-safe piping.
- 41 additional vitest cases: full `HybridRetrievalEngine` integration suite (ingestion,
  embedding cache, removal, search modes, filters, parent granularity, reranking,
  debug/validation paths), CLI suite (usage, validation, round trip, exit codes),
  core BM25 golden-value tests, and `parseText` tests — 279 cases in total, lifting
  whole-tree coverage from ~50% to 88.8% statements / 81.0% branches / 92.7% functions
  / 90.8% lines.

## [0.1.0] — 2026-12-23

Initial release.

### Added

- `HybridEngine`: BM25 + vector hybrid search with weighted reciprocal-rank
  fusion, per-query `k`, mode selection (`hybrid` / `bm25` / `vector`),
  metadata filters, candidate oversampling, and query-aware snippets
  (best ~24-token window with matches wrapped in `[[ ]]`).
- `BM25Index`: Okapi BM25 with the non-negative idf formulation
  `ln(1 + (N − df + 0.5)/(df + 0.5))`, tf saturation (`k1 = 1.2`), length
  normalization (`b = 0.75`), upsert/remove by document id, and deterministic
  tie-breaking.
- `HashingEmbedder`: deterministic unigram+bigram feature hashing (FNV-1a,
  signed hashing, L2-normalized, 256 dimensions by default) plus the
  `EmbeddingFunction` interface for plugging real models.
- `reciprocalRankFusion`: rank-based list fusion with per-list weights and the
  paper's `k = 60` smoothing constant.
- Storage layer: `DocumentStore` interface, `InMemoryStore`, and
  `SQLiteStore` on the built-in `node:sqlite` (lazily imported so the library
  still runs on Node 20), with `isSqliteAvailable()` runtime probe.
- Unicode-aware tokenizer: `tokenize`, `removeStopwords` (~50-word default
  English list), `bigrams`, CJK single-code-point tokens.
- 139 vitest cases (unit, property-based, runtime-gated SQLite, integration
  with a designed hybrid-beats-both fixture) with enforced coverage
  thresholds; CI matrix across Node 20/22/24.
