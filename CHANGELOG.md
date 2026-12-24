# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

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
