# hybrid-retrieval-engine

**Local-first hybrid retrieval engine combining BM25 and vector search with reciprocal-rank fusion, backed by SQLite.**

[![CI](https://github.com/dev-javadmaleki-code/hybrid-retrieval-engine/actions/workflows/ci.yml/badge.svg)](https://github.com/dev-javadmaleki-code/hybrid-retrieval-engine/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

> Part of the [ai-engineering-portfolio](https://github.com/dev-javadmaleki-code/ai-engineering-portfolio) collection.

`hybrid-retrieval-engine` is a zero-runtime-dependency TypeScript library that gives RAG pipelines
and local search tools what neither a keyword index nor an embedding index can give alone:
documents that match the query's **exact vocabulary** and documents that match its **meaning**,
fused into one consensus ranking. It runs entirely on your machine — the lexical stage is an
inverted-index BM25, the vector stage defaults to a deterministic hashing embedder (or your own
model), and persistence is a single SQLite file through Node's built-in `node:sqlite` driver.

## Table of contents

1. [The engineering problem](#the-engineering-problem)
2. [Features](#features)
3. [Installation](#installation)
4. [Quick start](#quick-start)
5. [Public API](#public-api)
6. [Architecture](#architecture)
7. [BM25 in one paragraph](#bm25-in-one-paragraph)
8. [Reciprocal rank fusion](#reciprocal-rank-fusion)
9. [SQLite storage](#sqlite-storage)
10. [Bringing your own embeddings](#bringing-your-own-embeddings)
11. [Testing strategy](#testing-strategy)
12. [Performance characteristics](#performance-characteristics)
13. [Roadmap](#roadmap)
14. [License](#license)

## The engineering problem

Every retrieval system that feeds an LLM (RAG context, agent memory, semantic cache, doc search)
faces the same trade-off between two families of rankers:

**Keyword-only retrieval (BM25, TF-IDF)** is fast, exact, and trivially debuggable. It fails in
two ways that matter for AI systems:

- **Vocabulary mismatch.** A user asks about _"persisting embeddings"_ while the document says
  _"storing vectors"_ — zero shared terms, zero score, invisible result. BM25 has no notion of
  semantic proximity.
- **No notion of "aboutness".** A document that repeats one rare query term five times outranks a
  document that is _about_ the query in every other respect.

**Embedding-only retrieval (cosine over model vectors)** fixes vocabulary mismatch — that is its
whole job — but it fails in the mirror-image ways:

- **Exact identifiers are noise to it.** Product SKUs, function names, error codes, version
  numbers, and rare domain terms ("`ERR_SQLITE_RANGE`") contribute little to a sentence-level
  embedding. The user who pastes an exact error code wants the exact page.
- **Common terms crowd out rare ones.** Cosine similarity over hashed or pooled features is
  idf-blind: a document dense with _common_ query words can outrank one containing the _rare_
  term the user actually needed.
- **Cost and cold starts.** Every document and query needs an embedding call (network, latency,
  money) before anything can be searched.

**Hybrid + RRF wins when either failure mode is possible**, which in practice is most corpora:
technical docs (exact APIs + conceptual questions), support tickets (error strings + paraphrased
symptoms), and agent memory (IDs + goals). Instead of trusting either ranker's raw scores — which
live on incomparable scales — reciprocal-rank fusion only looks at _ranks_: a document found near
the top of both lists is a consensus result and beats a document that is merely one list's
favorite. The integration test corpus in this repo is deliberately built so BM25's top documents
and cosine's top documents disagree, and the fused ranking surfaces both targets together.

## Features

- **Zero runtime dependencies** — pure TypeScript on native Node.js APIs; nothing to install, no
  supply-chain surface, no bundler surprises.
- **True hybrid ranking** — BM25 + vector candidate lists fused with weighted, tunable RRF
  (`k = 60` by default), not a naive score sum.
- **Pluggable embedding** — ships with a deterministic, L2-normalized `HashingEmbedder`
  (unigram + bigram feature hashing with FNV-1a and signed hashing); inject any model via the
  `EmbeddingFunction` interface.
- **Pluggable storage** — `InMemoryStore` (always available) and `SQLiteStore`
  (built-in `node:sqlite`, upserts, prepared statements, JSON metadata) behind one interface.
- **Node 20 safe, Node 22.5+ durable** — `node:sqlite` is imported lazily inside async methods,
  so the module loads and runs on Node 20 with the in-memory store.
- **Unicode-aware tokenizer** — ASCII lowercasing, Unicode letters/digits kept in runs, CJK
  code points as single tokens, ~50-word default English stopword list, bigram helper.
- **Snippets for free** — every hit carries the best ~24-token window of the document with
  query-term matches wrapped in `[[ ]]`, computed with a sliding window, no extra index pass.
- **Deterministic and fully tested** — stable tie-breaking by document id everywhere;
  279 vitest cases (unit, integration, property-based) with enforced coverage thresholds.

## Installation

```bash
npm install hybrid-retrieval-engine
```

Requirements: Node.js **>= 20** (>= 22.5 if you want SQLite persistence). The package is ESM
only.

## Quick start

```ts
import { HybridEngine, SQLiteStore, isSqliteAvailable } from 'hybrid-retrieval-engine'

async function main() {
  // Durable storage when the runtime has node:sqlite, in-memory otherwise.
  const store = (await isSqliteAvailable()) ? new SQLiteStore('retrieval.db') : undefined

  const engine = new HybridEngine({ store })

  await engine.upsert([
    {
      id: 'doc-1',
      text: 'SQLite backed storage for local first applications. Documents, text, metadata.',
      metadata: { source: 'docs', section: 3 },
    },
    {
      id: 'doc-2',
      text: 'Hybrid retrieval fuses keyword rankings with vector rankings into one list.',
      metadata: { source: 'blog', section: 7 },
    },
  ])

  const hits = await engine.search('sqlite hybrid retrieval', { k: 5 })

  for (const hit of hits) {
    console.log(hit.id, hit.score.toFixed(4), hit.sources, hit.snippet)
    // e.g. doc-2 0.0161 ['bm25','vector'] [[hybrid]] [[retrieval]] fuses ...
  }
}

main()
```

Filtering, mode selection, and per-query oversampling are one option object away:

```ts
const hits = await engine.search('sqlite storage', {
  k: 10,
  mode: 'hybrid', // 'bm25' | 'vector' | 'hybrid' (default)
  filter: (doc) => doc.metadata?.source === 'docs',
  candidateMultiplier: 50, // BM25 retrieves k * 50 candidates before fusion
})
```

## Command line interface

The package also ships a `hybrid-retrieval` bin (built with esbuild, zero extra install
steps) for indexing files and searching a local database without writing code. The CLI is
offline by design: it uses the deterministic mock embedder, never a network API.

```console
$ hybrid-retrieval index notes.md docs/*.txt --db retrieval.db
Indexed 2 document(s): 5 chunk(s) (2 parent block(s)), 5 newly embedded, 0 cache hit(s), 1834 characters.

$ hybrid-retrieval search "bm25 saturation" --db retrieval.db --top 3
1. score=0.0323 notes.md [0..204]
   ...
2. score=0.0281 docs/glossary.txt [18..197]

$ hybrid-retrieval status --db retrieval.db
```

Highlights: `.md` files ingest through the layout-aware markdown parser and `.pdf` files
through `pdf-parse` (both fully offline); `--meta k=v` attaches filterable document
metadata; `--filter '{"doc.tag":"api"}'` applies it at query time; `--fusion weighted`
with `--lexical-weight`/`--vector-weight` selects the fusion strategy; `--rerank mock`
enables the deterministic token-overlap reranker; `--parent` returns parent context
blocks instead of matched chunks; `--json` produces machine-readable output and
`--debug` prints per-stage timings and pipeline notes. Exit codes separate usage errors
(2) from execution errors (1); the full option surface is in `hybrid-retrieval --help`
and covered by `tests/unit/cli.test.ts`.

## Public API

| Export                                        | Kind     | Purpose                                                        |
| --------------------------------------------- | -------- | -------------------------------------------------------------- |
| `HybridEngine`                                | class    | Orchestrates store + both indexes + fusion; `upsert`, `search` |
| `InMemoryStore`                               | class    | Insertion-ordered `Map`-backed `DocumentStore`                 |
| `SQLiteStore`                                 | class    | Durable `node:sqlite`-backed `DocumentStore`                   |
| `isSqliteAvailable()`                         | async fn | Runtime probe for `node:sqlite` (Node >= 22.5)                 |
| `BM25Index`                                   | class    | Standalone Okapi BM25 index: `add`, `remove`, `size`, `search` |
| `HashingEmbedder`                             | class    | Deterministic unigram+bigram feature-hashing embedder          |
| `cosine(a, b)`                                | fn       | Cosine similarity with zero-vector and mismatch guards         |
| `topK(vectors, query, k)`                     | fn       | Cosine top-k over a `Map` of vectors                           |
| `reciprocalRankFusion(lists, opts?)`          | fn       | Weighted RRF over any number of `ScoredDoc[]` ranked lists     |
| `tokenize(text)`                              | fn       | Positional tokenizer: `Token { raw, term, position }`          |
| `removeStopwords(tokens, stopwords?)`         | fn       | Default ~50-word English list or your own                      |
| `bigrams(terms)`                              | fn       | Space-joined adjacent pairs, collision-free for tokens         |
| `DEFAULT_STOPWORDS`                           | const    | The default stopword list                                      |
| `Document`, `ScoredDoc`, `SearchHit`          | types    | Core data shapes                                               |
| `SearchOptions`, `SearchMode`, `BM25Options`  | types    | Per-query / per-index tuning                                   |
| `HybridEngineOptions`, `DocumentStore`        | types    | Engine construction and storage contract                       |
| `EmbeddingFunction`, `HashingEmbedderOptions` | types    | Embedding contract and hashing embedder options                |
| `RRFOptions`, `Token`, `RetrievalSource`      | types    | Remaining public types                                         |

## Architecture

```mermaid
flowchart TB
    U["upsert(docs)"] --> HE["HybridEngine"]
    HE --> ST["DocumentStore<br/>InMemoryStore / SQLiteStore (node:sqlite, lazy)"]
    HE --> BM25I["BM25Index.add(all)"]
    HE --> EMB["embed(all.texts)"]
    Q["search(query, opts)"] --> PL["pipeline:<br/>tokenize → filter → BM25 + vector → RRF fuse"]
    PL --> HITS["SearchHit[]<br/>score, sources, snippet, telemetry"]

    subgraph CORE["Retrieval core (powers the CLI bin)"]
        direction LR
        PARSE["parseText / parseMarkdown / parsePdf"] --> CHUNK["chunkDocument<br/>(parent–child, tiling invariants)"]
        CHUNK --> CACHE["embedding cache<br/>(content-hash keys)"]
        CACHE --> SQL["SqliteStore<br/>postings + vectors + filters"]
    end

    CLI["hybrid-retrieval CLI<br/>index / search / status"] --> CORE
```

Two layers: the public library API (`HybridEngine` & co., this diagram) and the retrieval core (ingestion → chunking → embedding → SQLite → explained search) that powers the CLI. See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for the full module map and dependency rules.

ASCII sketch of the library engine:

```
                 upsert(docs)
                      │
                      ▼
        ┌───────────────────────────┐
        │        HybridEngine        │
        │                           │
        │  store.add(docs)          │      ┌──────────────────────┐
        │  store.getAll() ──────────┼─────▶│     DocumentStore    │
        │                           │      │ InMemoryStore        │
        │  rebuild:                 │      │ SQLiteStore          │
        │   BM25Index.add(all)      │      │ (node:sqlite, lazy)  │
        │   embed(all.texts)        │      └──────────────────────┘
        └────────────┬──────────────┘
                     │
                     │ search(query, opts)
                     ▼
        ┌────────────────────────────────────────────────┐
        │                    pipeline                     │
        │                                                │
        │  query ──tokenize──▶ terms (stopword-filtered)  │
        │                                                │
        │  ┌─────────────────┐   ┌────────────────────┐  │
        │  │  BM25 stage     │   │   Vector stage     │  │
        │  │ postings lookup │   │ embed(query)       │  │
        │  │ top k×mult      │   │ cosine vs vectors  │  │
        │  └────────┬────────┘   │ top 50 (score > 0) │  │
        │           │            └─────────┬──────────┘  │
        │           ▼                      ▼             │
        │      ScoredDoc[]            ScoredDoc[]        │
        │           └─────────┬────────────┘             │
        │                     ▼                          │
        │        reciprocalRankFusion (k=60,             │
        │        weights [bm25, vector])                 │
        │                     ▼                          │
        │       fused ranking ──filter──▶ top-k          │
        │                     ▼                          │
        │      SearchHit[] (text, metadata,              │
        │      sources, snippet with [[ ]])              │
        └────────────────────────────────────────────────┘
```

Everything is deterministic: identical inputs produce byte-identical rankings, and every
tie (equal BM25 score, equal cosine, equal fused score) is broken by ascending document id.

## BM25 in one paragraph

For a query term `t` and document `d`, Okapi BM25 scores

```
score(d, Q) = Σ_{t ∈ Q}  idf(t) · tf(t,d)·(k1+1) / (tf(t,d) + k1·(1 − b + b·|d|/avgdl))
idf(t)      = ln(1 + (N − df + 0.5)/(df + 0.5))
```

with defaults `k1 = 1.2` (term-frequency saturation: the 5th repetition of a term adds much
less than the 1st) and `b = 0.75` (length normalization against the corpus average `avgdl`).
The `+1` inside the logarithm keeps `idf` strictly positive, so terms appearing in more than
half the corpus still contribute non-negative weight. The index stores a term → docId → tf
postings map, so query cost is proportional to the postings of the query terms, not to corpus
size.

## Reciprocal rank fusion

RRF (Cormack, Clarke & Buettcher, SIGIR 2009) combines ranked lists using only their ranks:

```
RRF(d) = Σ_i  w_i / (k + rank_i(d))        rank_i(d) ∈ {1, 2, 3, ...}
```

with the paper's default `k = 60` and per-list weights `w_i` (this engine defaults to
`[0.5, 0.5]`). The constant `k` is the whole trick: it dampens the contribution of top ranks —
rank 1 gives `1/61 ≈ 0.0164` and rank 10 gives `1/70 ≈ 0.0143`, a ratio of only ~1.15 — so a
single list's favorite cannot dominate the fusion, and documents that appear in _multiple_
lists accumulate contributions. A doc at rank 1 of one list and rank 4 of the other scores
`0.5/61 + 0.5/64 ≈ 0.0160`, beating either list's solo rank-1 entry (`≈ 0.0082` with equal
weights). Because raw BM25 scores (unbounded, idf-scaled) and cosine similarities ([-1, 1]) are
not comparable, fusing ranks rather than scores is what makes hybrid retrieval robust without
score normalization heuristics.

## SQLite storage

`SQLiteStore` persists documents in a single table:

```sql
CREATE TABLE IF NOT EXISTS documents (
  id TEXT PRIMARY KEY,
  text TEXT NOT NULL,
  metadata TEXT
);
```

- `metadata` is JSON-encoded on write and parsed on read (`undefined` ↔ SQL `NULL`); values
  must be JSON-serializable.
- `getAll()` returns rows in insertion order (`ORDER BY rowid`); an upsert rewrites an id in
  place and keeps its original position, matching `InMemoryStore` semantics.
- All statements are prepared once per connection and reused.
- `":memory:"` opens a private in-memory database (used heavily in the test suite).
- `close()` releases the connection; any subsequent call transparently reopens the file.

**Node version note.** `node:sqlite` exists only on **Node >= 22.5** (experimental there, stable
on newer lines). The import is performed lazily inside async methods, so the module — and
everything that imports it, including the whole engine — still loads and runs on Node 20 with
`InMemoryStore`. Probe at runtime:

```ts
const store = (await isSqliteAvailable()) ? new SQLiteStore('retrieval.db') : undefined
const engine = new HybridEngine({ store }) // undefined ⇒ InMemoryStore
```

Calling `SQLiteStore` methods on a runtime without `node:sqlite` throws a descriptive error
instead of crashing the process at import time.

## Bringing your own embeddings

The vector stage only requires the two-method `EmbeddingFunction` interface:

```ts
import { HybridEngine } from 'hybrid-retrieval-engine'
import type { EmbeddingFunction } from 'hybrid-retrieval-engine'

const embedder: EmbeddingFunction = {
  // Must be deterministic and return exactly one vector per input text.
  embed: async (texts) => texts.map((text) => myModel.encode(text, { normalize: true })),
}

const engine = new HybridEngine({ embed: embedder })
```

Contract details worth knowing:

- Vectors must be consistently dimensioned; `cosine` throws a `RangeError` on mismatch, which
  the engine propagates — a wrong-shape provider fails loudly, not silently.
- The engine re-embeds the whole corpus on every `upsert` (a rebuild; see
  [performance](#performance-characteristics)), and embeds the query once per `search` in
  vector or hybrid mode.
- An `embed` that returns the wrong number of vectors (for the corpus batch or for the query)
  throws a `RangeError`.
- The default `HashingEmbedder` is deliberately included so the library is useful with **zero**
  embedding infrastructure: deterministic, L2-normalized, signed feature hashing of unigrams
  and bigrams at 256 dimensions (`dims` and `useBigrams` are configurable). It behaves like a
  fast lexical baseline, not like a semantic model — which is exactly what makes it a faithful
  default for tests, demos, and offline builds.

## Testing strategy

- **Unit tests per stage** (`tests/unit/`): tokenizer (ASCII, punctuation, Unicode, CJK,
  stopwords, bigrams), BM25 (hand-computed scores on a two-document corpus, tf and length
  effects, removal, upsert, idf, validation), vector (cosine on known/orthogonal/opposite
  vectors, embedder determinism and unit norms, `topK` semantics), RRF (hand-computed fusions,
  weight and `k` effects, validation), storage (roundtrips, upserts, reopen persistence for
  both stores).
- **Property-based tests** (fast-check): tokenizer invariants (non-empty terms, monotonic
  positions, ASCII lowercasing) and embedder invariants (determinism, dims, unit-or-zero norm).
- **Integration tests** (`tests/integration/`): a designed ~10-document corpus
  (`tests/fixtures/corpus.ts`) where the exact-keyword document wins pure BM25, the related
  document wins pure vector search, and hybrid fusion surfaces **both** in the top 2 while
  improving each target's rank over its weaker single stage; plus modes, filters, snippets,
  upsert-replacement, custom embedders, and error paths.
- **Runtime-gated SQLite tests**: the `SQLiteStore` suite is wrapped in
  `describe.skipIf(!(await isSqliteAvailable()))` with a complementary suite asserting the
  graceful-failure path on runtimes without `node:sqlite`, so the same test files run on
  Node 20, 22, and 24.
- **Coverage thresholds** enforced in CI: 85% statements, 80% branches, 85% functions, 85%
  lines (measured: 88.8/81.0/92.7/90.8 over the whole `src/` tree, including the CLI).

## Performance characteristics

- **Search** is O(query terms × matching postings) for the BM25 stage plus O(N·d) for the
  cosine stage (N = documents, d = vector dimensions). On a 10k-document corpus with the
  default 256-dim hasher, hybrid queries run in single-digit milliseconds; the lexical stage
  alone is effectively constant in corpus size for selective queries. Measured numbers for a
  1,000-document synthetic corpus (BM25 search ≈ 12.3k ops/s, hybrid ≈ 0.9k ops/s, RRF
  fusion of two 1,000-entry lists ≈ 23k ops/s) and the reproduce commands live in
  [docs/BENCHMARKS.md](docs/BENCHMARKS.md) — `npm run bench`.
- **Upsert** rebuilds both indexes from the store: O(total tokens) for BM25 reindexing and one
  batched `embed` call for the whole corpus (or one call per custom-embedder batching policy).
  This is the deliberate simplicity/performance trade-off of v0.1: it keeps idf statistics and
  embeddings consistent after any mutation without incremental bookkeeping. For
  append-heavy workloads, upsert in batches; incremental indexing is on the roadmap.
- **Memory** is dominated by the embeddings (N × d numbers), the postings map
  (O(unique terms × docs containing them)), and the stored documents themselves.
- **SQLite durability** costs one prepared-statement upsert per document; reads are single
  index-lookup statements. `:memory:` databases have no disk I/O at all.
- No network I/O, no timers, no threads anywhere in `src/` — the library is safe to embed in
  servers, CLIs, edge functions, and tests alike.

## LangChain.js adapters (optional)

The engine ships as LangChain building blocks via a subpath export:

```bash
npm install hybrid-retrieval-engine @langchain/core   # peer dependency, optional
```

```ts
import { HybridEngine, HashingEmbedder } from 'hybrid-retrieval-engine'
import { HybridRetriever, HybridEmbeddings } from 'hybrid-retrieval-engine/langchain'

const engine = new HybridEngine({ embed: new HashingEmbedder() })
await engine.upsert(docs)

const retriever = new HybridRetriever({ engine, k: 4, mode: 'hybrid' })
const embeddings = new HybridEmbeddings({ embedding: new HashingEmbedder() })

// standard RAG chain: { context: retriever | format, question } | model
```

`HybridRetriever` maps each hit to a LangChain `Document` (`pageContent` +
`metadata` carrying `id`, `score`, `sources`, `snippet`); `HybridEmbeddings`
delegates to any `EmbeddingFunction`, so the hashing embedder's determinism
carries over. The adapters are **optional**: `@langchain/core` is an optional
peer dependency — the core package stays dependency-free. Tested (9 cases)
against real `@langchain/core` interfaces.

## Documentation

| Document                                     | Contents                                                                                         |
| -------------------------------------------- | ------------------------------------------------------------------------------------------------ |
| [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) | Two-layer system overview with Mermaid diagrams, module boundaries, storage layout, determinism  |
| [docs/DECISIONS.md](docs/DECISIONS.md)       | Numbered engineering decision log (fusion defaults, chunking invariants, PDF handling, bundling) |
| [docs/TESTING.md](docs/TESTING.md)           | Test policy, suite inventory, invariants under test, coverage gates                              |
| [docs/BENCHMARKS.md](docs/BENCHMARKS.md)     | Measured throughput results and how to reproduce them                                            |
| [docs/SECURITY.md](docs/SECURITY.md)         | Threat model: filter SQL construction, network egress, untrusted PDFs, DoS bounds                |
| [docs/RESEARCH.md](docs/RESEARCH.md)         | Research notes grounding RRF, Okapi BM25, parent–child retrieval, float32 embeddings             |

## Roadmap

- Incremental BM25 upserts (per-document postings patching) instead of full rebuilds.
- Optional embedding cache keyed by document hash for custom embedders.
- BM25 field weighting (title vs body) and per-field snippets.
- pluggable reranker hook between fusion and top-k.
- Optional persistence for indexes (store BM25 stats and vectors alongside documents).
- CRAN-style recall/precision harness in the sibling `retrieval-eval` repo.

## License

[MIT](LICENSE) — Copyright (c) 2026 dev-javadmaleki-code.
