# Architecture

## System overview

`hybrid-retrieval-engine` is a local-first hybrid retrieval library in two layers:

- **The public library API** (`src/` root modules, exported by `src/index.ts`): `HybridEngine`, `BM25Index`, `InMemoryStore` / `SQLiteStore`, `HashingEmbedder`, `reciprocalRankFusion`, and the tokenizer. This is the surface documented in the README — a zero-dependency npm library (ESM, `node:sqlite` optional at runtime).
- **The retrieval core** (`src/core/`, `src/adapters/`): the full ingestion → chunking → indexing → search pipeline that powers the `hybrid-retrieval` CLI bin. Ingestion parses text/markdown/PDF into sections, chunks them into parent–child hierarchies, embeds children through a content-hash cache, and stores everything in a SQLite-backed store with compiled metadata filters.

```mermaid
flowchart TB
    subgraph Public[Public library API — src/ root]
        HE[HybridEngine] --> BM25[BM25Index]
        HE --> VEC[HashingEmbedder<br/>cosine / topK]
        HE --> ST[InMemoryStore / SQLiteStore]
        HE --> RRF[reciprocalRankFusion]
        HE --> TOK[tokenize / bigrams / stopwords]
    end

    subgraph Core[Retrieval core — src/core + src/adapters]
        direction LR
        PARSE[parseText / parseMarkdown / parsePdf] --> CHUNK[chunkDocument<br/>parent–child, tiling invariants]
        CHUNK --> EMB[embedding cache<br/>content-hash keys] --> STORE[SqliteStore<br/>BM25 postings + vectors]
        Q[search pipeline] --> FUSE[fuse: RRF / weighted] --> RER[reranker port]
        STORE --> Q
    end

    CLI[hybrid-retrieval CLI bin<br/>src/cli/main.ts] --> Core
```

## The search pipeline (core layer)

```mermaid
flowchart LR
    Q[query] --> N[normalization + tokenization]
    N --> F[metadata filter → SQL predicate]
    F --> LEX[BM25 over postings<br/>corpus-wide statistics]
    F --> VEC[cosine over child vectors]
    LEX --> FU[fusion: RRF k=60 or weighted]
    VEC --> FU
    FU --> RR[optional reranker]
    RR --> GR[granularity: child or parent]
    GR --> H[SearchHit + score explanation]
```

Every stage is observable: hits carry per-result explanations (`lexical` rank/score, `vector` rank/score, fusion contributions, rerank score), and `debug: true` adds per-stage timings and pipeline notes (e.g. the lexical fallback when embeddings are configured but not yet indexed).

## Module boundaries and dependency rules

```mermaid
flowchart LR
    index[index.ts public API] --> engine[engine / bm25 / vector / rrf / storage / tokenizer]
    cli[cli/main.ts] --> core[core/engine]
    core --> chunker[core/chunker]
    core --> fusion[core/fusion]
    core --> bm25c[core/bm25 pure formula]
    core --> errors[core/errors]
    core --> adapters[adapters: text, markdown, pdf, embeddings, reranker, storage-sqlite]
    adapters --> errors
    storage[storage.ts root] -.->|lazy dynamic import| nodesql[node:sqlite]
```

Rules:

- The root modules never import from `src/core/` — the public library stands alone and stays loadable without the CLI machinery.
- The core layer never imports from the root modules; it owns its own types (`core/types.ts`) so the CLI cannot accidentally couple to the library's public shapes.
- `node:sqlite` is imported lazily and dynamically by the root `storage.ts` (specifier computed, so bundlers cannot rewrite it), and defensively by `adapters/storage-sqlite.ts`. The library runs on Node 20+; durable storage activates when the runtime has `node:sqlite` (Node ≥ 22.5).
- `pdf-parse` is the only runtime dependency and is imported lazily inside `parsePdf`; PDF-less installs still work for text/markdown ingestion.
- All network I/O lives in exactly one module (`adapters/embeddings-openai.ts`), constructed only when the application explicitly asks for it.

## Storage layout (SQLite)

The core store keeps: `documents` (id, source, metadata JSON), `chunks` (parent/child rows with `charStart`/`charEnd`, heading path, page, metadata JSON), postings for the BM25 inverted index, child embedding vectors, and a persistent embedding cache keyed by `(model, content hash)`. Metadata filters compile to SQL predicates over `json_extract` of the document/chunk metadata columns; **field names are validated against a strict pattern and values are bound as parameters — never interpolated**.

## Determinism

Tie-breaking by chunk/document id everywhere; the embedding cache key is a content hash so repeated ingestion is idempotent; `parsePdf` parses a private copy of the caller's bytes (pdf.js transfers its input buffer to a worker); the mock embedding provider is a pure hash function. Identical inputs produce byte-identical reports and identical rankings.
