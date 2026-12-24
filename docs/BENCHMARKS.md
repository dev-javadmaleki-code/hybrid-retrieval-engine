# Benchmarks

## Environment

| Item    | Value                                                                                                                                                                                     |
| ------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Runtime | Node.js v24.23.0 (development/CI container)                                                                                                                                               |
| OS      | Linux (GitHub-hosted-class container)                                                                                                                                                     |
| Date    | 2026-12-24                                                                                                                                                                                |
| Engine  | tinybench (warm-up 10 iterations, 500 ms measurement window per task)                                                                                                                     |
| Corpus  | Synthetic 1,000 documents × 40 tokens each, drawn from a 512-word vocabulary with a Zipf-like skew (small ids far more frequent), so every query term hits a realistic number of postings |

Reproduce:

```bash
npm install
npm run build
npm run bench
```

## Results (measured 2026-12-24)

| Benchmark                                           | ops/sec | avg (ms) | p99 (ms) |
| --------------------------------------------------- | ------: | -------: | -------: |
| BM25 index build (1,000 docs)                       |      35 |    28.93 |    37.78 |
| BM25 search, single term (indexed)                  |  12,324 |     0.08 |     0.17 |
| BM25 search, 3-term query (indexed)                 |   6,781 |     0.15 |     0.21 |
| linear-scan baseline, 3-term substring (1,000 docs) |  15,708 |     0.06 |     0.08 |
| engine search, bm25 mode (indexed)                  |   3,312 |     0.30 |     0.41 |
| engine search, hybrid mode (indexed)                |     919 |     1.09 |     1.38 |
| engine search with metadata filter (indexed)        |   4,387 |     0.23 |     0.30 |
| reciprocalRankFusion, 2 × 1,000 ranked lists        |  22,995 |     0.04 |     0.05 |
| tokenize 25 KB of text                              |     581 |     1.78 |     3.63 |

## Reading the numbers honestly

- **The linear-scan baseline beats BM25 search per query at this corpus size — and that is expected.** At 1,000 documents, scanning 40-token strings with `String.includes` is nearly free (0.06 ms), while BM25 pays tokenization plus inverted-index lookups (0.15 ms). The scan does not rank by relevance, cannot do partial matching of separate query terms as a single ranked list, and scales as O(corpus × |text|) per query. BM25's postings scale with the number of matching documents. The crossover where the index wins on raw speed is corpus-size dependent; at 1,000 docs both paths are sub-millisecond and the ranking quality is the reason to use the index.
- **Index build is the expensive one-time step** (~29 ms per 1,000 docs here). Search tasks run against a prebuilt index; the engine (`HybridEngine`) rebuilds its internal index on `upsert`, which is why the engine benchmarks measure per-query cost after ingestion.
- **Hybrid mode costs ~3.6× the bm25-only path** (1.09 ms vs 0.30 ms): the dominant extra work is embedding the query plus cosine over all indexed children, plus fusion. RRF fusion itself is cheap (0.04 ms for two 1,000-entry lists) — the vector stage, not the fusion, is the cost.
- **Metadata filters are not slow** — the filtered engine search is _faster_ than the unfiltered one because the SQL predicate removes candidates before scoring.
