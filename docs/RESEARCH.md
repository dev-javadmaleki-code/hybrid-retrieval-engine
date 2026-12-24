# Engineering research

Notes grounding the algorithms this library implements, with the conclusions drawn for the implementation (see `docs/DECISIONS.md` for the decision log).

## Reciprocal Rank Fusion — Cormack, Clarke & Buettcher, SIGIR 2009

"Reciprocal Rank Fusion outperforms Condorcet and individual Rank Learning Methods in the TREC 2009 Experiment" compares rank-based fusion against Condorcet fusion and learned combination over TREC tracks. The finding: fusing **ranks only** (`score(d) = Σ 1/(k + rank_l(d))`, k = 60) beat alternatives across most tracks, precisely because raw scores from different retrieval systems are not calibrated against each other.

**Applied here.** RRF is the default fusion (D2). Lexical scores are unbounded BM25 sums and vector scores are cosines — comparing them as if calibrated is the exact failure mode the paper addresses. The weighted strategy exists for the case where both lists are on comparable scales and per-list weights are meaningful.

## Okapi BM25 and the non-negative idf

The Robertson–Spärck Jones idf `ln((N − df + 0.5)/(df + 0.5))` goes negative when a term appears in more than half the collection, inverting that term's contribution. Lucene/ATIRE add 1 inside the logarithm (`ln(1 + (N − df + 0.5)/(df + 0.5))`), keeping idf positive while preserving ordering.

**Applied here.** Both the pure `inverseDocumentFrequency` (core) and the index implementation use the Lucene variant (D3); corpus statistics stay corpus-wide under metadata filters (D4), matching Lucene.

## "Retrieve small, return big" — parent–child retrieval

Production RAG systems (notably LlamaIndex's sentence-window/parent retrievers) index small chunks for precision but return a larger context window around the hit for generation quality. Small chunks give the retriever sharp signal; big contexts give the generator enough material.

**Applied here.** The chunker produces parent blocks (≤ `maxParentChars`, split at paragraph boundaries) and recursive children within them (D5). `granularity: 'parent'` returns the parent block and records `matchedChildId`, so the caller can show what matched while presenting the context.

## Min–max normalization and score calibration

Min–max normalizing each retrieval list to [0, 1] is order-preserving **within one list** and deterministic, but a normalized BM25 score is still not a calibrated probability: the distribution shape differs per query and per corpus. This is why weighted fusion is opt-in and RRF is the default (D2, D6).

## Float32 embeddings

Embedding models return float32 values over the wire (OpenAI's API is documented as float32-rounded decimals). Storing/processing vectors as `Float32Array` matches the source precision and quarters memory vs float64 — but exact decimal comparisons are wrong in tests; providers' outputs are asserted with tolerances (D8).

## Percentile bootstrap intervals (measured by retrieval-eval, reused here in spirit)

The sister library `retrieval-eval` computes nearest-rank percentile bootstrap intervals over per-query metric deltas for paired system comparison. This library keeps its own scores un-calibrated on purpose (above), and its `SearchDebug` timings follow the same "measure the stage, expose it to the caller" principle.
