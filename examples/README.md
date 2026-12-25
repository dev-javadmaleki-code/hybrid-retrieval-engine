# Examples

Runnable, dependency-free examples against the built package. Build first,
then run:

```bash
npm run build
node examples/quick-start.mjs
```

- **quick-start.mjs** — BM25-only ranking, hybrid fusion (BM25 + hashing
  vectors + RRF) in all three modes, and standalone `reciprocalRankFusion`
  over arbitrary ranked lists.

The examples are intentionally offline and deterministic: the embedding
function is the built-in `HashingEmbedder`, so no network access or API key
is required.
