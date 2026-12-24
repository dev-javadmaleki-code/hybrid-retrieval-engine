# Security review

Threat model: this is a **local** retrieval library — it indexes files the application hands it and answers queries. The interesting risks are file handling, SQL construction, injection through metadata, and the single network path.

## Findings and mitigations

**SQL injection through metadata filters — mitigated by design.** Filter field names are validated against `^[A-Za-z0-9][A-Za-z0-9 _.-]*$` before being placed inside a `json_extract` path, and all values are bound as SQL parameters; nothing from a filter is ever interpolated into SQL text. Invalid field names raise `FilterError` with the offending name.

**Network egress — one module, explicit opt-in.** All network I/O lives in `adapters/embeddings-openai.ts`, constructed only when the application passes `createOpenAIEmbeddingProvider(...)` explicitly. The CLI never constructs it (offline by design). API keys are read from configuration or `OPENAI_API_KEY` at call time and are never embedded in error messages or logs; transport failures classify without echoing headers.

**PDF parsing — untrusted bytes behind a dependency.** `parsePdf` feeds caller bytes to `pdf-parse`/pdf.js inside this process. PDFs are a historically rich parser-exploitation surface. Mitigations: the adapter is lazy (installs that never parse PDFs never load the code), parse failures are wrapped as `IngestionError` with the cause attached, and a private copy of the input is parsed so the caller's buffer is never handed to the worker. If you ingest hostile PDFs at scale, run ingestion in a worker/workerd sandbox — the library keeps `parsePdf` isolated behind an adapter interface for exactly this.

**Path handling.** The CLI reads exactly the files named on the command line, refuses inputs over 256 MB, and maps read errors to exit code 1 without stack traces. It never writes outside `--db` and `--out` targets supplied by the operator.

**Secrets in reports.** Reports contain document metadata, chunk text and scores. The embedding cache stores only content hashes plus vectors — never API keys. `SearchDebug` includes timings and pipeline notes, not request headers.

**Dependency surface.** One runtime dependency (`pdf-parse`), which itself vendors pdf.js. Dev-only: vitest, eslint, prettier, tsup, esbuild, TypeScript, fast-check, tinybench, `@types/node`. No postinstall scripts anywhere in the dependency tree (verified via `npm ls` and lockfile audit on install).

**Denial of service.** Chunking validates `chunkSize ≥ 16`, integer overlap `< chunkSize`, and `maxParentChars ≥ chunkSize` up front (fail-fast `ConfigurationError`); `search` validates `topK`/`candidateK`; the CLI caps input file size. The tokenizer is linear in input length and used on bounded chunks.
