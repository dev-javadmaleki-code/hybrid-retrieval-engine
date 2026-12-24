# Contributing

Thanks for considering a contribution.

## Ground rules

- Be precise and technically direct; keep discussions focused on the change.
- All changes must keep the quality gates green:

```bash
npm run lint           # ESLint
npm run format:check   # Prettier
npm run typecheck      # tsc --noEmit
npm run test:coverage  # Vitest with thresholds (85/85/80/85)
npm run build          # tsup build + d.ts
```

## Workflow

1. **Discuss first for behavior changes.** Open an issue describing the use
   case before changing public API.
2. **Branch & commit.** Use Conventional Commit messages
   (`feat:`, `fix:`, `test:`, `docs:`, `chore:`, `ci:`).
3. **Tests required.** Bug fixes need a regression test that fails without the
   fix. New behavior needs unit coverage plus (where applicable) a
   property-based test.
4. **Docs required for public API changes.** Update `README.md` and
   `CHANGELOG.md` (Unreleased section).
5. **Determinism required.** Every new ranking path needs a deterministic
   tie-break; ranking output must be byte-identical across runs.

## Design constraints

- **Zero runtime dependencies** in `dependencies` — new runtime deps will be rejected.
- No network I/O, timers, or threads anywhere in `src/`.
- `node:sqlite` must stay lazily imported inside async methods: the library has to
  keep loading and running on Node 20, where the module does not exist. Never add
  a top-level `import ... from 'node:sqlite'` (not even type-only re-exports that
  emit runtime code).
- Scores from different stages (BM25, cosine, RRF) are not comparable; fusion
  must operate on ranks, not raw scores.
- Invalid configuration fails fast with `RangeError` and a message naming the
  parameter and the constraint.

## Reporting bugs

Include: minimal reproduction (ideally a failing test), Node version, whether
you used `InMemoryStore` or `SQLiteStore`, the engine options, and expected vs
actual ranking. Never include real credentials or private document contents.
