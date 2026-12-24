/**
 * Error taxonomy for hybrid-retrieval-engine.
 *
 * Every error extends {@link HybridRetrievalError}, carries a stable `code`,
 * and a structured `context` object containing only identifiers, counts, and
 * configuration values — never document content, credentials, or API keys.
 *
 * @module
 */

/** Base class for all errors thrown by this library. */
export class HybridRetrievalError extends Error {
  /** Stable machine-readable error code. */
  readonly code: string
  /** Structured context (ids, counts, config values). No secrets, no content. */
  readonly context: Readonly<Record<string, unknown>>

  constructor(code: string, message: string, context: Readonly<Record<string, unknown>> = {}) {
    super(message)
    this.name = 'HybridRetrievalError'
    this.code = code
    this.context = context
  }
}

/** Invalid configuration or options (engine config, search options, chunking). */
export class ConfigurationError extends HybridRetrievalError {
  constructor(message: string, context: Readonly<Record<string, unknown>> = {}) {
    super('CONFIG', message, context)
    this.name = 'ConfigurationError'
  }
}

/** A source could not be read or parsed. Wraps the underlying cause. */
export class IngestionError extends HybridRetrievalError {
  constructor(message: string, context: Readonly<Record<string, unknown>> = {}, cause?: unknown) {
    super('INGESTION', message, context)
    this.name = 'IngestionError'
    if (cause !== undefined) {
      this.cause = cause
    }
  }
}

/** PDF parsing was requested but the optional `pdf-parse` package is not installed. */
export class PdfDependencyMissingError extends HybridRetrievalError {
  constructor() {
    const message =
      "PDF ingestion requires the optional dependency 'pdf-parse'. " +
      'Install it in your project: npm install pdf-parse'
    super('PDF_DEPENDENCY_MISSING', message, { package: 'pdf-parse' })
    this.name = 'PdfDependencyMissingError'
  }
}

/** SQLite storage operation failed. Wraps the underlying error. */
export class StorageError extends HybridRetrievalError {
  constructor(message: string, context: Readonly<Record<string, unknown>> = {}, cause?: unknown) {
    super('STORAGE', message, context)
    this.name = 'StorageError'
    if (cause !== undefined) {
      this.cause = cause
    }
  }
}

/** An embedding provider failed (network, API, or protocol error). */
export class EmbeddingProviderError extends HybridRetrievalError {
  constructor(message: string, context: Readonly<Record<string, unknown>> = {}, cause?: unknown) {
    super('EMBEDDING_PROVIDER', message, context)
    this.name = 'EmbeddingProviderError'
    if (cause !== undefined) {
      this.cause = cause
    }
  }
}

/** An invalid metadata filter (unknown operator, bad field name, bad value). */
export class FilterError extends HybridRetrievalError {
  constructor(message: string, context: Readonly<Record<string, unknown>> = {}) {
    super('FILTER', message, context)
    this.name = 'FilterError'
  }
}

/** A search pipeline stage failed. `context.stage` names the failing stage. */
export class SearchError extends HybridRetrievalError {
  constructor(
    stage: 'lexical' | 'vector' | 'fusion' | 'rerank',
    message: string,
    context: Readonly<Record<string, unknown>> = {},
    cause?: unknown
  ) {
    super('SEARCH', message, { stage, ...context })
    this.name = 'SearchError'
    if (cause !== undefined) {
      this.cause = cause
    }
  }
}
