/**
 * OpenAI embeddings adapter — the only code in this library that can perform
 * network I/O, and only when the application explicitly constructs it.
 *
 * Uses the platform `fetch`; the implementation injects a fetch function in
 * tests, so the suite never touches the network. API keys are read from
 * configuration or the `OPENAI_API_KEY` environment variable at call time and
 * are never embedded in errors or logs.
 *
 * @module
 */

import { EmbeddingProviderError } from '../core/errors.js'
import type { EmbeddingProvider } from '../core/types.js'

export interface OpenAIEmbeddingOptions {
  /** API key. Falls back to `OPENAI_API_KEY` when omitted. */
  apiKey?: string
  /** Model name. Default `text-embedding-3-small`. */
  model?: string
  /** Embedding dimensionality reported by the provider. Default 1536. */
  dim?: number
  /** Request `dimensions` for models that support it (e.g. the `-3-` family). */
  dimensions?: number
  /** API base URL. Default `https://api.openai.com`. */
  baseUrl?: string
  /** Inputs per HTTP request. Default 128. */
  batchSize?: number
  /**
   * Fetch implementation. Injectable so tests run offline; defaults to global
   * `fetch`.
   */
  fetchImpl?: typeof fetch
}

interface EmbeddingResponseShape {
  data?: ReadonlyArray<{ embedding?: number[]; index?: number }>
  error?: { message?: string }
}

/** Default model of the adapter. */
export const DEFAULT_OPENAI_MODEL = 'text-embedding-3-small'

/** Dimension of the default model. */
export const DEFAULT_OPENAI_DIM = 1536

/**
 * Create an OpenAI embeddings provider.
 *
 * @throws {@link EmbeddingProviderError} when `apiKey` is missing at call time
 * or a request fails; the error never includes the API key.
 */
export function createOpenAIEmbeddingProvider(
  options: OpenAIEmbeddingOptions = {}
): EmbeddingProvider {
  const model = options.model ?? DEFAULT_OPENAI_MODEL
  const dim = options.dim ?? options.dimensions ?? DEFAULT_OPENAI_DIM
  const baseUrl = options.baseUrl ?? 'https://api.openai.com'
  const batchSize = options.batchSize ?? 128
  const doFetch = options.fetchImpl ?? fetch

  return {
    id: `openai:${model}${options.dimensions !== undefined ? `:${options.dimensions}` : ''}`,
    dim,
    async embed(texts: readonly string[]): Promise<Float32Array[]> {
      if (texts.length === 0) return []
      const apiKey = options.apiKey ?? process.env['OPENAI_API_KEY']
      if (apiKey === undefined || apiKey === '') {
        throw new EmbeddingProviderError(
          'OpenAI API key missing: pass apiKey or set OPENAI_API_KEY',
          { model }
        )
      }
      const out: Float32Array[] = []
      for (let start = 0; start < texts.length; start += batchSize) {
        const batch = texts.slice(start, start + batchSize)
        out.push(...(await embedBatch(batch, model, options.dimensions, apiKey, baseUrl, doFetch)))
      }
      return out
    },
  }
}

async function embedBatch(
  batch: readonly string[],
  model: string,
  dimensions: number | undefined,
  apiKey: string,
  baseUrl: string,
  doFetch: typeof fetch
): Promise<Float32Array[]> {
  const body: Record<string, unknown> = { model, input: batch }
  if (dimensions !== undefined) body['dimensions'] = dimensions

  let response: Response
  try {
    response = await doFetch(`${baseUrl}/v1/embeddings`, {
      method: 'POST',
      headers: {
        'content-type': 'application/json',
        authorization: `Bearer ${apiKey}`,
      },
      body: JSON.stringify(body),
    })
  } catch (error) {
    throw new EmbeddingProviderError('OpenAI embeddings request failed', { model }, error)
  }

  let payload: EmbeddingResponseShape
  try {
    payload = (await response.json()) as EmbeddingResponseShape
  } catch (error) {
    throw new EmbeddingProviderError(
      'OpenAI embeddings response was not valid JSON',
      { model, status: response.status },
      error
    )
  }

  if (!response.ok) {
    const message = payload.error?.message ?? `HTTP ${response.status}`
    throw new EmbeddingProviderError(`OpenAI embeddings request rejected: ${message}`, {
      model,
      status: response.status,
    })
  }

  const data = payload.data
  if (!Array.isArray(data) || data.length !== batch.length) {
    throw new EmbeddingProviderError('OpenAI embeddings response has unexpected shape', {
      model,
      expected: batch.length,
      received: Array.isArray(data) ? data.length : 'non-array',
    })
  }

  const ordered = new Array<Float32Array>(batch.length)
  for (let i = 0; i < data.length; i++) {
    const entry = data[i]
    if (entry === undefined || !Array.isArray(entry.embedding)) {
      throw new EmbeddingProviderError('OpenAI embeddings entry missing "embedding" array', {
        model,
        index: i,
      })
    }
    const index = entry.index ?? i
    if (index < 0 || index >= batch.length) {
      throw new EmbeddingProviderError('OpenAI embeddings entry has out-of-range index', {
        model,
        index,
      })
    }
    ordered[index] = Float32Array.from(entry.embedding)
  }
  for (let i = 0; i < ordered.length; i++) {
    if (ordered[i] === undefined) {
      throw new EmbeddingProviderError('OpenAI embeddings response missing entry', {
        model,
        index: i,
      })
    }
  }
  return ordered
}
