import { describe, expect, it } from 'vitest'

import { EmbeddingProviderError } from '../../src/core/errors.js'
import {
  createOpenAIEmbeddingProvider,
  DEFAULT_OPENAI_DIM,
  DEFAULT_OPENAI_MODEL,
} from '../../src/adapters/embeddings-openai.js'

/** Deterministic fake fetch — the suite never touches the network. */
function fakeFetch(
  handler: (url: string, init: RequestInit | undefined) => Response | Promise<Response>
): typeof fetch {
  return ((input: Parameters<typeof fetch>[0], init?: RequestInit) => {
    const url = String(input)
    return Promise.resolve(handler(url, init))
  }) as typeof fetch
}

function embeddingsResponse(data: Array<{ embedding: number[]; index: number }>): Response {
  return new Response(JSON.stringify({ data }), { status: 200 })
}

describe('createOpenAIEmbeddingProvider (offline, injected fetch)', () => {
  it('defaults to text-embedding-3-small @ 1536 dims', () => {
    const provider = createOpenAIEmbeddingProvider({
      apiKey: 'k',
      fetchImpl: fakeFetch(() => new Response()),
    })
    expect(provider.id).toBe(`openai:${DEFAULT_OPENAI_MODEL}`)
    expect(provider.dim).toBe(DEFAULT_OPENAI_DIM)
  })

  it('encodes requested dimensions in the model id', () => {
    const provider = createOpenAIEmbeddingProvider({ apiKey: 'k', dimensions: 256 })
    expect(provider.id).toBe('openai:text-embedding-3-small:256')
    expect(provider.dim).toBe(256)
  })

  it('POSTs batches with the right shape and returns ordered vectors', async () => {
    const calls: Array<{ url: string; body: Record<string, unknown>; auth: string | null }> = []
    const provider = createOpenAIEmbeddingProvider({
      apiKey: 'secret-key',
      fetchImpl: fakeFetch((url, init) => {
        calls.push({
          url,
          body: JSON.parse(String(init?.body)) as Record<string, unknown>,
          auth: init?.headers
            ? String((init.headers as Record<string, string>)['authorization'])
            : null,
        })
        return embeddingsResponse([
          { embedding: [0.1, 0.2], index: 1 },
          { embedding: [0.3, 0.4], index: 0 },
        ])
      }),
      dim: 2,
    })
    const vectors = await provider.embed(['first', 'second'])
    expect(vectors.length).toBe(2)
    // Vectors are Float32Array (documented storage format): compare with
    // tolerance instead of exact float64 equality. Ordering by API index is
    // the point of this test.
    const first = Array.from(vectors[0] ?? [])
    const second = Array.from(vectors[1] ?? [])
    expect(first.length).toBe(2)
    expect(second.length).toBe(2)
    expect(first[0]).toBeCloseTo(0.3, 6)
    expect(first[1]).toBeCloseTo(0.4, 6)
    expect(second[0]).toBeCloseTo(0.1, 6)
    expect(second[1]).toBeCloseTo(0.2, 6)
    expect(calls.length).toBe(1)
    expect(calls[0]?.url).toBe('https://api.openai.com/v1/embeddings')
    expect(calls[0]?.auth).toBe('Bearer secret-key')
    expect(calls[0]?.body['model']).toBe(DEFAULT_OPENAI_MODEL)
    expect(calls[0]?.body['input']).toEqual(['first', 'second'])
  })

  it('splits large inputs into batches', async () => {
    const batchSizes: number[] = []
    const provider = createOpenAIEmbeddingProvider({
      apiKey: 'k',
      batchSize: 2,
      dim: 2,
      fetchImpl: fakeFetch((_url, init) => {
        const body = JSON.parse(String(init?.body)) as { input: string[] }
        batchSizes.push(body.input.length)
        return embeddingsResponse(body.input.map((_, index) => ({ embedding: [1, 0], index })))
      }),
    })
    const vectors = await provider.embed(['a', 'b', 'c', 'd', 'e'])
    expect(batchSizes).toEqual([2, 2, 1])
    expect(vectors.length).toBe(5)
  })

  it('reads the API key from the environment when not configured', async () => {
    const previous = process.env['OPENAI_API_KEY']
    process.env['OPENAI_API_KEY'] = 'env-key'
    try {
      const provider = createOpenAIEmbeddingProvider({
        fetchImpl: fakeFetch(() => embeddingsResponse([{ embedding: [1], index: 0 }])),
        dim: 1,
      })
      const vectors = await provider.embed(['x'])
      expect(vectors.length).toBe(1)
    } finally {
      if (previous === undefined) delete process.env['OPENAI_API_KEY']
      else process.env['OPENAI_API_KEY'] = previous
    }
  })

  it('throws EmbeddingProviderError when no API key is available', async () => {
    const previous = process.env['OPENAI_API_KEY']
    delete process.env['OPENAI_API_KEY']
    try {
      const provider = createOpenAIEmbeddingProvider({
        fetchImpl: fakeFetch(() => new Response()),
      })
      await expect(provider.embed(['x'])).rejects.toMatchObject({
        code: 'EMBEDDING_PROVIDER',
      })
    } finally {
      if (previous !== undefined) process.env['OPENAI_API_KEY'] = previous
    }
  })

  it('surfaces HTTP errors without leaking the API key', async () => {
    const provider = createOpenAIEmbeddingProvider({
      apiKey: 'super-secret',
      fetchImpl: fakeFetch(
        () =>
          new Response(JSON.stringify({ error: { message: 'insufficient quota' } }), {
            status: 429,
          })
      ),
    })
    try {
      await provider.embed(['x'])
      expect.unreachable('should have thrown')
    } catch (error) {
      const e = error as EmbeddingProviderError
      expect(e).toBeInstanceOf(EmbeddingProviderError)
      expect(e.message).toContain('insufficient quota')
      expect(e.message).not.toContain('super-secret')
      expect(e.context['status']).toBe(429)
    }
  })

  it('wraps network failures', async () => {
    const provider = createOpenAIEmbeddingProvider({
      apiKey: 'k',
      fetchImpl: fakeFetch(() => {
        throw new TypeError('fetch failed')
      }),
    })
    await expect(provider.embed(['x'])).rejects.toMatchObject({ code: 'EMBEDDING_PROVIDER' })
  })

  it('rejects malformed response shapes', async () => {
    const cases: Array<Record<string, unknown>> = [
      { data: [{ embedding: [1], index: 5 }] }, // index out of range
      { data: [{ index: 0 }] }, // missing embedding
      { data: [] }, // wrong count
      { nope: true }, // not an array
    ]
    for (const payload of cases) {
      const provider = createOpenAIEmbeddingProvider({
        apiKey: 'k',
        dim: 1,
        fetchImpl: fakeFetch(() => new Response(JSON.stringify(payload), { status: 200 })),
      })
      await expect(provider.embed(['only'])).rejects.toBeInstanceOf(EmbeddingProviderError)
    }
  })

  it('supports a custom base URL', async () => {
    const urls: string[] = []
    const provider = createOpenAIEmbeddingProvider({
      apiKey: 'k',
      baseUrl: 'https://gateway.example.com',
      dim: 1,
      fetchImpl: fakeFetch((url) => {
        urls.push(url)
        return embeddingsResponse([{ embedding: [1], index: 0 }])
      }),
    })
    await provider.embed(['x'])
    expect(urls).toEqual(['https://gateway.example.com/v1/embeddings'])
  })

  it('returns [] for empty input without calling fetch', async () => {
    let called = 0
    const provider = createOpenAIEmbeddingProvider({
      apiKey: 'k',
      fetchImpl: fakeFetch(() => {
        called++
        return new Response()
      }),
    })
    expect(await provider.embed([])).toEqual([])
    expect(called).toBe(0)
  })
})
