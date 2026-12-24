import { describe, expect, it } from 'vitest'
import { reciprocalRankFusion } from '../../src/index.js'
import type { ScoredDoc } from '../../src/index.js'

const hit = (docId: string, score: number): ScoredDoc => ({ docId, score })

describe('reciprocalRankFusion — hand-computed cases', () => {
  it('fuses two small lists exactly as the formula predicts', () => {
    const listA = [hit('a', 9), hit('b', 5), hit('c', 1)]
    const listB = [hit('b', 0.9), hit('d', 0.4)]
    const fused = reciprocalRankFusion([listA, listB])

    // k = 60, equal weights: score = 1/61 + 1/62 style sums.
    expect(fused.map((doc) => doc.docId)).toEqual(['b', 'a', 'd', 'c'])
    expect(fused.find((doc) => doc.docId === 'b')?.score).toBeCloseTo(1 / 61 + 1 / 62, 12)
    expect(fused.find((doc) => doc.docId === 'a')?.score).toBeCloseTo(1 / 61, 12)
    expect(fused.find((doc) => doc.docId === 'd')?.score).toBeCloseTo(1 / 62, 12)
    expect(fused.find((doc) => doc.docId === 'c')?.score).toBeCloseTo(1 / 63, 12)
  })

  it('rewards consensus: a document found by both lists wins', () => {
    const fused = reciprocalRankFusion([
      [hit('shared', 1), hit('onlyA', 1)],
      [hit('onlyB', 1), hit('shared', 1)],
    ])
    // shared = 1/61 + 1/62, onlyA = 1/62, onlyB = 1/61.
    expect(fused[0]?.docId).toBe('shared')
    expect(fused).toHaveLength(3)
  })

  it('sums contributions when a document appears in every list', () => {
    const fused = reciprocalRankFusion([
      [hit('x', 1), hit('y', 1)],
      [hit('x', 1), hit('z', 1)],
    ])
    expect(fused[0]?.docId).toBe('x')
    expect(fused[0]?.score).toBeCloseTo(1 / 61 + 1 / 61, 12)
    expect(fused.find((doc) => doc.docId === 'y')?.score).toBeCloseTo(1 / 62, 12)
    expect(fused.find((doc) => doc.docId === 'z')?.score).toBeCloseTo(1 / 62, 12)
  })

  it('breaks ties deterministically by docId', () => {
    const fused = reciprocalRankFusion([[hit('y', 1)], [hit('x', 1)]])
    expect(fused.map((doc) => doc.docId)).toEqual(['x', 'y'])
    expect(fused[0]?.score).toBeCloseTo(fused[1]?.score ?? 0, 12)
  })
})

describe('reciprocalRankFusion — weights and k', () => {
  it('default weights treat every list equally', () => {
    const fused = reciprocalRankFusion([[hit('a', 1)], [hit('b', 1)]])
    expect(fused[0]?.docId).toBe('a') // tie broken by id
    expect(fused[1]?.score).toBeCloseTo(fused[0]?.score ?? 0, 12)
  })

  it('weights shift the winner', () => {
    const lists = [[hit('a', 5)], [hit('b', 5), hit('c', 5)]]
    // Equal weights: a = 1/61 ≈ 0.01639 beats b = 1/62 ≈ 0.01613.
    expect(reciprocalRankFusion(lists)[0]?.docId).toBe('a')
    // Weighting the second list by 3 flips the winner: b = 3/62 ≈ 0.04839.
    expect(reciprocalRankFusion(lists, { weights: [1, 3] })[0]?.docId).toBe('b')
  })

  it('a zero weight ignores that list entirely', () => {
    const lists = [[hit('a', 5), hit('b', 5)], [hit('c', 5)]]
    const fused = reciprocalRankFusion(lists, { weights: [0, 1] })
    expect(fused.map((doc) => doc.docId)).toEqual(['c', 'a', 'b'])
  })

  it('a small k amplifies rank differences; a large k flattens them', () => {
    const list = [hit('a', 1), hit('b', 1)]
    const sharp = reciprocalRankFusion([list], { k: 1 })
    const flat = reciprocalRankFusion([list], { k: 1000 })
    const sharpRatio = (sharp[0]?.score ?? 0) / (sharp[1]?.score ?? 1)
    const flatRatio = (flat[0]?.score ?? 0) / (flat[1]?.score ?? 1)
    // k = 1:  (1/2) / (1/3) = 1.5; k = 1000: (1/1001) / (1/1002) ≈ 1.001.
    expect(sharpRatio).toBeCloseTo(1.5, 9)
    expect(flatRatio).toBeGreaterThan(1)
    expect(flatRatio).toBeLessThan(1.01)
  })

  it('k = 0 is allowed and reduces contributions to 1/rank', () => {
    const fused = reciprocalRankFusion([[hit('a', 1), hit('b', 1)]], { k: 0 })
    expect(fused[0]?.score).toBeCloseTo(1, 12)
    expect(fused[1]?.score).toBeCloseTo(1 / 2, 12)
  })

  it('rejects a negative or non-finite k', () => {
    expect(() => reciprocalRankFusion([], { k: -1 })).toThrow(RangeError)
    expect(() => reciprocalRankFusion([], { k: Number.NaN })).toThrow(RangeError)
  })

  it('rejects weights whose length does not match the list count', () => {
    expect(() => reciprocalRankFusion([[hit('a', 1)]], { weights: [1, 2] })).toThrow(RangeError)
  })

  it('rejects negative or non-finite weights', () => {
    expect(() => reciprocalRankFusion([[hit('a', 1)]], { weights: [-1] })).toThrow(RangeError)
    expect(() => reciprocalRankFusion([[hit('a', 1)]], { weights: [Number.NaN] })).toThrow(
      RangeError
    )
  })
})

describe('reciprocalRankFusion — degenerate inputs', () => {
  it('returns an empty array for no lists', () => {
    expect(reciprocalRankFusion([])).toEqual([])
  })

  it('returns an empty array when every list is empty', () => {
    expect(reciprocalRankFusion([[], []])).toEqual([])
  })

  it('passes a single list through with rank-based scores', () => {
    const fused = reciprocalRankFusion([[hit('a', 100), hit('b', 50)]])
    expect(fused.map((doc) => doc.docId)).toEqual(['a', 'b'])
    expect(fused[0]?.score).toBeCloseTo(1 / 61, 12)
    expect(fused[1]?.score).toBeCloseTo(1 / 62, 12)
  })

  it('keeps every distinct document exactly once', () => {
    const fused = reciprocalRankFusion([
      [hit('a', 1), hit('b', 1), hit('c', 1)],
      [hit('b', 1), hit('c', 1)],
      [hit('c', 1)],
    ])
    expect(fused).toHaveLength(3)
    expect(fused[0]?.docId).toBe('c') // c: 1/61 + 1/62 + 1/61 — strongest consensus
  })
})
