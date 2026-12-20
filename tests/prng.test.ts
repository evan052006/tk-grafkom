import { describe, expect, test } from 'vitest';
import { Mulberry32 } from '../src/core/math/prng';

describe('Mulberry32 PRNG', () => {
  test('is 100% deterministic for the same seed', () => {
    const rngA = new Mulberry32(421337);
    const rngB = new Mulberry32(421337);

    const seqA = Array.from({ length: 100 }, () => rngA.next());
    const seqB = Array.from({ length: 100 }, () => rngB.next());

    expect(seqA).toEqual(seqB);
  });

  test('produces distinct sequences for different seeds', () => {
    const rngA = new Mulberry32(421337);
    const rngB = new Mulberry32(421338);

    const seqA = Array.from({ length: 20 }, () => rngA.next());
    const seqB = Array.from({ length: 20 }, () => rngB.next());

    expect(seqA).not.toEqual(seqB);
  });

  test('next() stays in [0, 1) and uniform() stays in [min, max) with expected mean', () => {
    const rng = new Mulberry32(421337);
    const N = 10_000;
    let sum = 0;

    for (let i = 0; i < N; i++) {
      const u = rng.next();
      expect(u).toBeGreaterThanOrEqual(0);
      expect(u).toBeLessThan(1);

      // Mirrors virtual network jitter U(-20, +20)
      const jitter = rng.uniform(-20, 20);
      expect(jitter).toBeGreaterThanOrEqual(-20);
      expect(jitter).toBeLessThan(20);
      sum += jitter;
    }

    // Mean of U(-20, 20) should be near 0 (catches 2^31 vs 2^32 divisor bugs)
    expect(Math.abs(sum / N)).toBeLessThan(1.0);
  });

  test('handles edge-case seeds (0 and negative) without NaN or zero-lock', () => {
    for (const seed of [0, -1, 0xffffffff]) {
      const rng = new Mulberry32(seed);
      const values = Array.from({ length: 10 }, () => rng.next());

      expect(values.every((v) => Number.isFinite(v) && v >= 0 && v < 1)).toBe(true);
      expect(new Set(values).size).toBeGreaterThan(1);
    }
  });
});
