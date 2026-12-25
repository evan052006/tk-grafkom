import { describe, expect, test } from 'vitest';
import { DelayedChannel, VirtualNetwork, deriveSeed } from '../src/core/network/virtualNetwork';

describe('Virtual network delayed queues (Eq. 4)', () => {
  test('zero jitter delivers after exactly RTT/2, and RTT = 0 delivers instantly', () => {
    const ch = new DelayedChannel<number>({ rttMs: 150, jitterMs: 0 }, 1);
    expect(ch.send(100, 1)).toBe(175);
    expect(ch.receive(174.999)).toEqual([]);
    expect(ch.receive(175).map((p) => p.payload)).toEqual([1]);

    const lan = new DelayedChannel<string>({ rttMs: 0, jitterMs: 0 }, 1);
    lan.send(50, 'a');
    expect(lan.receive(50).map((p) => p.payload)).toEqual(['a']);
  });

  test('jitter stays inside U(-j, +j) and the max() clamp keeps delivery in order', () => {
    const rtt = 100;
    const jitter = 40;
    const ch = new DelayedChannel<number>({ rttMs: rtt, jitterMs: jitter }, 421337);
    let prev = -Infinity;
    let reordersPrevented = 0;
    for (let i = 0; i < 2000; i++) {
      const send = i * (1000 / 60);
      const arrive = ch.send(send, i);
      expect(arrive).toBeGreaterThanOrEqual(prev);
      if (arrive === prev) reordersPrevented++;
      // Never earlier than the jittered lower bound, never later than the upper bound
      // unless it was held back behind an earlier packet.
      expect(arrive).toBeGreaterThanOrEqual(send + rtt / 2 - jitter);
      expect(arrive).toBeLessThanOrEqual(Math.max(prev, send + rtt / 2 + jitter));
      prev = arrive;
    }
    expect(reordersPrevented).toBeGreaterThan(0); // 16.7 ms spacing < 80 ms jitter span
    const delivered = ch.receive(Infinity).map((p) => p.payload);
    expect(delivered).toEqual(Array.from({ length: 2000 }, (_, i) => i));
  });

  test('the same seed reproduces the jitter pattern 100%; different seeds differ', () => {
    const arrivals = (seed: number) => {
      const ch = new DelayedChannel<null>({ rttMs: 150, jitterMs: 15 }, seed);
      return Array.from({ length: 300 }, (_, i) => ch.send(i * 16, null));
    };
    expect(arrivals(7)).toEqual(arrivals(7));
    expect(arrivals(7)).not.toEqual(arrivals(8));
  });

  test('per-client uplink/downlink streams are independent but reproducible', () => {
    const seeds = [0, 1].flatMap((c) => [deriveSeed(421337, c, 'up'), deriveSeed(421337, c, 'down')]);
    expect(new Set(seeds).size).toBe(4);
    expect(deriveSeed(421337, 1, 'up')).toBe(seeds[2]);
  });

  test('server receives in t_arrive order with a deterministic P1-before-P2 tie-break', () => {
    const net = new VirtualNetwork<string, string>(
      [
        { rttMs: 40, jitterMs: 0 },
        { rttMs: 20, jitterMs: 0 },
      ],
      1
    );
    net.sendToServer(0, 0, 'p1-a');  // arrives 20
    net.sendToServer(1, 0, 'p2-a');  // arrives 10
    net.sendToServer(1, 10, 'p2-b'); // arrives 20 (tie with p1-a)
    net.sendToServer(0, 5, 'p1-b');  // arrives 25

    expect(net.receiveAtServer(19).map((r) => r.packet.payload)).toEqual(['p2-a']);
    expect(net.receiveAtServer(30).map((r) => r.packet.payload)).toEqual(['p1-a', 'p2-b', 'p1-b']);
    expect(net.receiveAtServer(100)).toEqual([]);
  });
});
