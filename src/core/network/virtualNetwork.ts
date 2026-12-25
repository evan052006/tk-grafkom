import { Mulberry32 } from '../math/prng';

/**
 * In-memory virtual network (Section 3.1). No sockets: packets are queued with
 * a deterministic arrival time
 *   t_arrive = max(t_prev_arrive, t_send + RTT/2 + U(-jitter, +jitter))
 * where U is drawn from a seeded Mulberry32 stream, so the jitter pattern is
 * identical across solver methods and replays. The max() clamp keeps delivery
 * in order. All times are in milliseconds.
 */

export interface LinkConfig {
  rttMs: number;
  jitterMs: number;
}

export interface Packet<T> {
  sendTimeMs: number;
  arriveTimeMs: number;
  payload: T;
}

/** One direction of one client's connection (uplink or downlink). */
export class DelayedChannel<T> {
  private readonly queue: Packet<T>[] = [];
  private readonly prng: Mulberry32;
  private prevArrive = -Infinity;
  private sentCount = 0;

  constructor(
    readonly config: LinkConfig,
    seed: number
  ) {
    this.prng = new Mulberry32(seed);
  }

  /** Schedules a packet; returns its arrival time. */
  send(sendTimeMs: number, payload: T): number {
    const oneWay = this.config.rttMs * 0.5;
    // Always draw, even with zero jitter, so the PRNG stream stays aligned.
    const jitter = this.prng.uniform(-this.config.jitterMs, this.config.jitterMs);
    const raw = sendTimeMs + Math.max(0, oneWay + jitter);
    const arrive = Math.max(this.prevArrive, raw);
    this.prevArrive = arrive;
    this.queue.push({ sendTimeMs, arriveTimeMs: arrive, payload });
    this.sentCount++;
    return arrive;
  }

  /** Removes and returns, in send order, every packet that has arrived by `nowMs`. */
  receive(nowMs: number): Packet<T>[] {
    let n = 0;
    while (n < this.queue.length && this.queue[n].arriveTimeMs <= nowMs) n++;
    return n === 0 ? [] : this.queue.splice(0, n);
  }

  get inFlight(): number {
    return this.queue.length;
  }

  get totalSent(): number {
    return this.sentCount;
  }
}

/** Derives independent, reproducible per-link seeds from one experiment seed. */
export function deriveSeed(baseSeed: number, clientId: number, direction: 'up' | 'down'): number {
  const salt = (clientId + 1) * 0x9e3779b1 + (direction === 'up' ? 0x85ebca6b : 0xc2b2ae35);
  return (Math.imul(baseSeed ^ salt, 0x27d4eb2d) ^ (baseSeed >>> 15)) >>> 0;
}

export interface ClientLink<Up, Down> {
  uplink: DelayedChannel<Up>;     // client -> server (inputs)
  downlink: DelayedChannel<Down>; // server -> client (snapshots)
}

/**
 * One scheduled packet, as seen by an optional observer. Only timing and
 * routing are reported (never the payload), so a tracer cannot influence the
 * simulation and the trace is identical across M1-M4 for the same inputs.
 */
export interface PacketTraceEvent {
  direction: 'up' | 'down';
  clientId: number;
  sendTimeMs: number;
  arriveTimeMs: number;
}

export type PacketTracer = (event: PacketTraceEvent) => void;

/** Per-client uplink/downlink queue pairs (Listing 1, IN-MEMORY VIRTUAL NETWORK SIMULATOR). */
export class VirtualNetwork<Up, Down> {
  readonly links: ClientLink<Up, Down>[];
  /** Optional read-only observer (Phase 4 jitter trace for deterministic replay). */
  tracer: PacketTracer | null = null;

  constructor(perClient: LinkConfig[], seed: number) {
    this.links = perClient.map((cfg, i) => ({
      uplink: new DelayedChannel<Up>(cfg, deriveSeed(seed, i, 'up')),
      downlink: new DelayedChannel<Down>(cfg, deriveSeed(seed, i, 'down')),
    }));
  }

  sendToServer(clientId: number, nowMs: number, payload: Up): number {
    const arrive = this.links[clientId].uplink.send(nowMs, payload);
    this.tracer?.({ direction: 'up', clientId, sendTimeMs: nowMs, arriveTimeMs: arrive });
    return arrive;
  }

  sendToClient(clientId: number, nowMs: number, payload: Down): number {
    const arrive = this.links[clientId].downlink.send(nowMs, payload);
    this.tracer?.({ direction: 'down', clientId, sendTimeMs: nowMs, arriveTimeMs: arrive });
    return arrive;
  }

  /**
   * All uplink packets that arrived by `nowMs`, merged across clients in
   * arrival order with a deterministic tie-break on client id (P1 before P2).
   */
  receiveAtServer(nowMs: number): { clientId: number; packet: Packet<Up> }[] {
    const all: { clientId: number; packet: Packet<Up> }[] = [];
    this.links.forEach((link, clientId) => {
      for (const packet of link.uplink.receive(nowMs)) all.push({ clientId, packet });
    });
    // Stable sort: equal arrival times keep client order, and per-client send order.
    all.sort((a, b) => a.packet.arriveTimeMs - b.packet.arriveTimeMs || a.clientId - b.clientId);
    return all;
  }

  receiveAtClient(clientId: number, nowMs: number): Packet<Down>[] {
    return this.links[clientId].downlink.receive(nowMs);
  }
}
