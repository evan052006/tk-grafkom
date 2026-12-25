import * as THREE from 'three';
import { describe, expect, test } from 'vitest';
import {
  ClientVisualSmoother,
  DEFAULT_VISUAL_SMOOTH_ALPHA,
  applyOrbitToCamera,
  computeViewportRects,
  createDefaultOrbitState,
  stepExponentialSmooth,
} from '../src/render/splitScreenRenderer';
import { vec3 } from '../src/core/math/vec3';

describe('SplitScreenRenderer layout, smoothing & orbit camera math (Commit 4)', () => {
  test('split_40_40_20 partitions arbitrary canvas widths exactly with zero gaps or overlaps', () => {
    for (const [w, h] of [
      [1280, 720],
      [1920, 1080],
      [1366, 768],
      [1001, 603],
    ]) {
      const rects = computeViewportRects(w, h, 'split_40_40_20');
      expect(rects.map((r) => r.id)).toEqual(['p1', 'p2', 'server']);

      const [r1, r2, r3] = rects;
      expect(r1.x).toBe(0);
      expect(r2.x).toBe(r1.width);
      expect(r3.x).toBe(r1.width + r2.width);
      expect(r1.width + r2.width + r3.width).toBe(w);

      // Ratios match 40% / 40% / 20%
      expect(r1.width / w).toBeCloseTo(0.4, 2);
      expect(r2.width / w).toBeCloseTo(0.4, 2);
      expect(r3.width / w).toBeCloseTo(0.2, 2);

      for (const r of rects) {
        expect(r.y).toBe(0);
        expect(r.height).toBe(h);
        expect(r.cssTop).toBe(0);
      }
    }
  });

  test('split_bottom_server places P1/P2 on top (WebGL y > 0, cssTop = 0) and Server on bottom (WebGL y = 0)', () => {
    const rects = computeViewportRects(1280, 720, 'split_bottom_server');
    const [p1, p2, srv] = rects;

    expect(srv.x).toBe(0);
    expect(srv.y).toBe(0);
    expect(srv.width).toBe(1280);
    expect(srv.cssTop).toBe(p1.height);
    expect(p1.height + srv.height).toBe(720);

    // WebGL bottom-left Y origin puts top viewports at y = srv.height
    expect(p1.y).toBe(srv.height);
    expect(p2.y).toBe(srv.height);
    expect(p1.cssTop).toBe(0);
    expect(p2.cssTop).toBe(0);
    expect(p1.width + p2.width).toBe(1280);
  });

  test('server_showcase returns a single full-canvas Server Truth viewport', () => {
    const rects = computeViewportRects(1440, 900, 'server_showcase');
    expect(rects).toHaveLength(1);
    expect(rects[0]).toMatchObject({
      id: 'server',
      x: 0,
      y: 0,
      width: 1440,
      height: 900,
      cssTop: 0,
    });
  });

  test('stepExponentialSmooth & ClientVisualSmoother: hard-snap is exact; alpha=0.25 converges smoothly', () => {
    const target = vec3(1.0, 0, -0.5);
    const snap = stepExponentialSmooth(vec3(0, 0, 0), target, DEFAULT_VISUAL_SMOOTH_ALPHA, false);
    expect(snap).toEqual(target);

    const step1 = stepExponentialSmooth(vec3(0, 0, 0), target, DEFAULT_VISUAL_SMOOTH_ALPHA, true);
    expect(step1.x).toBeCloseTo(0.25, 12);
    expect(step1.z).toBeCloseTo(-0.125, 12);

    const smoother = new ClientVisualSmoother();
    // First update snaps immediately regardless of smoothing flag
    const first = smoother.update(0, vec3(0, 0, 0), true);
    expect(first).toEqual(vec3(0, 0, 0));

    let cur = first;
    for (let i = 0; i < 40; i++) {
      cur = smoother.update(0, target, true);
    }
    expect(cur.x).toBeCloseTo(target.x, 4);
    expect(cur.z).toBeCloseTo(target.z, 4);

    // Reset snaps cleanly to new start position
    smoother.reset();
    const afterReset = smoother.update(0, vec3(-3, 0, 2), true);
    expect(afterReset).toEqual(vec3(-3, 0, 2));
  });

  test('applyOrbitToCamera places camera at exact spherical radius looking at target', () => {
    const orbit = createDefaultOrbitState();
    const cam = new THREE.PerspectiveCamera(48, 16 / 9, 0.1, 60);
    applyOrbitToCamera(orbit, cam);

    const dist = cam.position.distanceTo(
      new THREE.Vector3(orbit.target.x, orbit.target.y, orbit.target.z)
    );
    expect(dist).toBeCloseTo(orbit.radius, 6);

    const dir = new THREE.Vector3();
    cam.getWorldDirection(dir);
    const toTarget = new THREE.Vector3(
      orbit.target.x - cam.position.x,
      orbit.target.y - cam.position.y,
      orbit.target.z - cam.position.z
    ).normalize();
    expect(dir.dot(toTarget)).toBeCloseTo(1, 6);
  });

  test('computeViewportRects safely falls back on tiny containers (w <= 2 or h <= 1) without overflow', () => {
    for (const [w, h, mode] of [
      [1, 1, 'split_40_40_20'],
      [2, 100, 'split_40_40_20'],
      [100, 1, 'split_bottom_server'],
      [2, 2, 'split_bottom_server'],
    ] as const) {
      const rects = computeViewportRects(w, h, mode);
      expect(rects).toHaveLength(1);
      expect(rects[0].x + rects[0].width).toBeLessThanOrEqual(w);
      expect(rects[0].y + rects[0].height).toBeLessThanOrEqual(h);
    }
  });

  test('ClientVisualSmoother keeps P1 and P2 independent and clamps alpha cleanly', () => {
    const smoother = new ClientVisualSmoother();
    smoother.update(0, vec3(0, 0, 0), true);
    smoother.update(1, vec3(2, 0, 2), true);

    const p0Next = smoother.update(0, vec3(1, 0, 0), true, 0.25);
    const p1Next = smoother.update(1, vec3(2, 0, 2), true, 0.25);
    expect(p0Next.x).toBeCloseTo(0.25, 12);
    expect(p1Next.x).toBeCloseTo(2.0, 12);

    // Alpha > 1 clamps to immediate snap
    const clamped = stepExponentialSmooth(vec3(0, 0, 0), vec3(4, 0, -2), 5.0, true);
    expect(clamped).toEqual(vec3(4, 0, -2));
  });
});
