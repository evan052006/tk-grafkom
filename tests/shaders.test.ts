import { readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { dirname, resolve } from 'node:path';
import { describe, expect, test } from 'vitest';
import {
  DEFAULT_DOOR_CONFIG,
  evalCompositeDoorSdfWorld,
  worldToHingeLocal,
} from '../src/core/geometry/compositeDoorSdf';
import { evalImplicitSvsdf } from '../src/core/solvers/implicitSvsdf';
import { vec3 } from '../src/core/math/vec3';

const THIS_DIR = dirname(fileURLToPath(import.meta.url));
const SHADER_DIR = resolve(THIS_DIR, '../src/render/shaders');
const svsdfSource = readFileSync(resolve(SHADER_DIR, 'svsdfRaymarch.frag'), 'utf8');
const isolineSource = readFileSync(resolve(SHADER_DIR, 'sdfIsoline.frag'), 'utf8');

function extractFunctionBody(src: string, fnHeader: string): string {
  const start = src.indexOf(fnHeader);
  if (start < 0) return '';
  const open = src.indexOf('{', start);
  let depth = 0;
  for (let i = open; i < src.length; i++) {
    if (src[i] === '{') depth++;
    else if (src[i] === '}') {
      depth--;
      if (depth === 0) return src.slice(start, i + 1);
    }
  }
  return '';
}

describe('Custom WebGL2 GLSL shaders (Commit 1)', () => {
  test('GLSL ES 3.00 contracts: no manual #version, explicit fragColor output, no Three.js built-in collisions', () => {
    for (const src of [svsdfSource, isolineSource]) {
      // THREE.ShaderMaterial({ glslVersion: THREE.GLSL3 }) prepends #version 300 es automatically
      expect(src).not.toMatch(/^\s*#version\b/m);
      expect(src).toMatch(/layout\s*\(\s*location\s*=\s*0\s*\)\s*out\s+vec4\s+fragColor\s*;/);
      expect(src).toMatch(/in\s+vec3\s+vWorldPos\s*;/);
      expect(src).not.toMatch(/\bgl_FragColor\b/);
      // Must not redeclare Three.js ShaderMaterial built-in uniforms
      expect(src).not.toMatch(/uniform\s+\w+\s+(cameraPosition|viewMatrix|isOrthographic)\s*;/);
    }
  });

  test('uniform control-flow safety: no fwidth() after discard in either shader', () => {
    // svsdfRaymarch.frag avoids fwidth() completely (analytic contour bands)
    expect(svsdfSource).not.toMatch(/\bfwidth\s*\(/);

    // sdfIsoline.frag evaluates fwidth() strictly before the first `discard;`
    const firstDiscard = isolineSource.indexOf('discard;');
    const lastFwidth = isolineSource.lastIndexOf('fwidth(');
    expect(firstDiscard).toBeGreaterThan(-1);
    expect(lastFwidth).toBeGreaterThan(-1);
    expect(lastFwidth).toBeLessThan(firstDiscard);
  });

  test('svsdfRaymarch.frag declares all uniforms, 96-step tracing, safe normal/slab math and guarded atan', () => {
    const requiredUniforms = [
      'uThetaMin',
      'uThetaMax',
      'uHingePos',
      'uDoorHalfExtents',
      'uCornerRadius',
      'uSmoothMinK',
      'uHandleLength',
      'uHandleRadius',
      'uHandlePosXRatio',
      'uHandlePosY',
      'uHandleOffsetZ',
      'uHingeRadius',
      'uBoxMin',
      'uBoxMax',
      'uIsOrtho',
      'uCamForward',
      'uOpacity',
      'uShowHeatmap',
      'uHasContact',
      'uContactPos',
      'uPenetrationDepth',
      'uPlayerPos0',
      'uPlayerPos1',
      'uTime',
    ];
    for (const u of requiredUniforms) {
      expect(svsdfSource).toMatch(new RegExp(`uniform\\s+\\w+\\s+${u}\\s*;`));
    }
    expect(svsdfSource).toContain('MAX_STEPS  = 96');
    expect(svsdfSource).toContain('EPS_STATIC = 1e-6');
    expect(svsdfSource).toContain('evalImplicitSvsdf');
    expect(svsdfSource).toContain('intersectAABB');
    // Guarded normal & half-vector normalization (no NaN on zero vector)
    expect(svsdfSource).toMatch(/gLen\s*>\s*1e-6\s*\?\s*g\s*\/\s*gLen\s*:\s*fallbackN/);
    expect(svsdfSource).toMatch(/hLen\s*>\s*1e-5\s*\?\s*hSum\s*\/\s*hLen\s*:\s*N/);
    // Guards atan(0, 0) undefined behavior in GLSL ES 3.00
    expect(svsdfSource).toMatch(/rCyl\s*>\s*1e-6\s*\?\s*atan\(-relXZ\.y,\s*relXZ\.x\)/);
  });

  test('sdfIsoline.frag declares all uniforms, key isoline levels, cell-centered gradient ticks and EPS_STATIC parity', () => {
    const requiredUniforms = [
      'uTheta',
      'uThetaMin',
      'uThetaMax',
      'uUseSwept',
      'uSliceY',
      'uHingePos',
      'uDoorHalfExtents',
      'uCornerRadius',
      'uSmoothMinK',
      'uHandleLength',
      'uHandleRadius',
      'uHandlePosXRatio',
      'uHandlePosY',
      'uHandleOffsetZ',
      'uHingeRadius',
      'uOpacity',
      'uShowGradientField',
      'uHasContact',
      'uContactPos',
      'uPenetrationDepth',
    ];
    for (const u of requiredUniforms) {
      expect(isolineSource).toMatch(new RegExp(`uniform\\s+\\w+\\s+${u}\\s*;`));
    }
    expect(isolineSource).toContain('EPS_STATIC = 1e-6');
    expect(isolineSource).toContain('isoLine(d, fwD, 0.10');
    expect(isolineSource).toContain('isoLine(d, fwD, 0.20');
    expect(isolineSource).toContain('isoLine(d, fwD, 0.35');
    expect(isolineSource).toContain('gradientTick(');
    expect(isolineSource).toMatch(/rCyl\s*>\s*1e-6\s*\?\s*atan\(-relXZ\.y,\s*relXZ\.x\)/);
  });

  test('GLSL worldToHingeLocal exact formula and SDF core stay identical across both shaders and match CPU Ry(-theta)', () => {
    // Assert exact Ry(-theta) sign expressions exist verbatim in both shader files
    const expectedLine = 'return vec3(c * rel.x - s * rel.z, rel.y, s * rel.x + c * rel.z);';
    expect(svsdfSource).toContain(expectedLine);
    expect(isolineSource).toContain(expectedLine);

    // Ensure shared core SDF/SVSDF functions stay in sync between both shaders
    for (const fn of [
      'float sdRoundedBox(',
      'float sdCapsule(',
      'float sminPoly(',
      'vec3 worldToHingeLocal(',
      'float evalConservativeSweptSdf(',
    ]) {
      const a = extractFunctionBody(svsdfSource, fn).replace(/\s+/g, ' ');
      const b = extractFunctionBody(isolineSource, fn).replace(/\s+/g, ' ');
      expect(a.length).toBeGreaterThan(20);
      expect(a).toBe(b);
    }

    // Numerically verify the exact formula from `expectedLine` matches CPU worldToHingeLocal
    const angles = [-Math.PI / 2, -Math.PI / 3, 0, Math.PI / 4, Math.PI / 2];
    const points = [
      vec3(0.0, 1.02, 0.0),
      vec3(0.38, 1.02, 0.07),
      vec3(-0.5, 0.5, -0.8),
      vec3(0.5, 2.0, 0.4),
    ];
    for (const theta of angles) {
      const c = Math.cos(theta);
      const s = Math.sin(theta);
      for (const p of points) {
        const relX = p.x - DEFAULT_DOOR_CONFIG.hingePos.x;
        const relY = p.y - DEFAULT_DOOR_CONFIG.hingePos.y;
        const relZ = p.z - DEFAULT_DOOR_CONFIG.hingePos.z;
        const cpu = worldToHingeLocal(p, theta);
        expect(c * relX - s * relZ).toBeCloseTo(cpu.x, 12);
        expect(relY).toBeCloseTo(cpu.y, 12);
        expect(s * relX + c * relZ).toBeCloseTo(cpu.z, 12);
      }
    }
  });

  test('CPU reference SDF & SVSDF are negative inside door leaf and swept arc at handle slice Y=1.02', () => {
    const leafCenter = vec3(0.0, DEFAULT_DOOR_CONFIG.handlePosY, 0.0);
    expect(evalCompositeDoorSdfWorld(leafCenter, 0)).toBeLessThan(0);

    const sweptInterior = vec3(
      -0.5 + 0.5 * Math.SQRT1_2,
      DEFAULT_DOOR_CONFIG.handlePosY,
      -0.5 * Math.SQRT1_2
    );
    expect(evalImplicitSvsdf(sweptInterior, 0, Math.PI / 2).sdf).toBeLessThan(0);
  });
});
