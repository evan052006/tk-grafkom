import { describe, expect, test } from 'vitest';
import {
  CsvExportError,
  CsvStream,
  formatCsvCell,
  parseCsv,
  toCsv,
} from '../src/core/telemetry/csvExporter';
import {
  QUICK_TIMING,
  buildRunMatrix,
  executeRun,
  summaryRow,
  tickLogRows,
} from '../scripts/bench/benchmark';

describe('CSV exporter (no NaN)', () => {
  test('formats numbers, booleans and quoted strings', () => {
    expect(formatCsvCell(3)).toBe('3');
    expect(formatCsvCell(0.1 + 0.2)).toBe('0.3');
    expect(formatCsvCell(-0)).toBe('0');
    expect(formatCsvCell(true)).toBe('1');
    expect(formatCsvCell('a,"b"')).toBe('"a,""b"""');
  });

  test.each([NaN, Infinity, -Infinity, undefined])('rejects %s', (bad) => {
    expect(() => toCsv([{ x: bad as number }])).toThrow(CsvExportError);
  });

  test('CsvStream writes the header once and enforces the column set; parseCsv round-trips', () => {
    const s = new CsvStream();
    const text = s.push([{ a: 1, b: 'x' }]) + s.push([{ a: 2.5, b: 'y,z' }]) + s.push([]);
    expect(text.split('\n')[0]).toBe('a,b');
    expect(parseCsv(text)).toEqual([
      { a: '1', b: 'x' },
      { a: '2.5', b: 'y,z' },
    ]);
    expect(() => s.push([{ a: 1, b: 'x', c: 3 }])).toThrow(/unexpected column/);
  });
});

describe('Batch matrix (Section 5.4)', () => {
  const all = buildRunMatrix();

  test('4 methods x 4 ticks x 4 networks x 5 scenarios + S6 16 = 336 runs, plus variants, rho ablation, RQ1 stress', () => {
    const count = (g: string) => all.filter((r) => r.group === g).length;
    expect(count('core')).toBe(320);
    expect(count('s6')).toBe(16);
    expect(count('core') + count('s6')).toBe(336);
    expect(count('variant')).toBe(20);
    expect(count('ablation_rho')).toBe(12);
    expect(count('rq1_stress')).toBe(16);
    expect(count('s6_mesh5k')).toBe(4);
    const stress = all.filter((r) => r.group === 'rq1_stress');
    expect(new Set(stress.map((r) => r.tickRateHz))).toEqual(new Set([60, 30, 20, 10]));
    expect(stress.every((r) => r.doorOmegaDeg === 360 && r.scenario === 'S1')).toBe(true);
    expect(new Set(all.map((r) => r.runId)).size).toBe(all.length);
  });

  test('core cells cover every method/tick/network/scenario combination exactly once', () => {
    const core = all.filter((r) => r.group === 'core');
    const keys = new Set(core.map((r) => `${r.scenario}|${r.method}|${r.tickRateHz}|${r.network}`));
    expect(keys.size).toBe(320);
    const s5 = core.find((r) => r.scenario === 'S5')!;
    expect(s5.recordings).toEqual([
      'S5a_asym_door_slam',
      'S5b_asym_sprint_crossing',
      'S5c_asym_simultaneous_interaction',
    ]);
    expect(all.filter((r) => r.group === 's6').map((r) => r.crowdN).sort((a, b) => a - b)).toEqual(
      [1, 1, 1, 1, 10, 10, 10, 10, 50, 50, 50, 50, 200, 200, 200, 200]
    );
  });

  test('the S6 mesh variant refines M1 to ~5,000 triangles (Section 7.3 #7)', () => {
    const r = executeRun(all.find((x) => x.runId === 's6_mesh5k_N1_M1')!, { timing: QUICK_TIMING, logTicks: false });
    const row = summaryRow(r, 421337);
    expect(row.mesh_triangles as number).toBeGreaterThan(4500);
    expect(row.mesh_triangles as number).toBeLessThanOrEqual(5000);
    const std = executeRun(all.find((x) => x.runId === 's6_N1_M1')!, { timing: QUICK_TIMING, logTicks: false });
    expect(summaryRow(std, 421337).mesh_triangles as number).toBeGreaterThan(400);
    expect(summaryRow(std, 421337).mesh_triangles as number).toBeLessThan(2400);
  });

  test('one replay run and one S6 run produce complete, finite CSV rows', () => {
    const pick = (id: string) => all.find((r) => r.runId === id)!;
    for (const spec of [pick('core_S2_M4_10Hz_Asymmetric'), pick('s6_N10_M1'), pick('ablation_rho_S4_rho0_M2')]) {
      const r = executeRun(spec, { timing: QUICK_TIMING, logTicks: true });
      const row = summaryRow(r, 421337);
      expect(() => toCsv([row])).not.toThrow();
      expect(row.solve_time_mean_us as number).toBeGreaterThan(0);
      expect(row.server_ticks as number).toBeGreaterThan(0);
      if (spec.crowdN === 0) {
        expect(r.tickRows.length).toBe(row.server_ticks);
        expect(() => toCsv(tickLogRows(r))).not.toThrow();
      } else {
        expect(row.memory_footprint_bytes as number).toBeGreaterThanOrEqual(0);
        expect(row.tick_wall_mean_us as number).toBeGreaterThan(0);
      }
    }
  }, 60000);
});
