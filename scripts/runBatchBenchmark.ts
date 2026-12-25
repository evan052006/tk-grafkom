/**
 * Phase 5 — Headless Batch Runner (Section 5.4).
 *
 *   npm run bench                 # full matrix: 336 runs (+ 48 variant / rho-ablation / RQ1-stress runs)
 *   npm run bench:quick           # smoke test: K = 20 repetitions, few timing samples
 *   npm run bench -- --groups core,s6 --filter S2 --no-tick-log
 *
 * Outputs (default results/):
 *   summary_benchmark.csv  one row per run (method x scenario x tick x network, S6 N, variants)
 *   tick_log.csv           per server tick telemetry of every replay run
 *   run_manifest.json      seeds, timing options, environment, run list
 *
 * Use `node --expose-gc` (the npm scripts do) so memory_footprint_bytes is a
 * GC-settled heap measurement instead of a structural estimate.
 */
import { appendFileSync, existsSync, mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { cpus, platform, release, totalmem } from 'node:os';
import { dirname, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { CsvStream } from '../src/core/telemetry/csvExporter';
import { DEFAULT_SCENARIO_SEED } from '../src/core/simulation/syntheticScenarios';
import {
  ALL_GROUPS,
  DEFAULT_TIMING,
  QUICK_TIMING,
  buildRunMatrix,
  executeRun,
  hasExposedGc,
  summaryRow,
  tickLogRows,
  type RunGroup,
  type TimingOptions,
} from './bench/benchmark';

interface Args {
  out: string;
  groups: RunGroup[];
  timing: TimingOptions;
  tickLog: boolean;
  filter: string | null;
  limit: number;
  quick: boolean;
  append: boolean;
}

function parseArgs(argv: string[]): Args {
  const root = resolve(dirname(fileURLToPath(import.meta.url)), '..');
  const args: Args = {
    out: resolve(root, 'results'),
    groups: [...ALL_GROUPS],
    timing: { ...DEFAULT_TIMING },
    tickLog: true,
    filter: null,
    limit: Infinity,
    quick: false,
    append: false,
  };
  for (let i = 0; i < argv.length; i++) {
    const a = argv[i];
    const next = () => {
      const v = argv[++i];
      if (v === undefined) throw new Error(`missing value after ${a}`);
      return v;
    };
    if (a === '--out') args.out = resolve(process.cwd(), next());
    else if (a === '--groups') args.groups = next().split(',') as RunGroup[];
    else if (a === '--repeats') args.timing.repeats = Number(next());
    else if (a === '--samples') args.timing.samples = Number(next());
    else if (a === '--no-tick-log') args.tickLog = false;
    else if (a === '--append') args.append = true;
    else if (a === '--filter') args.filter = next();
    else if (a === '--limit') args.limit = Number(next());
    else if (a === '--quick') {
      args.quick = true;
      args.timing = { ...QUICK_TIMING };
    } else if (a === '--help' || a === '-h') {
      console.log(`options: --out DIR --groups ${ALL_GROUPS.join(',')} --repeats K --samples N --filter TEXT --limit N --no-tick-log --append --quick`);
      process.exit(0);
    } else throw new Error(`unknown option ${a}`);
  }
  for (const g of args.groups) if (!ALL_GROUPS.includes(g)) throw new Error(`unknown group ${g}`);
  if (!(args.timing.repeats >= 1 && args.timing.samples >= 1)) throw new Error('--repeats / --samples must be >= 1');
  return args;
}

function main(): void {
  const args = parseArgs(process.argv.slice(2));
  let runs = buildRunMatrix(args.groups);
  if (args.filter) runs = runs.filter((r) => r.runId.includes(args.filter!));
  runs = runs.slice(0, args.limit);

  mkdirSync(args.out, { recursive: true });
  const summaryPath = resolve(args.out, 'summary_benchmark.csv');
  const tickPath = resolve(args.out, 'tick_log.csv');
  // --append adds rows to existing CSVs (same columns), e.g. to run groups separately.
  const existingHeader = (path: string): string[] | null => {
    if (!args.append || !existsSync(path)) return null;
    const first = readFileSync(path, 'utf8').split(/\r?\n/, 1)[0];
    return first ? first.split(',') : null;
  };
  const summaryCols = existingHeader(summaryPath);
  const tickCols = existingHeader(tickPath);
  if (!summaryCols) writeFileSync(summaryPath, '');
  if (args.tickLog && !tickCols) writeFileSync(tickPath, '');
  const summary = new CsvStream(summaryCols ?? undefined, summaryCols !== null);
  const ticks = new CsvStream(tickCols ?? undefined, tickCols !== null);

  const counts = runs.reduce<Record<string, number>>((m, r) => ((m[r.group] = (m[r.group] ?? 0) + 1), m), {});
  console.log(
    `Batch benchmark: ${runs.length} runs ${JSON.stringify(counts)} | K = ${args.timing.repeats}, ` +
      `${args.timing.samples} timed solve() samples/run | gc ${hasExposedGc() ? 'exposed' : 'NOT exposed (structural memory only)'}`
  );

  const t0 = performance.now();
  runs.forEach((spec, i) => {
    const r = executeRun(spec, { timing: args.timing, logTicks: args.tickLog });
    appendFileSync(summaryPath, summary.push([summaryRow(r, DEFAULT_SCENARIO_SEED)]));
    if (args.tickLog && r.tickRows.length) appendFileSync(tickPath, ticks.push(tickLogRows(r)));
    const m = r.metrics;
    console.log(
      `[${String(i + 1).padStart(3)}/${runs.length}] ${spec.runId.padEnd(40)} ` +
        `${(r.wallMs / 1000).toFixed(2).padStart(6)} s  tunnel ${m.tunneling_events}  ` +
        `pen ${m.max_penetration_cm.toFixed(2)} cm  solve ${r.timing.solve_time_mean_us.toFixed(2)} us`
    );
  });
  const totalSec = (performance.now() - t0) / 1000;

  const manifestPath = resolve(args.out, args.append && existsSync(resolve(args.out, 'run_manifest.json')) ? `run_manifest_${args.groups.join('_')}.json` : 'run_manifest.json');
  writeFileSync(
    manifestPath,
    JSON.stringify(
      {
        generatedAt: new Date().toISOString(),
        prngSeed: DEFAULT_SCENARIO_SEED,
        runs: runs.length,
        groups: counts,
        timing: args.timing,
        quick: args.quick,
        gcExposed: hasExposedGc(),
        totalSeconds: totalSec,
        environment: {
          node: process.version,
          platform: `${platform()} ${release()}`,
          cpu: cpus()[0]?.model ?? 'unknown',
          cores: cpus().length,
          totalMemGiB: totalmem() / 2 ** 30,
        },
        files: ['summary_benchmark.csv', ...(args.tickLog ? ['tick_log.csv'] : [])],
        runIds: runs.map((r) => r.runId),
      },
      null,
      2
    ) + '\n'
  );
  const core = (counts.core ?? 0) + (counts.s6 ?? 0);
  console.log(`\nDone in ${totalSec.toFixed(1)} s. Core matrix runs (S1-S5 + S6): ${core}${core === 336 ? ' (= 336 as specified)' : ''}.`);
  console.log(`Wrote ${summaryPath}${args.tickLog ? ` and ${tickPath}` : ''}. Next: npm run plot`);
}

main();
