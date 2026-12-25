/**
 * Phase 4 verification: replays recordings through M1-M4 and checks that the
 * input trace and the jitter trace are 100% identical across methods.
 *
 *   npm run replay:verify                         # every recordings/*.json
 *   npm run replay:verify -- recordings/my.json   # specific files (e.g. a live 2-gamepad take)
 *
 * Exits with code 1 if any recording yields different input/jitter digests.
 */
import { readFileSync, readdirSync } from 'node:fs';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { parseRecording, runReplay } from '../src/core/simulation/replayManager';
import { SOLVER_IDS } from '../src/core/solvers/solverFactory';

const root = resolve(dirname(fileURLToPath(import.meta.url)), '..');
const args = process.argv.slice(2);
const files = args.length
  ? args.map((f) => resolve(process.cwd(), f))
  : readdirSync(join(root, 'recordings'))
      .filter((f) => f.endsWith('.json'))
      .sort()
      .map((f) => join(root, 'recordings', f));

let failures = 0;
for (const file of files) {
  const rec = parseRecording(readFileSync(file, 'utf8'));
  const rows = SOLVER_IDS.map((solverId) => {
    const t0 = performance.now();
    const r = runReplay(rec, { solverId });
    const p = r.sim.server.players.map((q) => `(${q.pos.x.toFixed(3)}, ${q.pos.z.toFixed(3)})`).join(' ');
    return { solverId, ms: performance.now() - t0, d: r.digest, p };
  });
  const sameInput = rows.every((r) => r.d.inputHash === rows[0].d.inputHash);
  const sameJitter = rows.every((r) => r.d.jitterHash === rows[0].d.jitterHash);
  const ok = sameInput && sameJitter;
  if (!ok) failures++;
  console.log(`\n${rec.metadata.scenarioId}  (${rec.frames.length} frames, seed ${rec.metadata.prngSeed})  ${ok ? 'PASS' : 'FAIL'}`);
  for (const r of rows) {
    console.log(
      `  ${r.solverId.padEnd(19)} input #${r.d.inputHash}  jitter #${r.d.jitterHash}  state #${r.d.stateHash}  ` +
        `packets ${r.d.packetEvents}  final ${r.p}  ${r.ms.toFixed(0)} ms`
    );
  }
  console.log(`  input trace identical: ${sameInput}   jitter trace identical: ${sameJitter}`);
}
console.log(`\n${files.length - failures}/${files.length} recordings replay with identical input + jitter traces across M1-M4.`);
process.exit(failures ? 1 : 0);
