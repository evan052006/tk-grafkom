/**
 * Writes the deterministic S1-S5 synthetic recordings (Listing 4 schema) to
 * recordings/. Re-running it must not change any file (checked by
 * tests/syntheticScenarios.test.ts).
 *
 *   npm run recordings
 */
import { mkdirSync, writeFileSync } from 'node:fs';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { generateAllCoreScenarios } from '../src/core/simulation/syntheticScenarios';
import { serializeRecording } from '../src/core/simulation/replayManager';

const outDir = resolve(dirname(fileURLToPath(import.meta.url)), '..', 'recordings');
mkdirSync(outDir, { recursive: true });

for (const rec of generateAllCoreScenarios()) {
  const file = join(outDir, `${rec.metadata.scenarioId}.json`);
  writeFileSync(file, serializeRecording(rec), 'utf8');
  console.log(`wrote recordings/${rec.metadata.scenarioId}.json  (${rec.frames.length} frames, seed ${rec.metadata.prngSeed})`);
}
