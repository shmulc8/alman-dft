'use strict';

// Compare the browser's independent spectral calculation against the
// native circuit, including the leakage when correction is disabled.
const assert = require('node:assert/strict');
const {spawnSync} = require('node:child_process');
require('../docs/experiment.js');

for (const m of [2,4,8,16,32,64,128,256]) {
  const signal = AlmanDemo.run(m, m === 256 ? 17 : 2*m + 11);
  assert.ok(signal.skipped > 1e-3 && Number.isFinite(signal.skipped), 'skipped shift m='+m);
  const input = AlmanDemo.samples(signal);
  const p = spawnSync(process.argv[2], ['ablate', String(m), '--input', '-', '--dump'], {
    input, encoding:'utf8', maxBuffer:8*1024*1024
  });
  assert.ifError(p.error);
  assert.equal(p.status, 0, p.stderr);
  const actual = p.stdout.trim().split(/\s+/).map(Number);
  assert.equal(actual.length, signal.corrected.length);
  let diff = 0, norm = 0;
  for(let i=0;i<actual.length;i++) {
    diff += (actual[i]-signal.corrected[i])**2;
    norm += actual[i]**2;
  }
  const match = p.stderr.match(/uncorrected_relative_l2=(\S+)/);
  assert.ok(match, p.stderr);
  const error = Math.sqrt(diff/norm);
  assert.ok(error < 1e-10 && signal.on < 1e-10, 'corrected m='+m);
  assert.ok(signal.off > 1e-4 && Math.abs(Number(match[1])/signal.off-1) < 1e-8,
            'uncorrected m='+m);
  console.log('m='+m+' discrepancy='+error+' uncorrected='+signal.off);
}
assert.throws(() => AlmanDemo.run(3));
