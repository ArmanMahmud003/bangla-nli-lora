// Calibration error against the epoch of the kept checkpoint.
// Usage, from anywhere: node epoch_vs_ece.js   (Node.js 18 or later, no packages)
// Reads only files in results/ and writes three CSV files next to this script. No training, no GPU.
const fs = require('fs');
const path = require('path');
const RES = path.join(__dirname, '..', '..', 'results');

function readCsv(file) {
  const [head, ...rows] = fs.readFileSync(file, 'utf8').trim().split(/\r?\n/).map(l => l.split(','));
  return rows.map(r => Object.fromEntries(head.map((h, i) => [h, r[i]])));
}
function writeCsv(name, head, rows) {
  fs.writeFileSync(path.join(__dirname, name), [head, ...rows].map(r => r.join(',')).join('\n') + '\n');
}
// Validation curve of one run, from the first folder that holds it.
function curve(folders, method, fraction, seed) {
  for (const f of folders) {
    const file = path.join(RES, f, 'curves', `${method}_frac${fraction}_seed${seed}.json`);
    if (fs.existsSync(file)) return JSON.parse(fs.readFileSync(file, 'utf8')).filter(e => 'eval_f1_macro' in e);
  }
  throw new Error(`no curve for ${method} ${fraction} seed ${seed}`);
}
// First epoch with the best value, the rule used to keep checkpoints (highest validation macro-F1).
const bestByF1 = c => c.reduce((b, e) => (e.eval_f1_macro > b.eval_f1_macro ? e : b)).epoch;
const bestByLoss = c => c.reduce((b, e) => (e.eval_loss < b.eval_loss ? e : b)).epoch;
function pearson(x, y) {
  const mean = a => a.reduce((s, v) => s + v, 0) / a.length;
  const mx = mean(x), my = mean(y);
  let sxy = 0, sxx = 0, syy = 0;
  x.forEach((v, i) => { sxy += (v - mx) * (y[i] - my); sxx += (v - mx) ** 2; syy += (y[i] - my) ** 2; });
  return sxy / Math.sqrt(sxx * syy);
}

// 1. Full fine-tuning: ECE before temperature scaling against the kept epoch (Fig. 7 of the article).
const runs = readCsv(path.join(RES, 'v2', 'per_run_v2.csv')).filter(r => r.method === 'full_ft').map(r => {
  const bnli = r.eval.startsWith('bnli');
  const fraction = bnli ? '1.0' : String(Number(r.fraction));
  // A100 runs of the final analysis: peft/ and, for the retrained runs, xbnli/.
  const c = curve(bnli ? ['bnli'] : ['peft', 'xbnli'], 'full_ft', fraction, r.seed);
  return { ev: r.eval, fraction, seed: r.seed, kept: bestByF1(c), byLoss: bestByLoss(c), ece: Number(r.ECE) };
});
writeCsv('full_ft_runs.csv', ['eval', 'fraction', 'seed', 'kept_epoch', 'lowest_val_loss_epoch', 'ECE'],
  runs.map(r => [r.ev, r.fraction, r.seed, r.kept, r.byLoss, r.ece]));
const settings = [...new Set(runs.map(r => `${r.ev},${r.fraction}`))];
const cors = settings.map(s => {
  const g = runs.filter(r => `${r.ev},${r.fraction}` === s);
  return [...s.split(','), g.length, pearson(g.map(r => r.kept), g.map(r => r.ece)).toFixed(3)];
});
writeCsv('correlation_by_setting.csv', ['eval', 'fraction', 'n', 'pearson_r'], cors);
console.log('Pearson r between kept epoch and ECE, full FT');
cors.forEach(c => console.log(' ', c.join('  ')));

// 2. Would the lowest validation loss have kept an earlier epoch? Each trained model counted once.
const own = runs.filter(r => r.ev === 'xnli_to_xnli' || r.ev === 'bnli_to_bnli');
console.log(`Lowest validation loss is earlier than the kept epoch in ${own.filter(r => r.byLoss < r.kept).length} of ${own.length} full-FT runs`);

// 3. T4 and A100 pairs: did the kept epoch change?
const pairs = readCsv(path.join(RES, 'v2', 'hardware_t4_vs_a100.csv')).map(r => {
  const f = String(Number(r.fraction));
  return [r.method, f, r.seed, bestByF1(curve([''], r.method, f, r.seed)), bestByF1(curve(['peft'], r.method, f, r.seed)), Number(r.ece_diff)];
});
writeCsv('t4_vs_a100_epochs.csv', ['method', 'fraction', 'seed', 'kept_epoch_t4', 'kept_epoch_a100', 'ece_diff_a100_minus_t4'], pairs);
for (const same of [true, false]) {
  const d = pairs.filter(p => (p[3] === p[4]) === same).map(p => Math.abs(p[5]));
  console.log(`${same ? 'Same' : 'Different'} kept epoch: ${d.length} pairs, absolute ECE shift ${Math.min(...d).toFixed(4)} to ${Math.max(...d).toFixed(4)}`);
}
