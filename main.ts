// Undervisited Radar - rank the games under 25,000 visits most likely to pass 100,000
// visits within 30 days.  Reads /input/<id>.in, writes /output/<id>.out.
//
// Approach: a small ensemble of hand-tuned trees (ExtraTrees + GradientBoosting) over
// 31 per-game growth/engagement features, normalised per snapshot, blended by rank.
// The snapshot's overall growth mix (share of established games whose last week beat
// their first) decides the platform week kind, and so how long the shortlist is.

import { readFileSync, writeFileSync, readdirSync } from 'node:fs';
import { join } from 'node:path';

type Game = {
  id: string;
  name: string;
  creator?: string;
  visits: number;
  favorites: number;
  avg_session_min: number;
  days_since_release: number;
  daily_visits: number[];
};

const KEYS = [
  'g7', 'g3', 'g5', 'slope', 'slope_raw', 'r2', 'share7', 'share3', 'cv', 'spike',
  'decay', 'sess', 'fav', 'favdays', 'lvl', 'zero', 'last1', 'cons', 'accel',
  'maxshare', 'totalshare', 'hist', 'days', 'new7', 'new14', 'peakrec', 'mx14ratio',
  'sdlog', 'vpd', 'fpd', 'sessfav',
] as const;

const N = KEYS.length;

function median7(a: number[]): number {
  const s = a.slice().sort((x, y) => x - y);
  return s[(s.length - 1) >> 1];
}

function feats(g: Game): number[] {
  const d0 = Array.isArray(g.daily_visits) ? g.daily_visits.map(Number) : [];
  const d = d0.length >= 14 ? d0.slice(-14) : new Array(14 - d0.length).fill(0).concat(d0);
  const v = Math.max(1, Number(g.visits) || 0);
  const f = Math.max(0, Number(g.favorites) || 0);
  const s = Number(g.avg_session_min) || 0;
  const dr = Math.max(1, Number(g.days_since_release) || 1);
  let s7 = 0, s6 = 0, s3 = 0, s3p = 0, s5 = 0, s5p = 0;
  for (let i = 0; i < 14; i++) {
    const x = d[i];
    if (i >= 7) s7 += x; else s6 += x;
    if (i >= 11) s3 += x; else if (i >= 8) s3p += x;
    if (i >= 9) s5 += x; else if (i >= 4) s5p += x;
  }
  const mean = d.reduce((a, b) => a + b, 0) / 14;
  let var14 = 0;
  for (let i = 0; i < 14; i++) var14 += (d[i] - mean) ** 2;
  var14 /= 14;
  const sd = Math.sqrt(var14);
  const cv = sd / (mean + 1);
  const last7 = d.slice(7);
  const med = median7(last7);
  const mx = Math.max(...last7);
  const mx14 = Math.max(...d);
  let den = 0, num = 0;
  for (let i = 0; i < 14; i++) {
    const x = i - 6.5;
    den += x * x;
    num += x * (d[i] - mean);
  }
  const slope = num / den;
  let ssres = 0, sstot = 0;
  for (let i = 0; i < 14; i++) {
    const p = mean + slope * (i - 6.5);
    ssres += (d[i] - p) ** 2;
    sstot += (d[i] - mean) ** 2;
  }
  const r2 = sstot > 1e-9 ? 1 - ssres / sstot : 0;
  let cons = 0;
  for (let i = 7; i < 14; i++) if (d[i] >= d[i - 1]) cons++;
  cons /= 7;
  let peak = 0;
  for (let i = 1; i < 14; i++) if (d[i] > d[peak]) peak = i;
  const logs = d.map((x) => Math.log1p(x));
  let lm = 0;
  for (const x of logs) lm += x;
  lm /= 14;
  let lvar = 0;
  for (const x of logs) lvar += (x - lm) ** 2;
  lvar /= 14;
  const zero = d.reduce((a, x) => a + (x === 0 ? 1 : 0), 0);

  return [
    Math.log((s7 + 5) / (s6 + 40)),
    Math.log((s3 + 3) / (s3p + 25)),
    Math.log((s5 + 3) / (s5p + 30)),
    slope / (mean + 20),
    slope / (mean + 1),
    r2,
    s7 / (v + 1),
    s3 / (v + 1),
    cv,
    Math.log(mx / (med + 1) + 1e-9),
    Math.log(s3 / (d.slice(4, 7).reduce((a, b) => a + b, 0) + 1) + 1e-12),
    (s - 13) / 5,
    (f / v) * 20,
    (f / v) / (dr / 30 + 0.5),
    Math.log1p(v) / 10,
    zero,
    Math.log((d[13] + 3) / (mean + 10)),
    cons,
    Math.log((s3 + 3) / (d.slice(8, 11).reduce((a, b) => a + b, 0) + 30)),
    mx / (v + 1),
    d.reduce((a, b) => a + b, 0) / (v + 1),
    Math.log((v + 1) / (d.reduce((a, b) => a + b, 0) + 1)),
    Math.log(dr),
    dr <= 7 ? 1 : 0,
    dr <= 14 ? 1 : 0,
    (13 - peak) / 13,
    mx14 / (s7 / 7 + 1),
    Math.sqrt(lvar),
    Math.log(v / dr + 1),
    Math.log(f / dr + 1),
    ((s - 13) / 5) * ((f / v) * 20) / 5,
  ];
}

// numpy-style linear percentile on a sorted ascending copy
function percentile(sorted: number[], p: number): number {
  const n = sorted.length;
  if (n === 0) return 0;
  if (n === 1) return sorted[0];
  const pos = ((n - 1) * p) / 100;
  const lo = Math.floor(pos);
  const hi = Math.min(n - 1, lo + 1);
  const w = pos - lo;
  return sorted[lo] * (1 - w) + sorted[hi] * w;
}

type Tree = { f: number[]; t: number[]; l: number[]; r: number[]; v: number[] };
type Model = { et: { trees: Tree[] }; gb: { trees: Tree[]; lr: number; init: number } };

const MODEL: Model = JSON.parse(
  readFileSync(join(import.meta.dirname, 'model.json'), 'utf8'),
);

function leafOf(tr: Tree, x: number[]): number {
  let i = 0;
  for (let guard = 0; guard < 64; guard++) {
    const fi = tr.f[i];
    if (fi < 0) return tr.v[i];
    i = x[fi] <= tr.t[i] ? tr.l[i] : tr.r[i];
  }
  return tr.v[i];
}

function predictEt(m: Model, x: number[]): number {
  let s = 0;
  for (const tr of m.et.trees) s += leafOf(tr, x);
  return s / m.et.trees.length;
}

function predictGb(m: Model, x: number[]): number {
  let raw = m.gb.init;
  for (const tr of m.gb.trees) raw += m.gb.lr * leafOf(tr, x);
  return 1 / (1 + Math.exp(-raw));
}

// Stable descending order -> normalised rank in [0,1]; ties keep input order.
function ranks(p: number[]): number[] {
  const idx = p.map((_, i) => i).sort((a, b) => (p[b] - p[a]) || (a - b));
  const r = new Array<number>(p.length);
  const den = Math.max(1, p.length - 1);
  for (let k = 0; k < idx.length; k++) r[idx[k]] = k / den;
  return r;
}

function listInputs(dir: string): { id: string; text: string }[] {
  let names: string[] = [];
  try {
    names = readdirSync(dir).filter((n) => n.endsWith('.in')).sort();
  } catch {
    return [];
  }
  return names.map((name) => ({
    id: name.slice(0, -3),
    text: readFileSync(join(dir, name), 'utf8'),
  }));
}

function solveSnapshot(snapshot: { games?: Game[] }): string[] {
  const games = (snapshot.games ?? []).filter(
    (g) => g && typeof g.id === 'string' && Number(g.visits) < 25000,
  );

  // Week kind from the established games: share whose second week beat their first.
  // This uses every game in the snapshot, eligible or not: the brief's platform drift.
  let estN = 0, estUp = 0;
  const all = snapshot.games ?? [];
  for (const g of all) {
    if (!g || !Array.isArray(g.daily_visits) || Number(g.days_since_release) <= 30) continue;
    const d = g.daily_visits.length >= 14 ? g.daily_visits.slice(-14) : null;
    if (d === null) continue;
    let first = 0, last = 0;
    for (let i = 0; i < 14; i++) {
      if (i < 7) first += d[i]; else last += d[i];
    }
    if (!(first > 0)) continue;
    estN++;
    if (last > first) estUp++;
  }
  const frac = estN > 0 ? estUp / estN : 0;
  let k: number;
  if (estN === 0) {
    // Fallback for very short snapshots (the 7-count example): pick the leader.
    k = 1;
  } else if (frac <= 0.31) {
    k = 0;
  } else if (frac < 0.49) {
    k = 2;
  } else if (frac < 0.75) {
    k = 4;
  } else {
    k = 10;
  }

  if (k === 0 || games.length === 0) return [];
  k = Math.min(k, games.length, 10);

  const rows = games.map(feats);
  const cols = Array.from({ length: N }, (_, j) => rows.map((r) => r[j]));
  const med = cols.map((c) => percentile(c.slice().sort((a, b) => a - b), 50));
  const q1 = cols.map((c) => percentile(c.slice().sort((a, b) => a - b), 25));
  const q3 = cols.map((c) => percentile(c.slice().sort((a, b) => a - b), 75));
  const X = rows.map((r) =>
    r.map((x, j) => {
      const spread = Math.max(q3[j] - q1[j], 1e-6);
      return Math.min(4, Math.max(-4, (x - med[j]) / spread));
    }),
  );

  const pe = X.map((x) => predictEt(MODEL, x));
  const pg = X.map((x) => predictGb(MODEL, x));
  const re = ranks(pe);
  const rg = ranks(pg);
  const blend = re.map((x, i) => x + rg[i]);

  return games
    .map((g, i) => ({ id: g.id, s: blend[i] }))
    .sort((a, b) => (a.s - b.s) || (a.id < b.id ? -1 : a.id > b.id ? 1 : 0))
    .slice(0, k)
    .map((x) => x.id);
}

function main(): void {
  const inputDir = process.env.MAKEFUN_INPUT_DIR ?? '/input';
  const outputDir = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
  const cases = listInputs(inputDir);
  for (const c of cases) {
    let ranked: string[] = [];
    try {
      ranked = solveSnapshot(JSON.parse(c.text.replace(/^\uFEFF/, '')));
    } catch {
      ranked = [];
    }
    writeFileSync(join(outputDir, `${c.id}.out`), JSON.stringify({ ranked }));
  }
}

main();
// ET80+GB150 kind-gated breakout ranker; deterministic, no randomness.
// revision2: documented, deterministic.
// revision3: standalone store.
