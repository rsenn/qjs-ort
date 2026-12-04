/*
 * refine.js - derivative-free refinement of a parameter guess (Case 4b).
 *
 *   const r = refine({ spec, start, evaluate, evals: 400, seed: 1 });
 *   const r = await refineAsync({ spec, start, evaluate: async l => ..., evals: 400 });
 *   r.labels, r.distance, r.evals, r.history
 *
 * start is a label vector (nn/synths/params.js), evaluate(labels) returns
 * the distance to the target (lower is better). The float parameters are
 * searched with a separable CMA-ES (diagonal covariance, Ros and Hansen
 * 2008) in the normalised 0..1 space, clamped to the box, so a switched
 * off module can land on an exact zero. Each choice parameter is tried
 * at every value first, with the floats from start; the best value is
 * kept fixed during the search and the other values are tried again at
 * the end with the refined floats.
 *
 * Pure JS, no runtime imports: the renderer comes in through evaluate.
 */
import { rng } from './params.js';

/* standard normal from a uniform source (Box-Muller) */
function gauss(r) {
  return Math.sqrt(-2 * Math.log(1 - r())) * Math.cos(2 * Math.PI * r());
}

/*
 * the search as a generator: it yields each label vector to be scored and
 * is resumed with its distance, so one algorithm serves a synchronous and
 * an asynchronous evaluate (the two drivers below)
 */
function* search({ spec, start, evals = 400, seed = 1, sigma = 0.15, lambda = 0, onGeneration }) {
  const r = rng(seed), P = spec.params.length;
  const free = [], choices = [];
  spec.params.forEach((p, i) => (p.type == 'choice' ? choices : free).push(i));
  const n = free.length;
  let used = 0;
  const history = [];
  let best = Float32Array.from(start), bestD = Infinity;

  function* score(labels) {
    const d = yield labels;
    used++;
    if(d < bestD) {
      bestD = d;
      best = Float32Array.from(labels);
    }
    return d;
  }

  /* choice parameters: every value, floats as given */
  const labels = Float32Array.from(start);
  for(const c of choices) {
    let bv = labels[c], bd = Infinity;
    for(let v = 0; v < spec.params[c].choices.length; v++) {
      labels[c] = v;
      const d = yield* score(labels);
      if(d < bd) [bd, bv] = [d, v];
    }
    labels[c] = bv;
  }
  if(bestD == Infinity) yield* score(labels);

  /* separable CMA-ES over the float parameters */
  const lam = lambda || Math.max(12, 4 + Math.floor(3 * Math.log(n)));
  const mu = lam >> 1;
  let w = Array.from({ length: mu }, (_, i) => Math.log(mu + 0.5) - Math.log(i + 1));
  const ws = w.reduce((a, b) => a + b, 0);
  w = w.map(x => x / ws);
  const mueff = 1 / w.reduce((a, b) => a + b * b, 0);
  const cc = (4 + mueff / n) / (n + 4 + (2 * mueff) / n);
  const cs = (mueff + 2) / (n + mueff + 5);
  const c1 = ((n + 2) / 3) * (2 / ((n + 1.3) * (n + 1.3) + mueff));
  const cmu = Math.min(1 - c1, ((n + 2) / 3) * ((2 * (mueff - 2 + 1 / mueff)) / ((n + 2) * (n + 2) + mueff)));
  const damps = 1 + 2 * Math.max(0, Math.sqrt((mueff - 1) / (n + 1)) - 1) + cs;
  const chiN = Math.sqrt(n) * (1 - 1 / (4 * n) + 1 / (21 * n * n));

  let m = Float64Array.from(free, i => labels[i]);
  let sg = sigma, gen = 0;
  const C = new Float64Array(n).fill(1), pc = new Float64Array(n), ps = new Float64Array(n);

  while(used + lam <= evals) {
    const pop = [];

    for(let k = 0; k < lam; k++) {
      const x = new Float64Array(n);

      for(let i = 0; i < n; i++) x[i] = Math.min(1, Math.max(0, m[i] + sg * Math.sqrt(C[i]) * gauss(r)));
      for(let i = 0; i < n; i++) labels[free[i]] = x[i];
      pop.push({ x, d: yield* score(labels) });
    }
    pop.sort((a, b) => a.d - b.d);

    const old = m;
    m = new Float64Array(n);
    for(let j = 0; j < mu; j++) for(let i = 0; i < n; i++) m[i] += w[j] * pop[j].x[i];

    const yw = Float64Array.from(m, (v, i) => (v - old[i]) / sg);
    let psn = 0;
    for(let i = 0; i < n; i++) {
      ps[i] = (1 - cs) * ps[i] + Math.sqrt(cs * (2 - cs) * mueff) * (yw[i] / Math.sqrt(C[i]));
      psn += ps[i] * ps[i];
    }
    psn = Math.sqrt(psn);
    gen++;

    const hsig = psn / Math.sqrt(1 - Math.pow(1 - cs, 2 * gen)) / chiN < 1.4 + 2 / (n + 1) ? 1 : 0;
    for(let i = 0; i < n; i++) {
      pc[i] = (1 - cc) * pc[i] + hsig * Math.sqrt(cc * (2 - cc) * mueff) * yw[i];
      let rank = 0;
      for(let j = 0; j < mu; j++) {
        const y = (pop[j].x[i] - old[i]) / sg;
        rank += w[j] * y * y;
      }
      C[i] = (1 - c1 - cmu) * C[i] + c1 * (pc[i] * pc[i] + (1 - hsig) * cc * (2 - cc) * C[i]) + cmu * rank;
      if(C[i] < 1e-8) C[i] = 1e-8;
    }
    sg *= Math.exp((cs / damps) * (psn / chiN - 1));
    sg = Math.min(sg, 0.5);
    history.push(bestD);
    if(onGeneration) onGeneration({ generation: gen, evals: used, best: bestD, sigma: sg });
    if(sg < 1e-4) break;
  }

  /* the other values of each choice parameter, with the refined floats */
  for(const c of choices) {
    const cur = best[c];
    for(let v = 0; v < spec.params[c].choices.length && used < evals + choices.length * 3; v++) {
      if(v == cur) continue;
      const t = Float32Array.from(best);
      t[c] = v;
      yield* score(t);
    }
  }
  return { labels: best, distance: bestD, evals: used, history };
}

/* run the search with a synchronous evaluate(labels) -> distance */
export function refine({ evaluate, ...o }) {
  const g = search(o);
  let st = g.next();

  while(!st.done) st = g.next(evaluate(st.value));

  return st.value;
}

/* the same with an evaluate that may return a Promise (a WebAudio renderer) */
export async function refineAsync({ evaluate, ...o }) {
  const g = search(o);
  let st = g.next();

  while(!st.done) st = g.next(await evaluate(st.value));

  return st.value;
}
