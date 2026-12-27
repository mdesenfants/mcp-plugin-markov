// ============================================================================
// Feature Worker: mcp-plugin-markov (v1.0.0)
// Pure-JS Markov Chain & HMM Suite: DTMC analysis (stationary, absorbing N/B/t,
// SCC classification, entropy rate), Monte Carlo simulation, MLE fitting, and
// Hidden Markov Model inference (Viterbi, Forward, Forward-Backward).
// ============================================================================

const SERVICE_INFO = { name: "mcp-plugin-markov", version: "1.0.0" };
const r6 = (v) => (Math.abs(v) < 1e-12 ? 0 : Number(v.toFixed(6)));
const rMat = (M) => M.map((row) => row.map(r6));

function validateTransition(P, states, normalize = false) {
  if (!Array.isArray(P) || P.length === 0) throw new Error("transition matrix must be a non-empty square 2D array.");
  const n = P.length;
  if (n > 40) throw new Error("Max 40 states supported on edge.");
  const names = Array.isArray(states) && states.length === n ? states.map(String) : Array.from({ length: n }, (_, i) => "S" + i);
  const M = P.map((row, i) => {
    if (!Array.isArray(row) || row.length !== n) throw new Error("Row " + i + " length does not match " + n);
    const nums = row.map(Number);
    if (nums.some((v) => !Number.isFinite(v) || v < -1e-9)) throw new Error("Negative or non-numeric entry in row " + i);
    const sum = nums.reduce((a, b) => a + b, 0);
    if (sum <= 0) throw new Error("Row " + i + " sums to 0.");
    if (normalize) return nums.map((v) => Math.max(0, v) / sum);
    if (Math.abs(sum - 1) > 1e-3) throw new Error("Row " + i + " sums to " + sum.toFixed(4) + " (expected 1.0, or set normalize=true).");
    return nums.map((v) => Math.max(0, v) / sum);
  });
  return { n, names, P: M };
}

function matMul(A, B) {
  const r = A.length, c = B[0].length, inner = B.length;
  const C = Array.from({ length: r }, () => new Array(c).fill(0));
  for (let i = 0; i < r; i++) for (let k = 0; k < inner; k++) {
    const aik = A[i][k];
    if (aik === 0) continue;
    for (let j = 0; j < c; j++) C[i][j] += aik * B[k][j];
  }
  return C;
}

function matPow(P, exp) {
  const n = P.length;
  let res = Array.from({ length: n }, (_, i) => Array.from({ length: n }, (_, j) => (i === j ? 1 : 0)));
  let base = P.map((row) => [...row]);
  let e = Math.max(0, Math.floor(exp));
  while (e > 0) {
    if (e & 1) res = matMul(res, base);
    base = matMul(base, base);
    e >>= 1;
  }
  return res;
}

function invertMatrix(M) {
  const n = M.length;
  const A = M.map((row, i) => [...row, ...Array.from({ length: n }, (_, j) => (i === j ? 1 : 0))]);
  for (let i = 0; i < n; i++) {
    let piv = i;
    for (let r = i + 1; r < n; r++) if (Math.abs(A[r][i]) > Math.abs(A[piv][i])) piv = r;
    if (Math.abs(A[piv][i]) < 1e-12) return null;
    [A[i], A[piv]] = [A[piv], A[i]];
    const d = A[i][i];
    for (let j = 0; j < 2 * n; j++) A[i][j] /= d;
    for (let r = 0; r < n; r++) {
      if (r !== i && Math.abs(A[r][i]) > 1e-12) {
        const f = A[r][i];
        for (let j = 0; j < 2 * n; j++) A[r][j] -= f * A[i][j];
      }
    }
  }
  return A.map((row) => row.slice(n));
}

function findClasses(P) {
  const n = P.length;
  let idx = 0;
  const index = new Array(n).fill(-1), low = new Array(n).fill(0), onStack = new Array(n).fill(false), stack = [], sccs = [];
  function strongConnect(v) {
    index[v] = low[v] = idx++;
    stack.push(v); onStack[v] = true;
    for (let w = 0; w < n; w++) {
      if (P[v][w] <= 1e-12) continue;
      if (index[w] === -1) { strongConnect(w); low[v] = Math.min(low[v], low[w]); }
      else if (onStack[w]) low[v] = Math.min(low[v], index[w]);
    }
    if (low[v] === index[v]) {
      const comp = [];
      let w;
      do { w = stack.pop(); onStack[w] = false; comp.push(w); } while (w !== v);
      sccs.push(comp.sort((a, b) => a - b));
    }
  }
  for (let i = 0; i < n; i++) if (index[i] === -1) strongConnect(i);
  return sccs.map((comp) => {
    const set = new Set(comp);
    let closed = true;
    for (const u of comp) {
      for (let v = 0; v < n; v++) if (P[u][v] > 1e-12 && !set.has(v)) { closed = false; break; }
      if (!closed) break;
    }
    const absorbing = closed && comp.length === 1 && P[comp[0]][comp[0]] > 1 - 1e-9;
    return { indices: comp, closed, type: absorbing ? "absorbing" : closed ? "recurrent" : "transient" };
  });
}

function stationaryDist(P) {
  const n = P.length;
  let v = new Array(n).fill(1 / n);
  for (let iter = 0; iter < 500; iter++) {
    const next = new Array(n).fill(0);
    for (let i = 0; i < n; i++) {
      next[i] += 0.5 * v[i];
      for (let j = 0; j < n; j++) next[j] += 0.5 * v[i] * P[i][j];
    }
    let diff = 0;
    for (let i = 0; i < n; i++) diff += Math.abs(next[i] - v[i]);
    v = next;
    if (diff < 1e-11) break;
  }
  const s = v.reduce((a, b) => a + b, 0);
  return v.map((x) => x / s);
}

function analyzeChain(args) {
  const { n, names, P } = validateTransition(args.transition, args.states, Boolean(args.normalize));
  const classes = findClasses(P);
  const absorbingIdx = classes.filter((c) => c.type === "absorbing").flatMap((c) => c.indices);
  const transientIdx = classes.filter((c) => c.type === "transient").flatMap((c) => c.indices);
  const irreducible = classes.length === 1;

  const pi = stationaryDist(P);
  let entropyRate = 0;
  for (let i = 0; i < n; i++) {
    for (let j = 0; j < n; j++) {
      if (P[i][j] > 1e-12) entropyRate -= pi[i] * P[i][j] * Math.log2(P[i][j]);
    }
  }

  const out = {
    states: names,
    irreducible,
    classes: classes.map((c) => ({ type: c.type, states: c.indices.map((i) => names[i]) })),
    stationary_distribution: Object.fromEntries(names.map((nm, i) => [nm, r6(pi[i])])),
    entropy_rate_bits: r6(entropyRate),
  };

  if (args.steps !== undefined && Number(args.steps) >= 0) {
    const k = Math.min(10000, Math.floor(Number(args.steps)));
    const Pk = matPow(P, k);
    out.n_step = { steps: k, matrix: rMat(Pk) };
    if (Array.isArray(args.initial) && args.initial.length === n) {
      const init = args.initial.map(Number);
      const dist = new Array(n).fill(0);
      for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) dist[j] += init[i] * Pk[i][j];
      out.n_step.distribution = Object.fromEntries(names.map((nm, i) => [nm, r6(dist[i])]));
    }
  }

  if (absorbingIdx.length > 0 && transientIdx.length > 0 && absorbingIdx.length + transientIdx.length === n) {
    const tLen = transientIdx.length, aLen = absorbingIdx.length;
    const IminusQ = Array.from({ length: tLen }, (_, i) =>
      Array.from({ length: tLen }, (_, j) => (i === j ? 1 : 0) - P[transientIdx[i]][transientIdx[j]])
    );
    const R = Array.from({ length: tLen }, (_, i) =>
      Array.from({ length: aLen }, (_, j) => P[transientIdx[i]][absorbingIdx[j]])
    );
    const N = invertMatrix(IminusQ);
    if (N) {
      const B = matMul(N, R);
      const expectedSteps = {};
      const absorptionProbs = {};
      transientIdx.forEach((ti, row) => {
        expectedSteps[names[ti]] = r6(N[row].reduce((a, b) => a + b, 0));
        absorptionProbs[names[ti]] = Object.fromEntries(absorbingIdx.map((ai, col) => [names[ai], r6(B[row][col])]));
      });
      out.absorbing_analysis = {
        transient_states: transientIdx.map((i) => names[i]),
        absorbing_states: absorbingIdx.map((i) => names[i]),
        fundamental_matrix_N: rMat(N),
        expected_steps_to_absorption: expectedSteps,
        absorption_probabilities: absorptionProbs,
      };
    }
  }
  return out;
}

function mulberry32(seed) {
  let a = seed >>> 0;
  return () => {
    a |= 0; a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function simulateChain(args) {
  const { n, names, P } = validateTransition(args.transition, args.states, Boolean(args.normalize));
  const steps = Math.min(5000, Math.max(1, Math.floor(Number(args.steps) || 50)));
  const trials = Math.min(2000, Math.max(1, Math.floor(Number(args.trials) || 200)));
  const rng = mulberry32(Number.isInteger(args.seed) ? args.seed : 42);

  let startIdx = 0;
  if (typeof args.start_state === "string") {
    startIdx = names.indexOf(args.start_state);
    if (startIdx === -1) throw new Error("Unknown start_state: " + args.start_state);
  } else if (Number.isInteger(args.start_state)) {
    startIdx = args.start_state;
  }
  const targetIdx = typeof args.target_state === "string" ? names.indexOf(args.target_state) : -1;

  const cdf = P.map((row) => {
    let acc = 0;
    return row.map((v) => (acc += v));
  });

  const visitCounts = new Array(n).fill(0);
  const endCounts = new Array(n).fill(0);
  const firstHits = [];
  const samplePaths = [];

  for (let tr = 0; tr < trials; tr++) {
    let cur = startIdx;
    let hitStep = cur === targetIdx ? 0 : -1;
    const path = tr < 3 ? [names[cur]] : null;
    for (let s = 1; s <= steps; s++) {
      const u = rng();
      let nxt = n - 1;
      for (let j = 0; j < n; j++) if (u <= cdf[cur][j]) { nxt = j; break; }
      cur = nxt;
      visitCounts[cur]++;
      if (hitStep === -1 && cur === targetIdx) hitStep = s;
      if (path && s <= 30) path.push(names[cur]);
    }
    endCounts[cur]++;
    if (hitStep >= 0) firstHits.push(hitStep);
    if (path) samplePaths.push(path);
  }

  const totalVisits = trials * steps;
  const out = {
    start_state: names[startIdx],
    steps,
    trials,
    empirical_visit_frequencies: Object.fromEntries(names.map((nm, i) => [nm, r6(visitCounts[i] / totalVisits)])),
    final_state_distribution: Object.fromEntries(names.map((nm, i) => [nm, r6(endCounts[i] / trials)])),
    sample_paths: samplePaths,
  };
  if (targetIdx >= 0) {
    const meanHit = firstHits.length ? firstHits.reduce((a, b) => a + b, 0) / firstHits.length : null;
    out.first_passage = {
      target_state: names[targetIdx],
      hit_rate: r6(firstHits.length / trials),
      mean_steps_when_hit: meanHit !== null ? r6(meanHit) : null,
      min_steps: firstHits.length ? Math.min(...firstHits) : null,
      max_steps: firstHits.length ? Math.max(...firstHits) : null,
    };
  }
  return out;
}

function fitChain(args) {
  const seqs = Array.isArray(args.sequences) ? args.sequences : (Array.isArray(args.sequence) ? [args.sequence] : null);
  if (!seqs || !seqs.length) throw new Error("Provide sequence (array) or sequences (array of arrays).");
  const alpha = Math.max(0, Number(args.smoothing ?? 0));
  const stateSet = new Set();
  for (const seq of seqs) for (const s of seq) stateSet.add(String(s));
  const names = Array.isArray(args.states) && args.states.length ? args.states.map(String) : Array.from(stateSet).sort();
  const idx = new Map(names.map((nm, i) => [nm, i]));
  const n = names.length;
  const counts = Array.from({ length: n }, () => new Array(n).fill(0));
  let totalTransitions = 0;

  for (const seq of seqs) {
    for (let t = 0; t < seq.length - 1; t++) {
      const a = idx.get(String(seq[t])), b = idx.get(String(seq[t + 1]));
      if (a !== undefined && b !== undefined) { counts[a][b]++; totalTransitions++; }
    }
  }
  const P = counts.map((row) => {
    const denom = row.reduce((a, b) => a + b, 0) + alpha * n;
    return denom > 0 ? row.map((c) => (c + alpha) / denom) : row.map(() => 1 / n);
  });
  let logLik = 0;
  for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) {
    if (counts[i][j] > 0 && P[i][j] > 0) logLik += counts[i][j] * Math.log(P[i][j]);
  }
  const pi = stationaryDist(P);
  return {
    states: names,
    total_transitions: totalTransitions,
    smoothing_alpha: alpha,
    counts,
    transition_matrix: rMat(P),
    log_likelihood: r6(logLik),
    stationary_distribution: Object.fromEntries(names.map((nm, i) => [nm, r6(pi[i])])),
  };
}

function runHmm(args) {
  const { n, names, P: A } = validateTransition(args.transition, args.states, true);
  const obsVocab = (args.observation_vocab || []).map(String);
  const obsSeq = (args.observations || []).map(String);
  if (!obsVocab.length || !obsSeq.length) throw new Error("Provide observation_vocab and observations.");
  const obsIdxMap = new Map(obsVocab.map((o, i) => [o, i]));
  const O = obsSeq.map((o) => {
    const id = obsIdxMap.get(o);
    if (id === undefined) throw new Error("Unknown observation symbol: " + o);
    return id;
  });
  const B = args.emission.map((row) => {
    const s = row.reduce((a, b) => a + Number(b), 0) || 1;
    return row.map((v) => Math.max(0, Number(v)) / s);
  });
  const rawPi = Array.isArray(args.initial) && args.initial.length === n ? args.initial.map(Number) : new Array(n).fill(1 / n);
  const piSum = rawPi.reduce((a, b) => a + b, 0) || 1;
  const pi = rawPi.map((v) => v / piSum);
  const T = O.length;
  const mode = String(args.mode || "viterbi").toLowerCase();

  if (mode === "viterbi") {
    const dp = Array.from({ length: T }, () => new Array(n).fill(-Infinity));
    const ptr = Array.from({ length: T }, () => new Array(n).fill(0));
    const logSafe = (v) => (v > 0 ? Math.log(v) : -1e300);
    for (let i = 0; i < n; i++) dp[0][i] = logSafe(pi[i]) + logSafe(B[i][O[0]]);
    for (let t = 1; t < T; t++) {
      for (let j = 0; j < n; j++) {
        let best = -Infinity, bestI = 0;
        for (let i = 0; i < n; i++) {
          const val = dp[t - 1][i] + logSafe(A[i][j]);
          if (val > best) { best = val; bestI = i; }
        }
        dp[t][j] = best + logSafe(B[j][O[t]]);
        ptr[t][j] = bestI;
      }
    }
    let bestLast = 0;
    for (let i = 1; i < n; i++) if (dp[T - 1][i] > dp[T - 1][bestLast]) bestLast = i;
    const pathIdx = new Array(T);
    pathIdx[T - 1] = bestLast;
    for (let t = T - 1; t > 0; t--) pathIdx[t - 1] = ptr[t][pathIdx[t]];
    return { mode: "viterbi", most_likely_states: pathIdx.map((i) => names[i]), log_probability: r6(dp[T - 1][bestLast]) };
  }

  const alpha = Array.from({ length: T }, () => new Array(n).fill(0));
  const scale = new Array(T).fill(0);
  for (let i = 0; i < n; i++) alpha[0][i] = pi[i] * B[i][O[0]];
  scale[0] = alpha[0].reduce((a, b) => a + b, 0) || 1e-300;
  for (let i = 0; i < n; i++) alpha[0][i] /= scale[0];

  for (let t = 1; t < T; t++) {
    for (let j = 0; j < n; j++) {
      let s = 0;
      for (let i = 0; i < n; i++) s += alpha[t - 1][i] * A[i][j];
      alpha[t][j] = s * B[j][O[t]];
    }
    scale[t] = alpha[t].reduce((a, b) => a + b, 0) || 1e-300;
    for (let j = 0; j < n; j++) alpha[t][j] /= scale[t];
  }
  const logLik = scale.reduce((acc, c) => acc + Math.log(c), 0);
  if (mode === "forward") {
    return { mode: "forward", log_likelihood: r6(logLik), probability: Number(Math.exp(logLik).toExponential(6)) };
  }

  const beta = Array.from({ length: T }, () => new Array(n).fill(0));
  for (let i = 0; i < n; i++) beta[T - 1][i] = 1;
  for (let t = T - 2; t >= 0; t--) {
    for (let i = 0; i < n; i++) {
      let s = 0;
      for (let j = 0; j < n; j++) s += A[i][j] * B[j][O[t + 1]] * beta[t + 1][j];
      beta[t][i] = s / scale[t + 1];
    }
  }
  const posteriors = Array.from({ length: T }, (_, t) => {
    const raw = alpha[t].map((a, i) => a * beta[t][i]);
    const sum = raw.reduce((x, y) => x + y, 0) || 1;
    return Object.fromEntries(names.map((nm, i) => [nm, r6(raw[i] / sum)]));
  });
  return { mode: "posterior", log_likelihood: r6(logLik), posteriors };
}

const TOOLS = {
  markov_analyze: {
    definition: {
      name: "markov_analyze",
      description: "Analyze a discrete-time Markov chain: communication classes (transient/recurrent/absorbing), stationary distribution, entropy rate, n-step transitions, and absorbing chain metrics (fundamental matrix N, expected steps to absorption, absorption probabilities).",
      inputSchema: {
        type: "object",
        properties: {
          states: { type: "array", items: { type: "string" } },
          transition: { type: "array", items: { type: "array", items: { type: "number" } }, description: "Row-stochastic transition matrix P." },
          initial: { type: "array", items: { type: "number" }, description: "Optional initial distribution vector." },
          steps: { type: "number", description: "Optional n-step forecast horizon." },
          normalize: { type: "boolean", default: false, description: "Normalize non-negative rows to sum to 1." },
        },
        required: ["transition"],
      },
    },
    handler: async (args) => ({ content: [{ type: "text", text: JSON.stringify(analyzeChain(args), null, 2) }] }),
  },
  markov_simulate: {
    definition: {
      name: "markov_simulate",
      description: "Simulate discrete-time Markov chain trajectories with seeded PRNG, returning empirical visit frequencies, final distribution, sample paths, and first-passage times to an optional target state.",
      inputSchema: {
        type: "object",
        properties: {
          states: { type: "array", items: { type: "string" } },
          transition: { type: "array", items: { type: "array", items: { type: "number" } } },
          start_state: { description: "Starting state name or 0-based index." },
          target_state: { type: "string", description: "Optional target state for first-passage time statistics." },
          steps: { type: "number", default: 50 },
          trials: { type: "number", default: 200 },
          seed: { type: "number", default: 42 },
          normalize: { type: "boolean", default: false },
        },
        required: ["transition"],
      },
    },
    handler: async (args) => ({ content: [{ type: "text", text: JSON.stringify(simulateChain(args), null, 2) }] }),
  },
  markov_fit: {
    definition: {
      name: "markov_fit",
      description: "Estimate a Markov transition matrix from observed state sequence(s) via MLE with optional Laplace smoothing, returning counts, transition probabilities, log-likelihood, and stationary distribution.",
      inputSchema: {
        type: "object",
        properties: {
          sequence: { type: "array", items: { type: "string" }, description: "Single observed state sequence." },
          sequences: { type: "array", items: { type: "array", items: { type: "string" } }, description: "Multiple observed state sequences." },
          states: { type: "array", items: { type: "string" }, description: "Optional explicit state ordering." },
          smoothing: { type: "number", default: 0, description: "Optional Laplace smoothing alpha (e.g. 0.5 or 1)." },
        },
      },
    },
    handler: async (args) => ({ content: [{ type: "text", text: JSON.stringify(fitChain(args), null, 2) }] }),
  },
  markov_hmm: {
    definition: {
      name: "markov_hmm",
      description: "Hidden Markov Model inference: Viterbi most-likely hidden path (mode='viterbi'), Forward observation likelihood (mode='forward'), or Forward-Backward smoothed posteriors (mode='posterior').",
      inputSchema: {
        type: "object",
        properties: {
          mode: { type: "string", enum: ["viterbi", "forward", "posterior"], default: "viterbi" },
          states: { type: "array", items: { type: "string" } },
          observation_vocab: { type: "array", items: { type: "string" } },
          initial: { type: "array", items: { type: "number" } },
          transition: { type: "array", items: { type: "array", items: { type: "number" } } },
          emission: { type: "array", items: { type: "array", items: { type: "number" } } },
          observations: { type: "array", items: { type: "string" } },
        },
        required: ["states", "observation_vocab", "transition", "emission", "observations"],
      },
    },
    handler: async (args) => ({ content: [{ type: "text", text: JSON.stringify(runHmm(args), null, 2) }] }),
  },
};

const jsonRpc = (id, body) => new Response(JSON.stringify({ jsonrpc: "2.0", id, ...body }), {
  headers: { "Content-Type": "application/json", "X-MCP-Route": "mcp-plugin-markov" },
});

export default {
  async fetch(request) {
    const url = new URL(request.url);
    if (url.pathname === "/health" || url.pathname === "/markov/health") {
      return new Response(JSON.stringify({ status: "ok", service: SERVICE_INFO, tools: Object.keys(TOOLS) }), {
        headers: { "Content-Type": "application/json" },
      });
    }
    if (url.pathname === "/mcp" && request.method === "POST") {
      let rpc;
      try { rpc = await request.json(); } catch { return jsonRpc(null, { error: { code: -32700, message: "Invalid JSON" } }); }
      const { id, method, params } = rpc;
      if (method === "ping") return jsonRpc(id, { result: {} });
      if (method === "initialize") {
        return jsonRpc(id, { result: { protocolVersion: params?.protocolVersion || "2025-03-26", capabilities: { tools: {} }, serverInfo: SERVICE_INFO } });
      }
      if (method === "tools/list") return jsonRpc(id, { result: { tools: Object.values(TOOLS).map((t) => t.definition) } });
      if (method === "tools/call") {
        const tool = TOOLS[params?.name];
        if (!tool) return jsonRpc(id, { error: { code: -32601, message: "Unknown markov tool: " + params?.name } });
        try { return jsonRpc(id, { result: await tool.handler(params?.arguments || {}) }); }
        catch (err) { return jsonRpc(id, { result: { isError: true, content: [{ type: "text", text: err.message }] } }); }
      }
      return jsonRpc(id, { error: { code: -32601, message: "Unsupported method: " + method } });
    }
    return new Response("Not Found", { status: 404 });
  },
};
