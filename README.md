# mcp-plugin-markov

1-click Cloudflare Workers plugin for [mcp-core](https://github.com/mdesenfants/mcp-core): zero-dependency pure-JS discrete-time Markov chain (DTMC) and Hidden Markov Model (HMM) engine with Tarjan SCC classification, absorbing chain analysis (`N`, `B`, expected steps), seeded simulation, MLE fitting, and Viterbi/Forward/Forward-Backward inference.

[![Deploy to Cloudflare](https://deploy.workers.cloudflare.com/button)](https://deploy.workers.cloudflare.com/?url=https://github.com/mdesenfants/mcp-plugin-markov)

## Why It Exists (LLM Guardrail)

LLMs guess steady-state distributions, absorption times, and hidden-state paths. This plugin computes exact matrix powers, fundamental matrices, and Viterbi/forward-backward inference.

## MCP Tools & Examples

- `markov_analyze` — `{"states":["ok","fail"],"transition":[[0.9,0.1],[0.4,0.6]],"steps":10}`
- `markov_simulate` — `{"states":["a","b"],"transition":[[0.7,0.3],[0.2,0.8]],"target_state":"b","trials":200}`
- `markov_fit` — `{"sequence":["s0","s1","s1","s0","s1"],"smoothing":0.5}`
- `markov_hmm` — `{"mode":"viterbi","states":["H","L"],"observation_vocab":["up","dn"],"transition":[[0.7,0.3],[0.4,0.6]],"emission":[[0.8,0.2],[0.3,0.7]],"observations":["up","dn","up"]}`

## Endpoints

| Endpoint | Purpose |
| :--- | :--- |
| `POST /mcp` | MCP JSON-RPC 2.0 endpoint |
| `GET /markov/health` | Service health & tool inventory |
| `GET /.well-known/mcp-plugin.json` | Auto-discovery manifest for `mcp-core` |
| `POST /register` | Explicitly register with `CORE_ROUTER_URL` |
