# mcp-plugin-markov

1-click Cloudflare Workers plugin for [mcp-core](https://github.com/mdesenfants/mcp-core): zero-dependency pure-JS discrete-time Markov chain (DTMC) and Hidden Markov Model (HMM) engine with Tarjan SCC classification, absorbing chain analysis (`N`, `B`, expected steps), seeded simulation, MLE fitting, and Viterbi/Forward/Forward-Backward inference.

[![Deploy to Cloudflare](https://deploy.workers.cloudflare.com/button)](https://deploy.workers.cloudflare.com/?url=https://github.com/mdesenfants/mcp-plugin-markov)

## MCP Tools

- `markov_analyze` — Communication classes, stationary distribution, entropy rate, n-step matrix, and absorbing chain metrics
- `markov_simulate` — Seeded trajectory simulation and first-passage time statistics
- `markov_fit` — MLE transition matrix estimation with optional Laplace smoothing
- `markov_hmm` — Viterbi decoding, Forward likelihood, and Forward-Backward smoothed posteriors

## Endpoints

| Endpoint | Purpose |
| :--- | :--- |
| `POST /mcp` | MCP JSON-RPC 2.0 endpoint |
| `GET /markov/health` | Service health & tool inventory |
| `GET /.well-known/mcp-plugin.json` | Auto-discovery manifest for `mcp-core` |
| `POST /register` | Explicitly register with `CORE_ROUTER_URL` |
