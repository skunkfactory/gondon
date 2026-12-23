# Gondon

pi-inspired harness for tokenmaxxing

The whole thing is one binary with an embedded SQLite database and a web GUI. There is no Redis, Kafka, or external vector DB.

```
                 ┌──────────── web GUI (embedded) ────────────┐
                 │ dashboard · agents · chat · goals · memory │
                 └──────────────── HTTP + WebSocket ──────────┘
                                     │
  user ──chat──▶ orchestrator (strong model) ──spawn_agents──▶ subagents (cheap models)
                     │    ▲                                     │   │   │
                     │    └──── results / help / progress ──────┘   │   │
                     ▼                                              ▼   ▼
              goal hierarchy ◀── deps / deadlines / retries    IRC bus  shared memory
                     │                                         (DM, #chan, *)  (vector+FTS)
                     └──────── scheduler: bounded workers, fair across hierarchies ───────┘
                                              │
                                 SQLite (WAL, batched single writer)
```

## Quick start

```sh
cargo build --release

# 1. Config: copy the example and point it at your providers
./target/release/gondon example-config > gondon.toml
$EDITOR gondon.toml

# 2. Run (API keys come from the env vars named in the config)
OPENROUTER_API_KEY=... ANTHROPIC_API_KEY=... ./target/release/gondon serve
# → http://127.0.0.1:7777
```

Type a goal into the **Orchestrator** tab. `serve` refuses to start without a config, so you can never end up on the benchmark model by accident.

Command-line options:

| Command | Purpose |
|---|---|
| `gondon serve [--config gondon.toml] [--bind host:port]` | Run the orchestrator, API, and GUI |
| `gondon bench [--agents 10,100,250,500,1000] [--latency-ms 200] [--max-active 256]` | Benchmark framework overhead with the scripted model |
| `gondon example-config` | Print an annotated example config |

### Platforms

| | macOS | Linux | Windows |
|---|---|---|---|
| Builds and runs | yes | yes | yes (native `.exe`; or WSL2) |
| `shell` runs | `sh -c` | `sh -c` | Git-for-Windows `sh` if on `PATH`, else PowerShell (reported in the result's `shell` field) |
| `shell` OS sandbox | `sandbox-exec` | `bwrap` if installed | built in (`job+low-integrity`), see below |
| Writes outside workspace | blocked | blocked | blocked |
| Network off unless `shell_network` | yes | yes | no (needs admin/AppContainer) |
| Kill on timeout/cancel | whole descendant tree | whole descendant tree | job object (kill-on-close, no breakaway) |

**Windows sandbox** (`src/sandbox_win.rs`; stock Win32 APIs, no admin rights, no drivers). `gondon.exe __sandbox <program> <args…>` wraps the shell the same way `sandbox-exec` does on macOS:
- **Restricted token:** every privilege except SeChangeNotify is removed, Administrators is made deny-only, and the integrity level is lowered to **Low**. Mandatory integrity control then blocks writes to anything not labelled Low: the user profile, Program Files, most of the registry, and every normal process, so it can't inject code or send input to their windows.
- **Workspace label:** the workspace is labelled Low (`S:(ML;OICI;NW;;;LW)`, inherited by new files). `TEMP`/`TMP` point at `workspace\.gondon-tmp`, which makes the workspace the only writable tree. Reads are not restricted, matching macOS.
- **Job object:** the command starts suspended, joins a job, then resumes. The job has kill-on-close, allows no breakaway, and sets UI limits: no clipboard, desktop switching, global atoms, shutdown or system settings. Killing the launcher kills everything the command started.
- **Fails closed:** if the workspace can't be labelled, the tool returns an error and does not run unsandboxed. Set `shell_sandbox = false` to opt out.

Cross-compile a Windows binary from macOS or Linux with `rustup target add x86_64-pc-windows-gnu` and mingw-w64, then `cargo build --release --target x86_64-pc-windows-gnu`. CI runs the full test suite on all three platforms (`.github/workflows/ci.yml`).

### Minimal config (any OpenAI-compatible gateway)

```toml
bind = "127.0.0.1:7777"

[models]
orchestrator = "gw/big-model"        # "provider/model"
subagent     = "gw/cheap-model"

[models.tiers]                        # spawn_agents(complexity = low|medium|high)
high = "gw/big-model"

[[providers]]
name = "gw"
kind = "openai"                       # openai | anthropic | scripted
base_url = "https://example.com/v1"
api_key_env = "GW_KEY"
max_concurrency = 32                  # simultaneous requests, independent of agent count

[providers.models."big-model"]
context_tokens = 1000000
max_output_tokens = 262144
extra = { reasoning_effort = "low" }  # merged into every request body

[limits]
max_active = 64      # agents running a turn at once
max_agents = 1000    # live agents
max_depth = 6        # subagents may spawn down to this depth
max_children = 32    # per subagent
max_turns = 0        # 0 = unlimited

[tools]
shell_orchestrator = "allow"          # allow | ask (approve in GUI) | deny
shell_subagent = "ask"
```

See `gondon.example.toml` for every option: failover chains, pricing, sandbox and network policy, fetch limits, mailbox size, and embedding model.

## How it works

### Virtual agents
An agent is a record plus a mailbox. It is not a thread or a long-running task. It uses CPU only while a scheduler worker runs **one turn** for it:

```
drain mailbox → build context → model call (streaming) → run tool calls in parallel → requeue | sleep | finish
```

- Idle agents keep no conversation in RAM. History lives in SQLite and is loaded when the agent wakes.
- Status distinguishes `idle`, `blocked` (waiting on dependencies), `runnable` (queued), `executing`, `awaiting_model`, `awaiting_tool`, `waiting` (asleep until mail arrives), and `completed`/`failed`/`cancelled`.
- Three independent limits:
  1. **logical agents** (`max_agents`)
  2. **executing turns** (`max_active`, a semaphore)
  3. **in-flight model requests** (`max_concurrency` per provider)

  1,000 agents do not mean 1,000 HTTP requests.

### Scheduler
A tokio dispatcher takes one permit per running turn. The run queue uses stride scheduling across hierarchies: each direct child of the orchestrator roots one hierarchy, so one large subtree cannot starve the others. Within a hierarchy, higher priority runs first, then FIFO. `max_active` can be resized at runtime from the GUI.

### Waking rules
These keep model calls bounded:
- DMs, help requests, steering, and channel posts wake a sleeping agent.
- Progress reports never wake anyone.
- A parent sleeping on children wakes **once**, when the last child reports. If more than 20 results arrive together, they are condensed into one summary list.
- Mailboxes are bounded (`mailbox_capacity`). Peer mail is rejected when a mailbox is full, and the sender gets the rejection. Results, steering and system mail are never dropped.
- `wait(seconds)` lets any agent supervise actively. It ends the turn and sleeps; the agent wakes early under the rules above, or when the timer fires with a status report of its whole subtree (status, progress, turns and activity of every descendant). Any earlier wake cancels the pending timer, so it never costs an extra model call.

### Goals
Every spawned agent owns a goal in a recursive tree. Each goal has completion criteria, priority, progress, an optional deadline, and dependencies.
- Agents with unfinished dependencies start `blocked`. When the dependencies complete, their results are delivered as mail.
- Cycles are rejected, and so are dependencies on an ancestor (which would deadlock).
- Failure propagation:
  - A retryable failure (model error, turn budget) restarts the goal with a fresh conversation and a note about what went wrong, up to `max_retries`.
  - A final failure notifies the parent, fails dependent goals, and cancels the agent's subtree.
- Deadlines are checked every second.

### Messaging (IRC-style)
`send_message(to=…)` accepts an agent id, `parent`, `#channel`, or `*` (broadcast, orchestrator only). Kinds are `dm`, `help`, `handoff`, `status`, `progress`, and `announce`.
- Every agent joins `#general`. Agents can `join_channel`/`leave_channel` with topics.
- `list_agents` does filtered discovery (status, text, parent), so the registry is never dumped into context.
- All mail is persisted and visible in the Comms tab.

### Shared memory
- **Entries** carry kind, title, content, tags, source agent, goal, confidence, and status (`unverified`, `verified`, `disputed`, `superseded`).
- **Search** is hybrid. Cosine similarity over a flat in-RAM index of normalised vectors is fused with SQLite FTS5 bm25 rank. Filters are kind, tag, and source agent.
- **Embeddings** are local:
  - A [Model2Vec](https://github.com/MinishLab/model2vec) static model (`memory.model_dir` pointing at `model.safetensors` + `tokenizer.json`, e.g. `potion-base-8M`).
  - Or a built-in hashed n-gram embedder that needs no download. It captures lexical and morphological overlap, not deep semantics.
  - Requests are batched on the blocking pool. Stored vectors are reused on restart and re-embedded only when the embedder changes.
- **Deduplication:** an exact content hash, plus near-duplicate rejection (cosine ≥ `dedup_threshold`, same kind). Either returns the existing id.
- **Review:** `memory_review` verifies or disputes an entry with a note. Corrections are published with `supersedes=id`, so provenance is preserved.
- **Retention:** optional. Unverified entries are purged by age or count. Verified entries are kept.

### Tools
Tools are exposed according to permission bits. Children can only narrow their parent's permissions.

| Tool | Notes |
|---|---|
| `spawn_agents` | Batch spawn with objective, criteria, complexity tier or model, priority, `depends_on`, deadline, channels, permissions |
| `list_agents`, `agent_info` | Discovery and inspection. Ancestors can read a descendant's recent conversation |
| `send_message`, `join_channel`, `leave_channel`, `list_channels` | IRC bus |
| `report_progress`, `complete_task`, `fail_task` | Goal lifecycle, subagents only (the orchestrator has no goal and can never end itself); results are structured JSON |
| `wait` | Timed sleep for supervision; wakes with a subtree status report (see Waking rules) |
| `memory_publish`, `memory_search`, `memory_get`, `memory_review` | Shared knowledge |
| `shell` | Runs in the workspace with a scrubbed env and a timeout; on timeout or cancel the whole process tree is killed, including descendants that moved to their own process group (`timeout`, `setsid`). Output is capped. **Sandboxed** on macOS (`sandbox-exec`: writes only to the workspace and tmp, network off unless `shell_network`), on Linux (`bwrap` if installed), and on Windows (job object + low-integrity token; see Platforms) |
| `read_file`, `write_file`, `list_dir`, `delete_file` | Confined to the workspace; symlinks and `..` escapes are rejected |
| `web_search` | Tries **Exa**, then **Tavily** (keyless), then **DuckDuckGo** and returns the first provider with results. Returns `{query, provider, results:[{title, url, snippet}]}`, snippets clipped to ~500 chars. A provider that refuses (429/403) is skipped for a cooldown (its `Retry-After`, else 10 min for 429 / 60 min for 403) instead of being retried; successful results are cached 1 h (max 500 entries) so repeated searches do not burn the free allowance. 3 searches at a time across all agents. If every provider fails the error names each one and points at `fetch_url` |
| `fetch_url` | Readable-text extraction (main/article, drops nav/scripts) plus links. SSRF guard: private, loopback, link-local and CGNAT addresses are blocked, DNS is pinned to the vetted address, every redirect is re-checked, and size is capped |
| `interrupt_agent`, `terminate_agent` | Supervisors only, and only within the caller's subtree |
| `set_priority`, `update_goal` | Orchestrator only |

Tool calls whose policy is `ask` pause until you approve or reject them in the GUI.

**Adding a tool:** implement `tools::Tool`: name, description, JSON schema, permission bit, idempotency, timeout, and an `async fn call`. Then register it in `ToolRegistry`. The runtime needs no changes.

### Models
Two providers are implemented, both streaming with tool calls:

| Provider | Covers |
|---|---|
| `openai` | Any OpenAI-compatible `/chat/completions`: OpenAI, OpenRouter, Groq, vLLM, llama.cpp, Ollama, gateways |
| `anthropic` | Messages API |

- **Routing:** each provider has its own concurrency semaphore, timeout, and exponential-backoff retries on 429/408/5xx and network errors. Failover chains are configured with `models.failover`.
- **Accounting:** token usage and cost are tracked per agent and globally.
- **Reasoning:** streamed live to the GUI as `[thinking]` and never stored in history. If a reasoning model burns its whole output budget and returns nothing, the agent is told and the turn is retried instead of ending silently.
- **Per-agent model choice:** the `model` override, otherwise the `complexity` tier, otherwise the subagent default.

### Persistence and recovery
Everything is stored in `data_dir/gondon.db`: agents, conversations, goals, mail, knowledge with embeddings, tool runs, memory events, and chat.
- **Writes:** one writer thread batches up to 2,048 operations per transaction. The queue is bounded, so writers apply backpressure.
- **Reads are read-your-writes:** every async read first waits for writes queued before it to commit, so an agent that wakes right after its history was evicted, or a search right after a publish, always sees the latest data.
- **Restart:**
  1. The registry, goals, and channels are rebuilt.
  2. Agents that were mid-turn are re-queued.
  3. In the last assistant turn, a tool call that has no result is **re-run only if the tool is idempotent** (reads, searches, fetches). Otherwise the agent gets an error result telling it to verify state before retrying, so a `write_file` or `shell` is never silently re-run.
  4. Running tool records are marked `interrupted`.

### Web GUI
Plain HTML, CSS, and vanilla JS (`web/`), embedded with `include_str!`. There is no build step.

| Tab | Contents |
|---|---|
| Dashboard | Counts by status, scheduler load, CPU/RSS, models, tokens/cost, live event feed |
| Agents | Virtualised, server-paged list with filters. Detail panel: objective, result, parent/children, live token and reasoning stream, conversation (paged from SQLite on demand), tool runs, mail. Interrupt, terminate, steer, set priority |
| Orchestrator | Chat, pending approvals, live limit editing |
| Goals | Collapsible tree with progress, dependencies, assigned agents, editable priority |
| Memory | Search with provenance; live publish, search, and review events |
| Comms | Channels and the message stream, filterable by channel or agent |

Live updates come over one WebSocket. Token deltas are sent only for the agent you have open.

## MCP servers and the browser

Gondon has an [MCP](https://modelcontextprotocol.io) *client*: it can launch local MCP servers as child processes and expose every tool they announce to agents as ordinary Gondon tools. That is how agents get a **real browser** (Playwright) instead of only `fetch_url`.

**It is off by default.** With no `[[mcp]]` block in the config, no process is spawned, no tools are added, and nothing changes: `web_search` and `fetch_url` remain the only way to reach the web.

```toml
[[mcp]]
name = "browser"                       # tool prefix: browser__browser_navigate, ...
command = "npx"
args = ["-y", "@playwright/mcp", "--headless", "--isolated", "--browser", "chromium",
        "--no-sandbox", "--image-responses", "omit", "--output-dir", "/tmp/playwright-mcp"]
per_agent = true                       # each agent gets its own browser process/session
```

Every key:

| Key | Default | Meaning |
|---|---|---|
| `name` | — (required) | Server name, used as the tool prefix (`browser__…`). Must be unique |
| `command` | — (required) | Executable to spawn (`npx`, `node`, `/usr/local/bin/some-mcp-server`) |
| `args` | `[]` | Arguments passed to `command` |
| `per_agent` | `true` | `true`: every agent gets its own child process (own browser, own cookies, sessions capped by `max_sessions`). `false`: one process per server, shared by all agents and serialised behind a mutex. Use `false` for stateless servers |
| `roles` | `["any"]` | Which roles see the tools: `any`, `orchestrator`, `subagent` |
| `max_sessions` | `0` (inherit `mcp_max_sessions`, itself `16`) | Cap on concurrent agent sessions of this server. Beyond it a call fails with `browser busy: N sessions in use, retry later` instead of overloading the machine |
| `idle_timeout_s` | `600` | A session idle this long is reaped and its child killed; the next call respawns it. `0` = never reap |
| `call_timeout_s` | `120` | Per tool call. The tool's own Gondon timeout is `call_timeout_s + 5`, so the MCP error, not a generic timeout, reaches the model |
| `start_timeout_s` | `20` | Spawn + `initialize` handshake + `tools/list` |
| `include` | unset (all) | Explicit allow-list of tool names from `tools/list` to expose, e.g. `["browser_navigate", "browser_snapshot", "browser_click"]` |
| `env` | `{}` | Extra environment variables for the child, merged over the inherited environment |

One top-level key sets the default cap for all servers: `mcp_max_sessions = 16` (a per-server `max_sessions` overrides it).

### Tool naming and schemas

Tools are registered as `<server>__<tool>`, so the Playwright server's tools appear as `browser__browser_navigate`, `browser__browser_snapshot`, `browser__browser_click`, `browser__browser_type`, `browser__browser_wait_for`, `browser__browser_close`, …

Their JSON schemas are **not** hard-coded: they are taken verbatim from the server's `tools/list` response at startup and handed to the model unchanged. That means a different server (or a newer Playwright version with renamed fields, e.g. `target` instead of `ref`) just works — the model always sees the arguments the server actually accepts. Adding a server adds tools to the registry dynamically; the tool framework itself is untouched.

### Agent workflow

```
browser__browser_navigate  { "url": "https://example.com" }
browser__browser_snapshot  {}                       → accessibility YAML: - button "Go" [ref=e3]
browser__browser_click     { "element": "Go", "target": "e3" }
browser__browser_snapshot  {}                       → the page after the click
```

Rules that make this work reliably:

- **Snapshot after every navigation or click.** `browser_navigate` returns the URL and a pointer to a snapshot file; the tree itself comes from `browser_snapshot`. Element refs (`[ref=eN]`) belong to the *latest* snapshot only — after the DOM changes the old refs are stale, so always re-snapshot before the next click.
- **Refs are not selectors.** Pass the ref from the snapshot in the tool's ref field (Playwright MCP calls it `target`), together with a human description of the element (`element`).
- **No screenshots in the reasoning loop.** Gondon's models are text-only, so image content is replaced by `[image omitted: model is text-only]`. The accessibility snapshot is the observation channel; pass `--image-responses omit` to avoid paying for screenshots at all.
- **Sessions live as long as the agent.** With `per_agent = true` each agent gets one browser that is reused across its tool calls and its turns, so it can navigate, park, and come back to the same tabs. It is closed when the agent completes, fails or is terminated (and by the idle timeout); `browser__browser_close` closes it explicitly. Browsers are heavy — do not hoard them.

Prompt guidance describing exactly this is appended to orchestrator and subagent system prompts only when at least one `[[mcp]]` server is configured.

### Troubleshooting

- **`browser__*` tools are missing.** The server failed to start; Gondon logs `mcp server unavailable; continuing without it` and boots normally without its tools. Run the `command`/`args` by hand (`npx -y @playwright/mcp --version`) to see the error. An MCP server can never prevent startup, and it never blocks other tools.
- **Chromium is not installed.** Playwright launches browsers from `PLAYWRIGHT_BROWSERS_PATH` (default `~/.cache/ms-playwright` on Linux, `~/Library/Caches/ms-playwright` on macOS). If your browsers live elsewhere (e.g. a container image with `/ms-playwright`), set it — globally or per server via `env = { PLAYWRIGHT_BROWSERS_PATH = "/ms-playwright" }`. Install with `npx playwright install chromium`.
- **`No usable sandbox!` in containers.** Pass `--no-sandbox` (already in the example) when running as root or without user namespaces.
- **`browser busy: N sessions in use`.** Raise `max_sessions`, or give fewer agents browser access via `roles`.

### Search providers and the Exa spend cap

`web_search` needs no API key. It asks Exa's free public MCP endpoint first, then Tavily's keyless
mode, then the DuckDuckGo HTML endpoint, and returns the first provider that produces results.

Set **`EXA_API_KEY`** to use the paid Exa REST API instead of the public one (better results, and it
meters spending):

| Env | Default | Meaning |
|---|---|---|
| `EXA_API_KEY` | unset | When set and non-empty, Exa is called via `POST https://api.exa.ai/search` (`type: "lite"`, `contents.highlights`, at most 10 results) instead of the free MCP endpoint |
| `EXA_DAILY_USD` | `1.00` | Hard daily spend cap in USD (UTC day). Invalid or negative values fall back to the default; **`0` disables the paid API** |

Spending is tracked in `<data_dir>/exa_spend.json` (`{"day":"YYYY-MM-DD","usd":x,"searches":n}`,
written atomically next to `gondon.db`, **not** in the workspace) so a restart does not reset the
day. The cost of a search is reserved *before* the request and corrected from the `costDollars.total`
Exa reports afterwards, so three concurrent searches cannot overshoot the cap. When the cap is
reached, Exa is skipped with `exa daily limit reached ($x of $y)` and the search falls through to
Tavily. HTTP 401 (`exa rejected the API key`) or 402 (out of credit) puts Exa on a one-hour cooldown.

The key is never written to logs, tool output, prompts or Debug output, and the agent `shell` tool
runs with a cleared environment, so it cannot read `EXA_API_KEY` either.

## Benchmarks

`gondon bench` drives the **real** runtime with the scripted provider: a deterministic in-process stand-in for a model that calls the real tools, messaging, memory, and persistence paths. It measures framework overhead, not LLM quality.

Each worker runs 3 turns:
1. publish a finding + search memory + discover peers
2. report progress + DM a peer
3. complete

Measured on an Apple M5 (10 cores, 16 GB, macOS), release build, 200 ms simulated model latency, `max_active` 256:

| agents | spawn/s | run (s) | turns | CPU % | peak RSS MiB | dispatch p50 / p99 | mail send/s | mail p99 | memory search p50 / p99 | DB writes/s | recovery |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 10 | 28,460 | 1.03 | 33 | 2 | 23.6 | 8 µs / 128 µs | 1.15 M | 4 µs | ≤4.1 ms / ≤4.1 ms | 687 | 5 ms |
| 100 | 84,237 | 1.25 | 304 | 12 | 71.6 | 4 µs / 128 µs | 1.43 M | 2 µs | ≤4.1 ms / ≤4.1 ms | 3,895 | 6 ms |
| 250 | 96,826 | 1.25 | 754 | 25 | 102.6 | 8 µs / 64 µs | 1.52 M | 2 µs | ≤4.1 ms / ≤4.1 ms | 10,522 | 10 ms |
| 500 | 94,550 | 2.06 | 1,504 | 44 | 137.6 | 8 µs / 1.05 s | 1.51 M | 2 µs | ≤4.1 ms / ≤4.1 ms | 14,039 | 10 ms |
| 1,000 | 76,951 | 3.28 | 3,004 | 69 | 175.3 | 16 µs / 2.10 s | 1.52 M | 2 µs | ≤4.1 ms / ≤4.1 ms | 16,520 | 15 ms |

How to read the table:
- Latencies are log2-histogram bucket upper bounds.
- **Dispatch p99 at 500 and 1,000 agents is queueing, not overhead.** With `max_active` 256, the agents beyond 256 wait for a free worker by design.
- Memory search runs over ~5,000–6,000 entries with the hashed embedder. FTS fusion dominates its latency.
- Recovery is the time to reopen the database and rebuild all state.
- Per-idle-agent memory was also measured, but RSS sampling was too noisy (0.7–43 KiB per agent) to quote as a single number.
- The event-bus capacity column was added after this run and has no numbers yet.
- Real runs are bounded by provider latency and rate limits, not by Gondon.

Reproduce with `./target/release/gondon bench`.

## Layout

```
src/
  main.rs        CLI
  runtime.rs     lifecycle, turn step, mail delivery and wakeups, completion/failure propagation, recovery
  scheduler.rs   run queue (stride fairness + priority), bounded dispatcher, latency histogram
  agent.rs       agent record, status, permissions, registry
  goals.rs       goal tree, dependency validation (cycles, ancestors)
  irc.rs         mail, kinds, channels
  memory/        knowledge pool, flat vector index + FTS5, embedders (Model2Vec, hashed)
  model/         provider trait, router (concurrency, retries, failover, cost), openai, anthropic, scripted, SSE
  tools/         tool trait and registry; agent, memory, fs, shell, web, mcp tools
  mcp.rs         MCP client: child processes, JSON-RPC 2.0 framing, per-agent sessions, content conversion
  store.rs       SQLite schema, batched writer
  api.rs         REST + WebSocket, process stats
  prompts.rs     orchestrator/subagent system prompts
  bench.rs       benchmark harness
web/             GUI (index.html, app.js, style.css)
```

## Design notes and trade-offs

- **Pi concepts carried over:**
  - The turn loop (prompt → stream → parallel tool execution → tool results → continue).
  - Steering messages injected between turns (here, the mailbox drained at the start of each turn).
  - Provider-agnostic streaming that reports failures through the result instead of panicking.
  - Pre-execution tool gating (permission, policy, and approval checks).
  - Typed tool schemas.

  **Redesigned for Rust:** agents are scheduled data rather than objects with their own loops; persistence and recovery live in the core; tools are trait objects behind a permission-filtered, cached spec list.
- **Flat vector index instead of HNSW:** at this scale an exact brute-force scan is a few milliseconds, uses no extra memory for graph structure, and has no recall loss. An ANN index (e.g. `hnsw_rs`) can be swapped in behind `Memory` if the pool grows into the millions.
- **SQLite with one writer thread:** keeps write transactions serial without lock contention. Reads use a separate WAL connection.
- **Vanilla JS GUI:** zero build tooling and about 1,100 lines. The interface is information-dense, not component-heavy.
- **Single process by design.** Agents are addressed by id, and messaging, scheduling, and storage sit behind small interfaces. Those are the seams a future multi-node version would split along.

## Development

```sh
cargo test --release   # unit + runtime integration tests
cargo clippy --release --all-targets -- -D warnings
./target/release/gondon bench --agents 100

# end-to-end MCP: real Playwright + Chromium (needs npx and an installed Chromium; slow)
cargo test -- --ignored playwright --nocapture
```

The integration tests in `src/tests.rs` drive the real runtime (scheduler, mailboxes, goals, tools, SQLite) with a scriptable fake model. They cover:
- a parent waking once for all its children's results;
- dependency hand-off, and failure propagation to dependents;
- retries with a fresh history, and final failure reporting;
- empty and length-capped model replies;
- `wait` timers, and early wakes cancelling them;
- mailbox backpressure and spawn limits;
- crash recovery that doesn't re-run side-effecting tools;
- shell cwd and timeout kill, including process-group escapes;
- file-tool confinement;
- memory dedup, supersede and search.

The `#[ignore]`d tests in `src/mcp_e2e.rs` drive a real Playwright MCP server end to end: navigate a `data:` URL, snapshot, click a button by `[ref=eN]`, snapshot again to confirm the click landed, and render a real public page. They are excluded from the default run because they need `npx`, Chromium, and the network.

Unit tests cover scheduler fairness and priority, context trimming, workspace path confinement, SSRF ranges, search provider parsers (Exa SSE/plain JSON, Tavily, DDG) and their fallback/cooldown/cache behaviour against a local mock server, HTML extraction, and goal cycle checks. The live search provider test is `#[ignore]`d: `cargo test -- --ignored web_search`.
