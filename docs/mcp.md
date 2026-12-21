# Design note: MCP client support (real Playwright browser)

Ready to implement. Gives agents real browser tools (`<server>__browser_navigate`, …) without changing the tool
framework beyond registration. Build/env facts: `NOTES-ORCHESTRATOR.md`.

## 0. Verified ground truth
- `ToolSpec { name: &'static str, description: &'static str, schema: Value }` (`src/model/mod.rs:67`); both providers
  send it verbatim as `{"name": t.name, "description": t.description, "parameters"|"input_schema": t.schema}`.
- `Tool` trait (`src/tools/mod.rs`): `spec(&self) -> &ToolSpec`, `perm(&self) -> u16`, `idempotent(&self) -> bool`,
  `roles(&self) -> Roles` (`Any|Orchestrator|Subagent`, default `Any`), `timeout(&self) -> Duration` (default 60s),
  `async fn call(&self, ctx: ToolCtx, args: Value) -> ToolOut`; `ToolCtx { rt: Arc<Runtime>, agent: Arc<Agent>, cancel: CancellationToken }`.
- `ToolRegistry { tools, by_name: HashMap<&'static str, usize>, cache: DashMap<(u16,bool), Arc<[ToolSpec]>> }`,
  `pub fn register(&mut self, t: Arc<dyn Tool>)` inserts `t.spec().name` and clears the cache.
- `Runtime::open(cfg, scripted) -> anyhow::Result<Arc<Self>>` builds `tools: ToolRegistry::builtin()`; `run_tool()`
  checks `allowed()`, `check_args(spec,args)`, `policy()`, then `tokio::time::timeout(tool.timeout(), tool.call(ctx,args))`
  raced against `cancel`.
- Lifecycle hooks: `complete(&Arc<Agent>, Value)`, `fail(&Arc<Agent>, String, bool)`, `cancel_tree(&Arc<Agent>, &str)`
  (covers `terminate()`, `cancel_descendants()`), `fn sleep(&Agent, Vec<Message>, &str)` (turn end).
- `Config` + sub-structs are `#[serde(default)]`; clip limit is `ToolsCfg.output_chars`; bits `agent::perm::{.., NETWORK=32, ..}`;
  `policy(NETWORK, !orchestrator) == cfg.tools.network_subagent`.

## 1. `src/mcp.rs` (workstream a, sole owner)
```rust
pub struct McpServer {                     // runtime form of config::McpServerCfg
    pub name: String, pub command: String, pub args: Vec<String>, pub env: HashMap<String, String>,
    pub roles: Roles, pub call_timeout_s: u64, pub start_timeout_s: u64, pub idle_timeout_s: u64, // 0 = never reap
}
// framing helpers (pure, unit-tested)
pub fn encode_frame(v: &Value) -> Vec<u8>;                          // v.to_string() + b"\n"
pub fn parse_frame(line: &str) -> Result<Value, FrameError>;        // BadJson(String) | NotObject | MissingId
pub fn rpc_request(id: u64, method: &str, params: Option<Value>) -> Value;      // jsonrpc 2.0, with "id"
pub fn rpc_notification(method: &str, params: Option<Value>) -> Value;         // no "id"
pub fn split_message(v: Value) -> MessageKind;   // Response{id, result: Result<Value, RpcError>} | ServerRequest{id,method,params} | Notification
pub struct RpcError { pub code: i64, pub message: String }

pub struct McpClient {                      // one child: newline-delimited JSON-RPC 2.0 over stdin/stdout
    child: tokio::process::Child,           // .kill_on_drop(true), stdout/stdin piped, stderr inherited
    stdin: tokio::process::ChildStdin,
    pending: Arc<DashMap<u64, oneshot::Sender<Result<Value, RpcError>>>>,
    next_id: AtomicU64, server: Arc<McpServer>, reader: JoinHandle<()>,   // reader routes stdout lines into `pending`
}
impl McpClient {
    pub async fn spawn(server: Arc<McpServer>, ws: &Path) -> Result<Self, String>;
    pub async fn handshake(&mut self) -> Result<(), String>;   // initialize{protocolVersion:"2024-11-05",capabilities:{},clientInfo:{name:"gondon",version}} + notifications/initialized
    pub async fn request(&self, method: &str, params: Value, timeout: Duration, cancel: &CancellationToken) -> Result<Value, String>;
    pub async fn list_tools(&self, timeout: Duration, cancel: &CancellationToken) -> Result<Vec<McpToolInfo>, String>; // tools/list, follows nextCursor
    pub async fn call_tool(&self, tool: &str, args: Value, timeout: Duration, cancel: &CancellationToken) -> Result<CallToolResult, String>;
    pub fn pid(&self) -> Option<u32>;
    pub fn is_dead(&mut self) -> bool;                          // child.try_wait().is_some()
    pub async fn shutdown(self);
}
pub struct McpToolInfo { pub name: String, pub description: String, pub input_schema: Value }
pub struct CallToolResult { pub content: Vec<Content>, pub is_error: bool }
pub enum Content { Text(String), Image { mime: String, data: String }, Resource(Value), Other(String) }
pub fn convert_content(parts: &[Content], is_error: bool, max_chars: usize) -> ToolOut;   // §4

pub struct SessionManager { servers: Vec<Arc<McpServer>>, max_sessions: usize, sessions: DashMap<AgentId, AgentSession> }
pub struct AgentSession { pub clients: HashMap<String, Arc<Mutex<McpClient>>>, pub last_used: AtomicI64 }
impl SessionManager {
    pub fn new(servers: Vec<Arc<McpServer>>, max_sessions: usize) -> Arc<Self>;
    pub async fn client(self: &Arc<Self>, rt: &Arc<Runtime>, agent: &Arc<Agent>, server: &str) -> Result<Arc<Mutex<McpClient>>, String>;
    pub async fn close(&self, agent: AgentId);                  // lifecycle hook entry point
    pub fn close_all_blocking(&self);                           // Drop / restart: drop clients (kill_on_drop)
    pub fn spawn_reaper(self: &Arc<Self>) -> JoinHandle<()>;    // every 30s reap sessions idle > idle_timeout_s
}
```
Rules: spawn env includes `PLAYWRIGHT_BROWSERS_PATH` only if unset (default `/ms-playwright`); `handshake()` bounded by
`start_timeout_s`, error `"mcp server `<name>` failed to start: <stderr tail>"`. Before creating a *new* agent session,
if `sessions.len() >= max_sessions` → `Err(format!("browser busy: {n} sessions in use, retry later"))`; existing agents
always reuse theirs. If `is_dead()` (or a write fails with broken pipe) before a call: respawn + handshake once, retry
once, else `ToolOut::err`. `request()` = `tokio::select!` on the oneshot / `timeout` / `cancel`. Stderr → `tracing::debug!`.

## 2. Registration (`src/tools/mcp.rs`, workstream b)
```rust
pub fn register(reg: &mut ToolRegistry, sm: &Arc<SessionManager>) -> usize;   // spawn each server, tools/list, add tools
pub fn n_tools(reg: &mut ToolRegistry, sm: &Arc<SessionManager>, srv: &Arc<McpServer>, infos: Vec<McpToolInfo>) -> usize;
async fn mcp_call(c: ToolCtx, a: Value) -> ToolOut;   // handler body; tool carries (Arc<SessionManager>, server, tool)
```
Name `format!("{server}__{tool}")` interned **once at startup** with `Box::leak` (same for description) — bounded to
configured servers×tools, never per call. `ToolSpec { name, description, schema: input_schema /* verbatim */ }`;
`perm = perm::NETWORK`; `idempotent = false`; `roles = srv.roles`; `timeout = call_timeout_s + 5` (superset of the inner
call timeout). Handler: `sm.client(&c.rt, &c.agent, srv)` → `call_tool` → `convert_content(&r.content, r.is_error, c.rt.cfg.tools.output_chars)`;
`c.rt.set_activity(&c.agent, format!("browser: {tool}"))`.

## 3. Hook points (workstream b)
1. `src/config.rs`: `Config { .., mcp: Vec<McpServerCfg>, mcp_max_sessions: usize /*4*/ }` + both in `Default`;
   `#[serde(default)] pub struct McpServerCfg { name, command: String, args: Vec<String>, env: HashMap<String,String>,
   roles: Vec<String> /*any|orchestrator|subagent, default any*/, call_timeout_s: u64 /*60*/, start_timeout_s: u64 /*20*/, idle_timeout_s: u64 /*600*/ }`.
2. `Runtime { .., pub mcp: Arc<crate::mcp::SessionManager> }` — empty manager when `cfg.mcp` is empty (default runs unchanged).
   In `open()`, after the struct exists, before `recover()`: `rt.register_mcp().await;` — per server spawn+handshake+`tools/list`
   in `start_timeout_s`; **no `?`**: on failure `tracing::warn!(server, %e, "mcp server unavailable; continuing without it")`
   and skip its tools. `rt.start()` spawns `mcp.spawn_reaper()`.
3. `rt.mcp.close(a.id)` from `complete()`, the terminal branch of `fail()`, after `a.cancel.lock().cancel()` in `cancel_tree()`
   (covers `terminate()`/`cancel_descendants()`), and in `sleep()` (turn end; the browser is reopened lazily). The sync fns
   use `tokio::spawn(rt.mcp.clone().close(id))`; `Drop`/restart uses `close_all_blocking()`.
4. `src/tools/mod.rs`: one line `mod mcp;` (registration is dynamic — nothing added to `ToolRegistry::builtin()`).

## 4. Content conversion
`Text` parts joined by `"\n"` in order; `Image` → `"[image omitted: model is text-only]"` (never base64);
`Resource`/`Other` → `"[<kind> omitted: <uri or first line>]"`; empty → `"(no output)"`; then
`crate::util::clip_note(text, max_chars)`. `is_error` → `ToolOut::err`, else `ToolOut::ok`; always `finish: None`.

## 5. Test plan
- `src/mcp.rs` unit tests (a): frame encode/parse round-trip + bad JSON/array/no-id; `split_message` cases;
  `convert_content` (text+image+resource, clip, isError).
- `src/tests.rs` config tests (c): default `cfg.mcp.is_empty()`; two `[[mcp]]` blocks parse args/env/roles/timeouts;
  bad server (`command = "/nonexistent"`) → `Runtime::open` still succeeds, no tools from it, warning logged.
- `tests/fixtures/mcp_fake.py` (c, python3 stdlib only; `--tools N`, `--hang-call`, `--fail-init`; answers
  `initialize`/`notifications/initialized`/`tools/list`/`tools/call` with text+image content; appends its pid to
  `$GONDON_MCP_PIDFILE`) driven from `src/mcp_tests.rs` with the existing fake `Provider`: two agents calling
  `<server>__echo` → **two distinct pids**; pid gone ≤2s after `complete_task`/`terminate_agent`; `max_sessions=1`
  with two agents → `browser busy: 1 sessions in use, retry later`; `kill -9` the child → next call succeeds with a new
  pid (respawn-once); `--hang-call` → error contains `timed out`.
- e2e (d) `src/mcp_e2e.rs`: `#[tokio::test] #[ignore] async fn playwright_mcp_navigate_and_click()` —
  `McpServer{command:"npx", args:["-y","@playwright/mcp@0.0.88","--headless"]}`, `data:text/html,<button>Go</button>`,
  `browser_navigate` → `browser_snapshot` (expect `button "Go"`) → `browser_click {element:"Go", target:"<ref from snapshot>"}`
  → snapshot again. Run: `cargo test -- --ignored playwright` with `PLAYWRIGHT_BROWSERS_PATH=/ms-playwright`.

## 6. Plan: 4 workstreams, disjoint files, merge a → b → c → d
| # | Files owned | Delivers | Public API others use |
|---|---|---|---|
| a | `src/mcp.rs` | client, sessions, conversion + unit tests | §1 signatures |
| b | `src/config.rs`, `src/tools/mcp.rs`, `src/tools/mod.rs`, `src/runtime.rs` (+`mod mcp;` in `src/main.rs`) | cfg, registration, hooks, warn-not-fail boot | `McpServerCfg`, `Config::{mcp,mcp_max_sessions}`, `tools::mcp::{register,n_tools}` |
| c | `tests/fixtures/mcp_fake.py`, `src/mcp_tests.rs` (+ one `#[cfg(test)] mod mcp_tests;` in `main.rs`), `src/tests.rs` (config tests only) | fake server + integration/config tests | `pub fn fixture_path(name: &str) -> PathBuf` |
| d | `src/mcp_e2e.rs` (+ one `mod` line in `main.rs`), `src/prompts.rs`, `README.md`, `gondon.example.toml` | `#[ignore]` e2e, prompt guidance, docs | — |

(d) prompt guidance, appended only when `!rt.cfg.mcp.is_empty()`: "Browser: `<server>__browser_*` drives a real Chromium
owned by *this* agent. Navigate, then `browser_snapshot`; act on `[ref=eN]` handles (`browser_click` takes
`target: \"eN\"`). Screenshots return `[image omitted: model is text-only]` — prefer the accessibility snapshot. The
browser is closed when your turn ends or your goal completes." Plus a README Tools-table row and an off-by-default
`[[mcp]]` example in `gondon.example.toml`.

Verify: `export RUSTUP_HOME=/home/ubuntu/.rustup; ./scripts/test` (pre-existing fmt/`timeout_kills_descendants`
failures in `NOTES-ORCHESTRATOR.md` stay).
