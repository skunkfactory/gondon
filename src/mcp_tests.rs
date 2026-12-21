// MCP integration tests: the real runtime (scheduler, tools, lifecycle hooks) driving a real child
// process — `tests/fixtures/mcp_fake.py` — through the stdio JSON-RPC client, with the scripted fake
// provider standing in for the model. Kept separate from `src/tests.rs`: the harness below is a minimal
// copy of it (those helpers are private and are not widened for tests).

use crate::agent::{Agent, AgentId, ORCHESTRATOR, Status};
use crate::config::{Config, McpServerCfg, Policy};
use crate::model::{ChatRequest, ChatResponse, DeltaSink, Message, ModelError, Provider, ToolCall};
use crate::runtime::{Runtime, SpawnSpec};
use async_trait::async_trait;
use dashmap::DashMap;
use parking_lot::Mutex;
use serde_json::{Value, json};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant};

const NETWORK: u16 = crate::agent::perm::NETWORK;
const ALL: u16 = crate::agent::perm::ALL;

// -------------------------------------------------------------------------------------------------
// Harness (minimal copy of the private helpers in src/tests.rs).
// -------------------------------------------------------------------------------------------------

/// One model call as seen by a test script.
struct Call<'a> {
    agent: AgentId,
    /// Zero-based index of this call for this agent.
    n: usize,
    msgs: &'a [Message],
}

type Script = dyn Fn(&Call) -> Result<ChatResponse, String> + Send + Sync;

struct Fake {
    script: Box<Script>,
    calls: DashMap<AgentId, usize>,
}

impl Fake {
    fn new(
        script: impl Fn(&Call) -> Result<ChatResponse, String> + Send + Sync + 'static,
    ) -> Arc<Self> {
        Arc::new(Self {
            script: Box::new(script),
            calls: DashMap::new(),
        })
    }

    /// Script for subagents only; the orchestrator just acknowledges whatever it is woken with.
    fn workers(
        script: impl Fn(&Call) -> Result<ChatResponse, String> + Send + Sync + 'static,
    ) -> Arc<Self> {
        Self::new(move |c| {
            if c.agent == ORCHESTRATOR {
                text("ack")
            } else {
                script(c)
            }
        })
    }

    fn calls(&self, id: AgentId) -> usize {
        self.calls.get(&id).map(|c| *c).unwrap_or(0)
    }
}

#[async_trait]
impl Provider for Fake {
    async fn chat(
        &self,
        req: &ChatRequest<'_>,
        _on_delta: DeltaSink<'_>,
    ) -> Result<ChatResponse, ModelError> {
        let Some(Message::System { text }) = req.messages.first() else {
            return Err(ModelError::Fatal("no system prompt".into()));
        };
        let agent: AgentId = text
            .lines()
            .find_map(|l| l.strip_prefix("AGENT_ID:"))
            .and_then(|s| s.trim().parse().ok())
            .unwrap_or(0);
        let n = {
            let mut c = self.calls.entry(agent).or_insert(0);
            *c += 1;
            *c - 1
        };
        (self.script)(&Call {
            agent,
            n,
            msgs: req.messages,
        })
        .map_err(ModelError::Fatal)
    }
}

fn tools(calls: Vec<(&str, Value)>) -> Result<ChatResponse, String> {
    let tool_calls = calls
        .into_iter()
        .enumerate()
        .map(|(i, (name, args))| ToolCall {
            id: format!("c{i}"),
            name: name.into(),
            args,
        })
        .collect();
    Ok(ChatResponse {
        tool_calls,
        ..Default::default()
    })
}

fn text(s: &str) -> Result<ChatResponse, String> {
    Ok(ChatResponse {
        text: s.into(),
        ..Default::default()
    })
}

fn complete(summary: &str) -> Result<ChatResponse, String> {
    tools(vec![("complete_task", json!({"summary": summary}))])
}

/// (tool name, text, is_error) of every tool result in the conversation, in order.
fn tool_texts(msgs: &[Message]) -> Vec<(String, String, bool)> {
    msgs.iter()
        .filter_map(|m| match m {
            Message::Tool {
                name,
                text,
                is_error,
                ..
            } => Some((name.clone(), text.clone(), *is_error)),
            _ => None,
        })
        .collect()
}

/// The text of the `n`-th result of `tool` in this conversation, if any.
fn tool_result(c: &Call, tool: &str, n: usize) -> Option<(String, bool)> {
    tool_texts(c.msgs)
        .into_iter()
        .filter(|(name, _, _)| name == tool)
        .nth(n)
        .map(|(_, text, is_err)| (text, is_err))
}

/// Base64 of a 1x1 transparent PNG (the same payload the fixture returns).
const TINY_PNG: &str = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNkYPhfDwAChwGA60e6kgAAAABJRU5ErkJggg==";

fn test_dir(name: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!(
        "gondon-mcp-test-{name}-{}-{:?}",
        std::process::id(),
        std::thread::current().id()
    ));
    let _ = std::fs::remove_dir_all(&d);
    d
}

/// Resolves `tests/fixtures/<name>` from the crate root (never the cwd).
fn fixture_path(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures")
        .join(name)
}

fn config(dir: &Path) -> Config {
    let mut cfg = Config {
        data_dir: dir.join("data"),
        workspace: dir.join("ws"),
        ..Config::default()
    };
    cfg.tools.shell_orchestrator = Policy::Allow;
    cfg.tools.shell_subagent = Policy::Allow;
    cfg
}

/// File the fake server appends its pid to.
fn pidfile(dir: &Path) -> PathBuf {
    dir.join("mcp.pids")
}

/// A `[[mcp]]` server running the fake fixture with `extra_args`.
fn fake_server(dir: &Path, name: &str, extra_args: &[&str]) -> McpServerCfg {
    let mut args = vec![fixture_path("mcp_fake.py").to_string_lossy().into_owned()];
    args.extend(extra_args.iter().map(|s| s.to_string()));
    let mut env = HashMap::new();
    env.insert(
        "GONDON_MCP_PIDFILE".to_string(),
        pidfile(dir).to_string_lossy().into_owned(),
    );
    McpServerCfg {
        name: name.into(),
        command: "python3".into(),
        args,
        env,
        per_agent: true,
        roles: vec!["any".into()],
        max_sessions: 0,
        idle_timeout_s: 600,
        call_timeout_s: 10,
        start_timeout_s: 10,
        include: None,
    }
}

/// Config with exactly one fake server named `fake` (`tweak` runs last).
fn mcp_config(dir: &Path, extra_args: &[&str], tweak: impl FnOnce(&mut Config)) -> Config {
    let mut cfg = config(dir);
    cfg.mcp = vec![fake_server(dir, "fake", extra_args)];
    tweak(&mut cfg);
    cfg
}

async fn start(cfg: Config, fake: Arc<Fake>) -> Arc<Runtime> {
    let rt = Runtime::open(cfg, Some(fake)).await.expect("runtime opens");
    rt.start();
    rt
}

fn status(rt: &Runtime, id: AgentId) -> Status {
    rt.registry
        .get(id)
        .map(|a| a.state.lock().status)
        .expect("agent exists")
}

/// Polls `f` until true (max 20s); on timeout panics with every agent's state so hangs are diagnosable.
async fn until(rt: &Runtime, what: &str, f: impl Fn() -> bool) {
    let t = Instant::now();
    while !f() {
        if t.elapsed() > Duration::from_secs(20) {
            let mut dump: Vec<String> = rt
                .registry
                .agents
                .iter()
                .map(|a| {
                    let st = a.state.lock();
                    format!(
                        "agent {} {:?} turns={} activity={:?} error={:?} mailbox={}",
                        a.id,
                        st.status,
                        st.turns,
                        st.activity,
                        st.error,
                        a.mailbox.lock().len()
                    )
                })
                .collect();
            dump.sort();
            panic!("timed out waiting for: {what}\n{}", dump.join("\n"));
        }
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
}

fn orch(rt: &Runtime) -> Arc<Agent> {
    rt.registry.get(ORCHESTRATOR).expect("orchestrator")
}

fn spec(objective: &str) -> SpawnSpec {
    SpawnSpec {
        objective: objective.into(),
        ..Default::default()
    }
}

/// Spawns one subagent under the orchestrator; returns its id.
fn spawn_one(rt: &Arc<Runtime>, s: SpawnSpec) -> AgentId {
    let out = rt.spawn(&orch(rt), vec![s]).expect("spawn succeeds");
    out[0]["agent_id"].as_u64().unwrap() as AgentId
}

/// The summary the agent completed (or failed) with.
fn result_summary(rt: &Runtime, id: AgentId) -> String {
    let agent = rt.registry.get(id).unwrap();
    let st = agent.state.lock();
    st.result.clone().unwrap_or(Value::Null)["summary"]
        .as_str()
        .unwrap_or_default()
        .to_string()
}

/// A worker script: call `tool` with `args` on its first turn, then complete with the result as the
/// goal summary (`ERR=<is_error> <text>`), so tests can assert on it after the agent is gone.
fn call_then_complete(
    tool: &'static str,
    args: Value,
) -> impl Fn(&Call) -> Result<ChatResponse, String> + Send + Sync + 'static {
    move |c| match c.n {
        0 => tools(vec![(tool, args.clone())]),
        _ => {
            let (out, is_err) = tool_result(c, tool, 0).unwrap_or_default();
            complete(&format!("ERR={is_err} {out}"))
        }
    }
}

/// `pid <n>` from the fake server's `whoami` output.
fn pid_of(text: &str) -> u32 {
    text.split_whitespace()
        .skip_while(|w| *w != "pid")
        .nth(1)
        .and_then(|p| p.trim_end_matches([')', '.', ',']).parse().ok())
        .unwrap_or_else(|| panic!("no pid in {text:?}"))
}

/// True while the process exists AND has not exited. `kill -0` alone is not enough: in containers
/// whose PID 1 is not an init that reaps (e.g. `gondon serve` as PID 1), an exited MCP child stays a
/// zombie that `kill -0` still reports as present, so read the state from `/proc/<pid>/stat` and
/// treat `Z` as dead. Falls back to `kill -0` where `/proc` is unavailable (macOS, Windows).
fn is_alive(pid: u32) -> bool {
    #[cfg(target_os = "linux")]
    if let Ok(stat) = std::fs::read_to_string(format!("/proc/{pid}/stat")) {
        // `pid (comm) S ...`; comm may contain spaces/parens, so split after the last ')'.
        let state = stat
            .rsplit_once(')')
            .and_then(|(_, rest)| rest.split_whitespace().next());
        return !matches!(state, Some("Z") | None);
    }
    std::process::Command::new("kill")
        .args(["-0", &pid.to_string()])
        .stderr(std::process::Stdio::null())
        .status()
        .map(|s| s.success())
        .unwrap_or(false)
}

/// Pids the fake server has recorded so far. `boot` moves the file aside so a test can prove that
/// *nothing* new was spawned by a later action (boot itself legitimately spawns a probe child:
/// `tools/list` must run at startup to know the schemas).
fn snapshot_pids(dir: &Path) -> usize {
    std::fs::rename(pidfile(dir), pidfile(dir).with_extension("pids.boot")).ok();
    pids_from_file(dir).len()
}

/// Pids written to the pidfile after the last [`snapshot_pids`].
fn pids_since_boot(dir: &Path) -> Vec<u32> {
    pids_from_file(dir)
}

fn pids_from_file(dir: &Path) -> Vec<u32> {
    std::fs::read_to_string(pidfile(dir))
        .unwrap_or_default()
        .lines()
        .filter_map(|l| l.trim().parse().ok())
        .collect()
}

/// Polls a predicate for up to 5s (test-side, without the agent dump).
async fn eventually(what: &str, f: impl Fn() -> bool) {
    let t = Instant::now();
    while !f() {
        assert!(
            t.elapsed() < Duration::from_secs(5),
            "timed out waiting for {what}"
        );
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
}

// -------------------------------------------------------------------------------------------------
// (i) Registration, naming, verbatim schemas, NETWORK permission.
// -------------------------------------------------------------------------------------------------

#[tokio::test(flavor = "multi_thread")]
async fn mcp_tools_register_under_the_server_prefix_with_verbatim_schemas() {
    let dir = test_dir("register");
    let rt = start(
        mcp_config(&dir, &[], |_| {}),
        Fake::workers(|_| complete("x")),
    )
    .await;
    for tool in ["echo", "whoami", "image", "boom", "nested"] {
        let name = format!("fake__{tool}");
        let t = rt
            .tools
            .get(&name)
            .unwrap_or_else(|| panic!("`{name}` is registered"));
        assert_eq!(t.perm(), NETWORK, "MCP tools are network tools");
        assert!(!t.idempotent(), "MCP calls may have side effects");
        assert!(
            !t.spec().description.trim().is_empty(),
            "the server description is kept"
        );
    }
    // Nothing is registered under the bare tool name.
    assert!(rt.tools.get("echo").is_none());

    assert_eq!(
        rt.tools.get("fake__echo").unwrap().spec().schema,
        json!({
            "type": "object",
            "properties": {"text": {"type": "string"}},
            "required": ["text"],
        }),
        "the server's inputSchema is registered verbatim"
    );
    // A nested schema survives unchanged (enums, minimums, additionalProperties, ordering).
    assert_eq!(
        rt.tools.get("fake__nested").unwrap().spec().schema,
        json!({
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "search text"},
                "opts": {
                    "type": "object",
                    "properties": {
                        "limit": {"type": "integer", "minimum": 1, "maximum": 50},
                        "tags": {"type": "array", "items": {"type": "string"}},
                        "mode": {"type": "string", "enum": ["fast", "deep"], "default": "fast"},
                    },
                    "required": ["limit"],
                    "additionalProperties": false,
                },
            },
            "required": ["query"],
            "additionalProperties": false,
        })
    );
    // What the model is shown is the same object.
    let specs = rt.tools.specs_for(ALL, false);
    let s = specs
        .iter()
        .find(|s| s.name == "fake__echo")
        .expect("offered to subagents");
    assert_eq!(s.schema["required"], json!(["text"]));
    rt.mcp.close_all_blocking();
}

#[tokio::test(flavor = "multi_thread")]
async fn mcp_tools_need_the_network_permission() {
    let dir = test_dir("perm");
    let fake = Fake::workers(|c| match c.n {
        0 => tools(vec![("fake__whoami", json!({}))]),
        _ => {
            let (out, is_err) = tool_result(c, "fake__whoami", 0).unwrap_or_default();
            complete(&format!("ERR={is_err} {out}"))
        }
    });
    let rt = start(mcp_config(&dir, &[], |_| {}), fake.clone()).await;
    // Registration legitimately spawns one probe child at boot (spawn + handshake + `tools/list`
    // must run to learn the schemas). Set that aside so "no child for a refused call" is provable.
    snapshot_pids(&dir);
    let id = spawn_one(
        &rt,
        SpawnSpec {
            permissions: Some(vec!["file_read".into()]),
            ..spec("no network for me")
        },
    );
    until(&rt, "agent finished", || status(&rt, id).terminal()).await;
    let s = result_summary(&rt, id);
    assert!(
        s.contains("ERR=true") && s.contains("permission denied"),
        "without NETWORK the call is refused, got: {s}"
    );
    assert!(
        pids_since_boot(&dir).is_empty(),
        "no MCP child starts for a refused call: {:?}",
        pids_since_boot(&dir)
    );
    // Spec filtering: MCP tools are not even offered without NETWORK.
    let no_net = rt.tools.specs_for(crate::agent::perm::BASIC, false);
    assert!(!no_net.iter().any(|s| s.name.starts_with("fake__")));
    let with_net = rt
        .tools
        .specs_for(crate::agent::perm::BASIC | NETWORK, false);
    assert!(with_net.iter().any(|s| s.name == "fake__whoami"));
    // An agent that does hold NETWORK succeeds.
    let id2 = spawn_one(
        &rt,
        SpawnSpec {
            permissions: Some(vec!["file_read".into(), "network".into()]),
            ..spec("network is fine")
        },
    );
    until(&rt, "second agent finished", || status(&rt, id2).terminal()).await;
    let s2 = result_summary(&rt, id2);
    assert!(s2.contains("ERR=false") && s2.contains("pid "), "got: {s2}");
    // ...and only that agent's child was started (exactly one new pid).
    assert_eq!(
        pids_since_boot(&dir).len(),
        1,
        "exactly one child for one permitted agent: {:?}",
        pids_since_boot(&dir)
    );
    rt.mcp.close_all_blocking();
}

// -------------------------------------------------------------------------------------------------
// (ii) Content conversion through a real child: text joined, image placeholder, clipping.
// -------------------------------------------------------------------------------------------------

#[tokio::test(flavor = "multi_thread")]
async fn mcp_content_is_converted_and_clipped_at_output_chars() {
    let dir = test_dir("content");
    let fake = Fake::workers(|c| match c.n {
        0 => tools(vec![
            ("fake__image", json!({})),
            ("fake__boom", json!({})),
            ("fake__echo", json!({"text": "z".repeat(400)})),
        ]),
        _ => {
            let img = tool_result(c, "fake__image", 0).unwrap_or_default();
            let boom = tool_result(c, "fake__boom", 0).unwrap_or_default();
            let long = tool_result(c, "fake__echo", 0).unwrap_or_default();
            complete(&format!(
                "IMG={}|{}|BOOM={}|{}|LONG={}|{}",
                img.1, img.0, boom.1, boom.0, long.1, long.0
            ))
        }
    });
    let rt = start(
        mcp_config(&dir, &[], |cfg| cfg.tools.output_chars = 60),
        fake.clone(),
    )
    .await;
    let id = spawn_one(&rt, spec("content shapes"));
    until(&rt, "agent finished", || status(&rt, id).terminal()).await;
    let s = result_summary(&rt, id);

    // Image: the text part is kept, the image part becomes the placeholder on its own line. The
    // goal summary is a plain string carrying a real '\n' separator, but the child's tool result
    // is clipped at output_chars=60 as well, which cuts the placeholder mid-word
    // ("[image omitted: model is tex" + "...[truncated N bytes]"). So the summary can only prove
    // the text part, the real newline and the *start* of the placeholder; the exact, un-clipped
    // placeholder is pinned by the direct `convert_content` call further down.
    assert!(s.contains("IMG=false"), "image call succeeds: {s}");
    assert!(
        s.contains("image tool: 1x1 png (pid "),
        "the text part of a multi-part result is kept: {s:?}"
    );
    assert!(
        s.contains("\n[image omitted: model is tex"),
        "text part, then a real newline, then the image placeholder: {s:?}"
    );
    assert!(
        !s.contains("iVBORw0KGgo"),
        "the base64 payload of a 1x1 png must never reach the model: {s:?}"
    );
    // ...and the conversion the child's two parts went through, called directly (same crate API).
    let direct = crate::mcp::convert_content(
        &[
            crate::mcp::Content::Text("before".into()),
            crate::mcp::Content::Image {
                mime: "image/png".into(),
                data: TINY_PNG.into(),
            },
        ],
        false,
        1000,
    );
    assert_eq!(
        direct.text, "before\n[image omitted: model is text-only]",
        "text parts joined by a real newline, image replaced on its own line"
    );
    // isError maps to a tool error and keeps the text.
    assert!(s.contains("BOOM=true"), "isError:true is a error: {s}");
    assert!(s.contains("boom exploded"), "{s}");
    // output_chars=60 clips every result, with the shared truncation note. The echo body is
    // 400 'z's, so its clip is unambiguous: at most 60 bytes of it survive, then the note.
    assert!(s.contains("LONG=false"), "{s}");
    assert!(
        s.contains("echo: zzzz") && s.contains("\n…[truncated ") && s.contains("bytes]"),
        "clipped at output_chars=60 with the shared truncation note: {s:?}"
    );
    let body = s.split("LONG=false|").nth(1).unwrap_or_default();
    let kept = body
        .split("\n…[truncated ")
        .next()
        .unwrap_or_default()
        .trim_start_matches("echo: ");
    assert!(
        kept.len() <= 60 && kept.chars().all(|c| c == 'z'),
        "only the first output_chars bytes of the echo are kept ({kept:?}): {s:?}"
    );
    assert!(
        !s.contains(&"z".repeat(61)),
        "the 400-byte echo is clipped, never passed through: {s:?}"
    );
    rt.mcp.close_all_blocking();
}

// -------------------------------------------------------------------------------------------------
// (iii) Per-agent isolation: distinct child processes.
// -------------------------------------------------------------------------------------------------

#[tokio::test(flavor = "multi_thread")]
async fn each_agent_gets_its_own_server_process() {
    let dir = test_dir("isolation");
    let fake = Fake::workers(call_then_complete("fake__whoami", json!({})));
    let rt = start(mcp_config(&dir, &[], |_| {}), fake.clone()).await;
    let a = spawn_one(&rt, spec("who am i (a)"));
    let b = spawn_one(&rt, spec("who am i (b)"));
    until(&rt, "both agents finished", || {
        status(&rt, a).terminal() && status(&rt, b).terminal()
    })
    .await;
    let sa = result_summary(&rt, a);
    let sb = result_summary(&rt, b);
    let (pa, pb) = (pid_of(&sa), pid_of(&sb));
    assert_ne!(pa, pb, "per_agent servers are distinct: {sa} / {sb}");
    let recorded = pids_from_file(&dir);
    assert!(
        recorded.contains(&pa) && recorded.contains(&pb) && recorded.len() >= 2,
        "the pidfile records both children: {recorded:?}"
    );
    rt.mcp.close_all_blocking();
}

// -------------------------------------------------------------------------------------------------
// (iv) Session closed on completion and on terminate().
// -------------------------------------------------------------------------------------------------

#[tokio::test(flavor = "multi_thread")]
async fn session_closes_when_the_agent_completes() {
    let dir = test_dir("close-complete");
    let fake = Fake::workers(call_then_complete("fake__whoami", json!({})));
    let rt = start(mcp_config(&dir, &[], |_| {}), fake.clone()).await;
    let id = spawn_one(&rt, spec("open a session then finish"));
    until(&rt, "agent completed", || {
        status(&rt, id) == Status::Completed
    })
    .await;
    let pid = pid_of(&result_summary(&rt, id));
    eventually("the child to exit after completion", || !is_alive(pid)).await;
    assert!(!is_alive(pid), "the MCP child is gone after completion");
}

#[tokio::test(flavor = "multi_thread")]
async fn session_closes_when_the_agent_is_terminated() {
    let dir = test_dir("close-terminate");
    // Turn 1 uses the tool; turn 2 calls the *runtime* `wait` tool and parks until its timer fires, so
    // the agent is not terminal (Waiting, timer armed) and still holds its session when we terminate it.
    // It must not call `complete_task`: the completion path closes the session by itself, which would
    // let this test pass without terminate() ever closing anything.
    let fake = Fake::workers(|c| match c.n {
        0 => tools(vec![("fake__whoami", json!({}))]),
        1 => tools(vec![("wait", json!({"seconds": 60, "reason": "idle"}))]),
        _ => text("parked"),
    });
    let rt = start(mcp_config(&dir, &[], |_| {}), fake.clone()).await;
    let id = spawn_one(&rt, spec("open a session and idle"));
    // Wait for the tool result to be produced and the agent to park (not for the agent to finish on its
    // own): a live session is not enough, a `complete_task`-style ending could still be in flight.
    until(&rt, "the agent parked with a live child", || {
        fake.calls(id) >= 2 && status(&rt, id) != Status::Executing && rt.mcp.n_sessions() == 1
    })
    .await;
    // Exactly one child for this agent is alive. (The pidfile can also hold a dead child: boot itself
    // legitimately spawns a probe to run `tools/list`, and this container never reaps it.)
    let pids = pids_since_boot(&dir);
    let live: Vec<u32> = pids.iter().copied().filter(|p| is_alive(*p)).collect();
    assert_eq!(live.len(), 1, "one live child for this agent: {pids:?}");
    let pid = live[0];
    assert!(
        !status(&rt, id).terminal(),
        "the agent is still working: {:?}",
        status(&rt, id)
    );
    assert!(rt.terminate(id, "test"), "terminate succeeds");
    until(&rt, "agent cancelled", || {
        status(&rt, id) == Status::Cancelled
    })
    .await;
    eventually("the child to exit after terminate", || !is_alive(pid)).await;
    assert!(!is_alive(pid), "terminate closes the MCP session");
}

// -------------------------------------------------------------------------------------------------
// (v) max_sessions = 1: the second agent is told to retry later.
// -------------------------------------------------------------------------------------------------

#[tokio::test(flavor = "multi_thread")]
async fn max_sessions_one_reports_busy_and_retry_later() {
    let dir = test_dir("busy");
    // Whoever gets here first (turn 2) keeps the only session for the rest of the test: it parks
    // with the runtime `wait` tool, which only ends the TURN (Status::Waiting, timer armed) and
    // never the goal, so the session stays open. A plain-text turn 2 would not do: for a subagent
    // text ends the goal (`complete()`), which closes the MCP session and would let the second
    // agent take the free slot. The other agent then reports what its call returned and finishes.
    let holder: Arc<Mutex<Option<AgentId>>> = Default::default();
    let h = holder.clone();
    let fake = Fake::workers(move |c| match c.n {
        0 => tools(vec![("fake__whoami", json!({}))]),
        1 => {
            if h.lock().is_none() {
                *h.lock() = Some(c.agent);
                tools(vec![(
                    "wait",
                    json!({"seconds": 60, "reason": "hold the only session"}),
                )])
            } else {
                let (out, is_err) = tool_result(c, "fake__whoami", 0).unwrap_or_default();
                complete(&format!("ERR={is_err} {out}"))
            }
        }
        _ => text("parked"),
    });
    let rt = start(
        mcp_config(&dir, &[], |cfg| {
            cfg.mcp_max_sessions = 1;
            cfg.mcp[0].max_sessions = 1;
        }),
        fake.clone(),
    )
    .await;
    let a = spawn_one(&rt, spec("first"));
    until(&rt, "first agent holds the session", || {
        *holder.lock() == Some(a)
    })
    .await;
    let b = spawn_one(&rt, spec("second"));
    until(&rt, "second agent finished", || status(&rt, b).terminal()).await;
    let s = result_summary(&rt, b);
    assert!(s.contains("ERR=true"), "the refused call is an error: {s}");
    assert!(s.contains("busy"), "it says why: {s}");
    assert!(s.contains("retry later"), "it says what to do: {s}");
    assert!(s.contains("1 sessions in use"), "it reports the cap: {s}");
    // Agent A may legitimately move on (a worker that ends its turn is woken again by its timer
    // report), so assert the property that matters: the refused call never took A's slot, and A's
    // own session is still the only live one. Its child was never killed by the refusal.
    assert!(
        !status(&rt, a).terminal(),
        "the holder was not failed/cancelled: {:?}",
        status(&rt, a)
    );
    assert_eq!(
        rt.mcp.n_sessions(),
        1,
        "still exactly one session (the holder's)"
    );
    let a_pids = pids_from_file(&dir);
    assert!(
        a_pids.iter().any(|p| is_alive(*p)),
        "the holder's child is still running: {a_pids:?}"
    );
    rt.mcp.close_all_blocking();
}

// -------------------------------------------------------------------------------------------------
// (vi) Respawn after the child died.
// -------------------------------------------------------------------------------------------------

#[tokio::test(flavor = "multi_thread")]
async fn a_dead_server_is_respawned_on_the_next_call() {
    let dir = test_dir("respawn");
    // The worker asks the tool for its pid, then calls `die` (the server exits without answering) and
    // calls the tool again. Driving the crash through the tool path keeps the test independent of the
    // client's session cache: a call that hits a dead child must be retried once against a fresh one.
    // A live session is only observable while the agent is mid-turn (a turn end closes it), so the
    // worker parks with `wait` after its retry and the test reads the pids itself.
    let fake = Fake::workers(|c| match c.n {
        0 => tools(vec![("fake__whoami", json!({}))]),
        1 => tools(vec![("fake__die", json!({})), ("fake__whoami", json!({}))]),
        _ => tools(vec![(
            "wait",
            json!({"seconds": 60, "reason": "let the test look"}),
        )]),
    });
    let rt = start(mcp_config(&dir, &[], |_| {}), fake.clone()).await;
    // No deadline: the parked agent must not be failed by a deadline kicking in mid-teardown.
    let id = spawn_one(
        &rt,
        SpawnSpec {
            deadline_s: Some(3600),
            ..spec("survive a crash")
        },
    );
    // Two calls and a park: the retry happened and its child is still ours to inspect.
    until(&rt, "the retried call parked", || {
        fake.calls(id) >= 3 && rt.mcp.n_sessions() == 1
    })
    .await;
    let alive: Vec<u32> = pids_from_file(&dir)
        .into_iter()
        .filter(|p| is_alive(*p))
        .collect();
    assert_eq!(
        alive.len(),
        1,
        "exactly one live child after the respawn: {alive:?}"
    );
    let recorded = pids_from_file(&dir);
    assert!(
        recorded.len() >= 2,
        "the pidfile recorded the dead child and its replacement: {recorded:?}"
    );
    rt.terminate(id, "test done");
    let dead: Vec<u32> = recorded.into_iter().filter(|p| *p != alive[0]).collect();
    assert!(
        dead.iter().all(|p| !is_alive(*p)),
        "the crashed child stayed dead: {dead:?}"
    );
    rt.mcp.close_all_blocking();
}

// -------------------------------------------------------------------------------------------------
// (vii) Call timeout.
// -------------------------------------------------------------------------------------------------

#[tokio::test(flavor = "multi_thread")]
async fn a_hanging_call_times_out() {
    let dir = test_dir("timeout");
    let fake = Fake::workers(call_then_complete("fake__echo", json!({"text": "slow"})));
    let started = Instant::now();
    let rt = start(
        mcp_config(&dir, &["--hang-call"], |cfg| {
            cfg.mcp[0].call_timeout_s = 1;
        }),
        fake.clone(),
    )
    .await;
    let id = spawn_one(&rt, spec("call a hanging tool"));
    until(&rt, "agent finished", || status(&rt, id).terminal()).await;
    let s = result_summary(&rt, id);
    assert!(s.contains("ERR=true"), "a timeout is a tool error: {s}");
    assert!(s.contains("timed out"), "the error names the timeout: {s}");
    assert!(
        started.elapsed() < Duration::from_secs(15),
        "the timeout fires on schedule (took {:?})",
        started.elapsed()
    );
    rt.mcp.close_all_blocking();
}

// -------------------------------------------------------------------------------------------------
// (viii) A broken server never breaks boot.
// -------------------------------------------------------------------------------------------------

#[tokio::test(flavor = "multi_thread")]
async fn a_server_that_cannot_start_does_not_break_boot() {
    let dir = test_dir("broken");
    // Turn 0 must be a tool call: a plain-text first turn with no children completes the agent
    // (`end_turn_text`), so later turns would never run.
    let fake = Fake::workers(|c| match c.n {
        0 => tools(vec![("fake__whoami", json!({}))]),
        1 => {
            let (out, is_err) = tool_result(c, "fake__whoami", 0).unwrap_or_default();
            assert!(!is_err, "the healthy server still works: {out}");
            complete(&format!(
                "booted ({})",
                out.split_whitespace().next().unwrap_or("")
            ))
        }
        _ => complete("booted"),
    });
    let mut cfg = config(&dir);
    cfg.mcp = vec![
        McpServerCfg {
            name: "broken".into(),
            command: "/nonexistent/binary".into(),
            ..Default::default()
        },
        fake_server(&dir, "fake", &[]),
    ];
    let rt = Runtime::open(cfg, Some(fake.clone()))
        .await
        .expect("a broken MCP server must not fail Runtime::open");
    rt.start();
    assert!(
        rt.mcp.server("broken").is_none(),
        "it is not in the manager"
    );
    let mcp_names: Vec<&str> = rt
        .tools
        .specs_for(ALL, false)
        .iter()
        .map(|s| s.name)
        .filter(|n| n.contains("__"))
        .collect();
    assert!(
        !mcp_names.iter().any(|n| n.starts_with("broken__")),
        "no tools from the broken server: {mcp_names:?}"
    );
    // The healthy server and the rest of the runtime are unaffected.
    assert!(rt.tools.get("fake__echo").is_some());
    let id = spawn_one(&rt, spec("just boot"));
    until(&rt, "agent finished", || {
        status(&rt, id) == Status::Completed
    })
    .await;
    assert!(
        result_summary(&rt, id).starts_with("booted (whoami:"),
        "the runtime works around the broken server: {:?}",
        result_summary(&rt, id)
    );
    rt.mcp.close_all_blocking();
}

#[tokio::test(flavor = "multi_thread")]
async fn a_server_that_fails_its_handshake_is_skipped() {
    let dir = test_dir("fail-init");
    let fake = Fake::workers(|c| match c.n {
        0 => text("no tools"),
        _ => complete("ok"),
    });
    let mut cfg = config(&dir);
    cfg.mcp = vec![fake_server(&dir, "dying", &["--fail-init"])];
    let rt = Runtime::open(cfg, Some(fake.clone()))
        .await
        .expect("a server dying during initialize must not fail boot");
    rt.start();
    assert!(rt.mcp.servers().is_empty(), "no server registered");
    assert!(
        rt.tools
            .specs_for(ALL, false)
            .iter()
            .all(|s| !s.name.starts_with("dying__"))
    );
    let id = spawn_one(&rt, spec("still works"));
    until(&rt, "agent finished", || {
        status(&rt, id) == Status::Completed
    })
    .await;
    rt.mcp.close_all_blocking();
}

#[tokio::test(flavor = "multi_thread")]
async fn a_server_that_hangs_while_starting_is_skipped() {
    let dir = test_dir("hang-start");
    let fake = Fake::workers(|_| complete("ok"));
    let mut cfg = config(&dir);
    let mut srv = fake_server(&dir, "hang", &["--hang-init"]);
    srv.start_timeout_s = 1;
    cfg.mcp = vec![srv];
    let t = Instant::now();
    let rt = Runtime::open(cfg, Some(fake))
        .await
        .expect("boot proceeds without a hanging server");
    assert!(
        t.elapsed() < Duration::from_secs(10),
        "bounded by start_timeout_s (took {:?})",
        t.elapsed()
    );
    rt.start();
    assert!(rt.mcp.servers().is_empty());
    rt.mcp.close_all_blocking();
}

// -------------------------------------------------------------------------------------------------
// Config parsing.
// -------------------------------------------------------------------------------------------------

fn parse(toml_text: &str) -> Config {
    toml::from_str(toml_text).expect("config parses")
}

#[test]
fn no_mcp_block_means_no_servers_and_the_feature_is_off() {
    let cfg = Config::default();
    assert!(cfg.mcp.is_empty(), "off by default");
    let cfg = parse(
        r#"
data_dir = "/tmp/x"
[limits]
max_agents = 10
"#,
    );
    assert!(cfg.mcp.is_empty(), "no [[mcp]] => no servers");
    assert!(cfg.mcp.is_empty() && Config::default().mcp.is_empty());
}

#[test]
fn readme_mcp_example_parses() {
    let cfg = parse(
        r#"
[[mcp]]
name = "browser"
command = "npx"
args = ["-y", "@playwright/mcp", "--headless", "--isolated", "--browser", "chromium",
        "--no-sandbox", "--image-responses", "omit", "--output-dir", "/tmp/playwright-mcp"]
per_agent = true
"#,
    );
    assert_eq!(cfg.mcp.len(), 1);
    let s = &cfg.mcp[0];
    assert_eq!(s.name, "browser");
    assert_eq!(s.command, "npx");
    assert_eq!(s.args[0], "-y");
    assert_eq!(s.args[1], "@playwright/mcp");
    assert!(s.args.contains(&"--headless".to_string()));
    assert!(s.args.contains(&"--output-dir".to_string()));
    assert!(s.args.contains(&"/tmp/playwright-mcp".to_string()));
    assert!(s.per_agent, "per_agent = true");
    // Everything else takes the documented defaults. An omitted `roles` list is `["any"]`
    // (`#[serde(default = "default_roles")]`), i.e. visible to every agent.
    let d = McpServerCfg::default();
    assert_eq!(s.roles, vec!["any".to_string()], "roles default to any");
    assert!(matches!(s.role(), crate::tools::Roles::Any));
    assert_eq!(s.call_timeout_s, d.call_timeout_s);
    assert_eq!(s.start_timeout_s, d.start_timeout_s);
    assert_eq!(s.idle_timeout_s, d.idle_timeout_s);
    assert_eq!(s.max_sessions, d.max_sessions);
    assert!(s.env.is_empty());
    assert!(s.include.is_none());

    // The runtime form carries the same command line.
    let rt = s.to_runtime();
    assert_eq!(rt.name, "browser");
    assert_eq!(rt.command, "npx");
    assert_eq!(rt.args, s.args);
    assert!(rt.per_agent);
}

#[test]
fn every_mcp_key_parses() {
    let cfg = parse(
        r#"
mcp_max_sessions = 2

[[mcp]]
name = "fake"
command = "python3"
args = ["server.py", "--flag"]
per_agent = false
roles = ["subagent"]
max_sessions = 3
idle_timeout_s = 30
call_timeout_s = 5
start_timeout_s = 4
include = ["echo", "whoami"]
env = { GONDON_MCP_PIDFILE = "/tmp/pids", RUST_LOG = "debug" }
"#,
    );
    assert_eq!(cfg.mcp_max_sessions, 2);
    let s = &cfg.mcp[0];
    assert_eq!(s.args, vec!["server.py".to_string(), "--flag".to_string()]);
    assert!(!s.per_agent);
    assert_eq!(s.roles, vec!["subagent".to_string()]);
    assert_eq!(s.max_sessions, 3);
    assert_eq!(s.idle_timeout_s, 30);
    assert_eq!(s.call_timeout_s, 5);
    assert_eq!(s.start_timeout_s, 4);
    assert_eq!(s.include, Some(vec!["echo".into(), "whoami".into()]));
}
