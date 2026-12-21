// End-to-end tests against a REAL MCP server (Playwright) driving a REAL Chromium.
//
// These are `#[ignore]`d: they need `npx`, an installed Chromium, and several seconds per browser
// launch, so they must never run in the default suite. Run them explicitly:
//
//     cargo test -- --ignored playwright --nocapture
//
// What they prove, over the real stdio protocol against the real server: spawn + `initialize`
// handshake + `tools/list`, registration of the announced tools into the `ToolRegistry` under their
// `<server>__<tool>` names with the server's own argument schemas, and a real browser interaction
// driven through the `Tool` trait — i.e. the same code path `Runtime::run_tool` executes once the
// permission and argument checks pass. A real `Runtime` is built (with the scripted provider, which is
// never called here) so the tools get a genuine `ToolCtx`.
//
// The browsers may live outside the default cache (`/ms-playwright` in container images); the MCP
// client sets `PLAYWRIGHT_BROWSERS_PATH` for the child when it is unset in the parent.

use crate::agent::{Agent, AgentId, AgentState, ORCHESTRATOR};
use crate::config::{Config, McpServerCfg};
use crate::runtime::Runtime;
use crate::tools::Roles;
use parking_lot::Mutex;
use serde_json::{Value, json};
use std::path::PathBuf;
use std::sync::Arc;
use tokio_util::sync::CancellationToken;

/// Generous per-call budget: a cold `npx` start plus a first Chromium launch can take a while.
const CALL_TIMEOUT_S: u64 = 120;
const START_TIMEOUT_S: u64 = 180;

/// The Playwright MCP server these tests drive: headless, isolated (fresh profile per session, no
/// shared state between runs), chromium, no sandbox (containers/root), no screenshot payloads.
fn browser_cfg(out: &std::path::Path) -> McpServerCfg {
    McpServerCfg {
        name: "browser".into(),
        command: "npx".into(),
        args: vec![
            "-y".into(),
            "@playwright/mcp".into(),
            "--headless".into(),
            "--isolated".into(),
            "--browser".into(),
            "chromium".into(),
            "--no-sandbox".into(),
            "--image-responses".into(),
            "omit".into(),
            "--output-dir".into(),
            out.display().to_string(),
        ],
        per_agent: true,
        roles: vec!["any".into()],
        call_timeout_s: CALL_TIMEOUT_S,
        start_timeout_s: START_TIMEOUT_S,
        ..Default::default()
    }
}

fn test_dir(name: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("gondon-mcp-e2e-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).expect("temp dir");
    d
}

/// A live runtime with the real Playwright MCP server configured and its tools registered.
struct Browser {
    rt: Arc<Runtime>,
    agent: Arc<Agent>,
    dir: PathBuf,
}

impl Browser {
    async fn start(name: &str) -> Self {
        let dir = test_dir(name);
        let out = dir.join("playwright-out");
        let mut cfg = Config {
            data_dir: dir.join("data"),
            workspace: dir.join("ws"),
            ..Config::default()
        };
        cfg.mcp = vec![browser_cfg(&out)];
        // The scripted provider is never driven: these tests call tools directly.
        let rt = Runtime::open(cfg, None).await.expect("runtime opens");
        assert!(
            rt.mcp.has_servers(),
            "the browser MCP server did not start: see the `mcp server unavailable` warning above"
        );
        let names: Vec<&str> = rt
            .tools
            .specs_for(crate::agent::perm::ALL, false)
            .iter()
            .map(|s| s.name)
            .filter(|n| n.starts_with("browser__"))
            .collect();
        for want in [
            "browser__browser_navigate",
            "browser__browser_snapshot",
            "browser__browser_click",
        ] {
            assert!(
                names.contains(&want),
                "`{want}` was not registered; browser tools: {names:?}"
            );
        }
        let agent = fake_agent();
        Self { rt, agent, dir }
    }

    /// Calls a registered MCP tool through the `Tool` trait, exactly like `Runtime::run_tool` does.
    async fn call(&self, name: &str, args: Value) -> String {
        let tool = self
            .rt
            .tools
            .get(name)
            .unwrap_or_else(|| panic!("tool `{name}` is not registered"))
            .clone();
        assert!(
            matches!(tool.roles(), Roles::Any),
            "{name} is offered to every role"
        );
        let out = tool
            .call(
                crate::tools::ToolCtx {
                    rt: self.rt.clone(),
                    agent: self.agent.clone(),
                    cancel: CancellationToken::new(),
                },
                args,
            )
            .await;
        assert!(
            !out.is_error,
            "`{name}` failed: {}",
            out.text.lines().take(15).collect::<Vec<_>>().join("\n")
        );
        out.text
    }

    /// The argument names the server actually accepts (never hard-coded: they come from `tools/list`).
    fn schema_props(&self, name: &str) -> Vec<String> {
        let tool = self.rt.tools.get(name).expect("tool registered");
        tool.spec()
            .schema
            .get("properties")
            .and_then(Value::as_object)
            .map(|o| o.keys().cloned().collect())
            .unwrap_or_default()
    }

    /// Shuts the browser down and removes the temp tree. Safe to call twice.
    fn finish(self) {
        self.rt.mcp.close(self.agent.id);
        self.rt.mcp.close_all_blocking();
        let _ = std::fs::remove_dir_all(&self.dir);
    }
}

/// A detached subagent-shaped agent, so the MCP tools see a real `AgentId`/role.
fn fake_agent() -> Arc<Agent> {
    let st = AgentState {
        name: "e2e".into(),
        objective: "drive a browser".into(),
        criteria: String::new(),
        status: crate::agent::Status::Idle,
        activity: String::new(),
        model: "scripted/worker".into(),
        goal_id: None,
        priority: 100,
        created_at: 0,
        last_active_at: 0,
        children: vec![],
        channels: vec![],
        turns: 0,
        usage: Default::default(),
        result: None,
        error: None,
        perms: crate::agent::perm::ALL,
        hist_len: 0,
        history: None,
        queued: false,
        sleep_gen: 0,
        wake_at: None,
        pending_mail: vec![],
    };
    Arc::new(Agent {
        id: 7 as AgentId,
        parent: Some(ORCHESTRATOR),
        depth: 1,
        root: 7,
        state: Mutex::new(st),
        mailbox: Default::default(),
        cancel: Default::default(),
    })
}

/// First `[ref=eN]` appearing on the same snapshot line as `needle`.
fn ref_near(snapshot: &str, needle: &str) -> String {
    for line in snapshot.lines() {
        if line.contains(needle) {
            if let Some(i) = line.find("[ref=") {
                let rest = &line[i + 5..];
                if let Some(end) = rest.find(']') {
                    return rest[..end].to_string();
                }
            }
        }
    }
    panic!("no `[ref=...]` next to `{needle}` in snapshot:\n{snapshot}");
}

/// A `data:` page with a text node and one reactive button: clicking it rewrites the body text.
const PAGE_BUTTON: &str = "data:text/html,<html><head><title>e2e</title></head><body>\
<p>BEFORE-CLICK</p><button onclick=\"document.body.innerText='CLICKED-OK'\">Go</button></body></html>";

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "needs npx + Chromium (~15s); run with: cargo test -- --ignored playwright"]
async fn playwright_navigate_snapshot_click_snapshot() {
    let b = Browser::start("click").await;

    // --- navigate -----------------------------------------------------------------------------
    let nav = b
        .call("browser__browser_navigate", json!({ "url": PAGE_BUTTON }))
        .await;
    println!("navigate →\n{nav}");
    assert!(
        nav.contains("Page URL:"),
        "unexpected navigate output:\n{nav}"
    );

    // --- snapshot 1: the accessibility tree, inline ----------------------------------------------
    let snap1 = b.call("browser__browser_snapshot", json!({})).await;
    println!("snapshot 1 →\n{snap1}");
    assert!(
        snap1.contains("button \"Go\""),
        "accessibility snapshot lacks `button \"Go\"`:\n{snap1}"
    );
    // `BEFORE-CLICK` is a bare text node in a `<p>`: not an a11y element, so the tree may only
    // surface it as a role-less line. What must be there is the button and its ref.
    assert!(
        snap1.contains("BEFORE-CLICK") || snap1.contains("generic"),
        "snapshot looks empty:\n{snap1}"
    );
    let go_ref = ref_near(&snap1, "button \"Go\"");
    println!("button \"Go\" ref = {go_ref}");
    assert!(
        go_ref.starts_with('e') && go_ref.len() > 1,
        "ref should look like eN, got `{go_ref}`"
    );

    // --- click by ref: argument names come from tools/list, refs from the LATEST snapshot --------
    let props = b.schema_props("browser__browser_click");
    println!("browser_click schema properties = {props:?}");
    assert!(
        props.iter().any(|p| p == "target"),
        "click takes a `target` (ref) argument; got {props:?}"
    );
    let mut args = json!({ "element": "Go", "target": go_ref });
    if props.iter().any(|p| p == "element") {
        args["element"] = json!("Go");
    }
    let clicked = b.call("browser__browser_click", args).await;
    println!("click →\n{clicked}");

    // --- snapshot 2: the click actually happened -------------------------------------------------
    let snap2 = b.call("browser__browser_snapshot", json!({})).await;
    println!("snapshot 2 →\n{snap2}");
    assert!(
        snap2.contains("CLICKED-OK"),
        "click did not take effect (no CLICKED-OK):\n{snap2}"
    );
    assert!(
        !snap2.contains("button \"Go\""),
        "the button should be gone after the click replaced body text:\n{snap2}"
    );

    b.finish();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "needs npx + Chromium + network (~15s); run with: cargo test -- --ignored playwright"]
async fn playwright_renders_a_real_public_site() {
    let b = Browser::start("example-com").await;

    let nav = b
        .call(
            "browser__browser_navigate",
            json!({ "url": "https://example.com" }),
        )
        .await;
    println!("navigate →\n{nav}");
    assert!(
        nav.contains("https://example.com"),
        "navigate did not report the URL:\n{nav}"
    );
    let snap = b.call("browser__browser_snapshot", json!({})).await;
    println!("snapshot →\n{snap}");

    // Distinguish "no network" from "the page changed": only a lookup/DNS/connect failure is a skip.
    let unreachable = snap.contains("ERR_NAME_NOT_RESOLVED")
        || snap.contains("ERR_INTERNET_DISCONNECTED")
        || snap.contains("ERR_CONNECTION_TIMED_OUT")
        || snap.contains("ERR_CONNECTION_REFUSED")
        || snap.contains("ERR_PROXY_CONNECTION_FAILED")
        || snap.contains("net::ERR_");
    if unreachable && !snap.contains("Example Domain") {
        // Do not fail CI in an air-gapped sandbox; say so loudly instead.
        println!(
            "SKIPPED: https://example.com is unreachable from this sandbox (no network):\n{snap}"
        );
        b.finish();
        return;
    }
    assert!(
        snap.contains("Example Domain"),
        "snapshot of https://example.com lacks `Example Domain`:\n{snap}"
    );

    b.finish();
}

/// The tests above are `#[ignore]`d; this one runs in the normal suite and pins the contract the
/// `cargo test -- --ignored playwright` selector relies on, so a rename cannot silently disable
/// the e2e coverage.
#[test]
fn playwright_tests_are_ignored_and_named_for_the_filter() {
    // A real e2e test is an `#[ignore]` *attribute line* followed (possibly after blank lines) by
    // `async fn`. Matching the line, not the bare token, keeps occurrences inside this test's own
    // string literals out of the scan.
    let lines: Vec<&str> = TEXT.lines().collect();
    let mut found = 0;
    for (i, line) in lines.iter().enumerate() {
        if !line.trim_start().starts_with("#[ignore") {
            continue;
        }
        let rest: String = lines[i + 1..lines.len().min(i + 5)].join("\n");
        let Some(pos) = rest.find("async fn ") else {
            continue;
        };
        let name: String = rest[pos + "async fn ".len()..]
            .chars()
            .take_while(|c| c.is_alphanumeric() || *c == '_')
            .collect();
        assert!(
            name.contains("playwright"),
            "`{name}` must contain \"playwright\" so `cargo test -- --ignored playwright` runs it"
        );
        found += 1;
    }
    assert_eq!(found, 2, "expected the two playwright e2e tests");
    assert!(TEXT.contains("--ignored playwright"));
}

/// The source of this file, so the guard test can check it without a browser.
const TEXT: &str = include_str!("mcp_e2e.rs");
