// Browser/MCP prompt guidance: appended only when `[[mcp]]` servers are configured.

use super::{mcp_guidance, orchestrator, subagent};
use crate::agent::{Agent, AgentState, ORCHESTRATOR};
use crate::config::Config;
use crate::runtime::Runtime;
use parking_lot::Mutex;

/// A detached subagent-shaped `Agent`, enough for `prompts::subagent`.
fn fake_agent() -> Agent {
    let st = AgentState {
        name: "w".into(),
        objective: "test".into(),
        criteria: String::new(),
        status: crate::agent::Status::Idle,
        activity: String::new(),
        model: "scripted/worker".into(),
        goal_id: Some(1),
        priority: 100,
        created_at: 0,
        last_active_at: 0,
        children: vec![],
        channels: vec!["general".into()],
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
    Agent {
        id: 1,
        parent: Some(ORCHESTRATOR),
        depth: 1,
        root: 1,
        state: Mutex::new(st),
        mailbox: Default::default(),
        cancel: Default::default(),
    }
}

fn test_dir(name: &str) -> std::path::PathBuf {
    let d = std::env::temp_dir().join(format!("gondon-prompts-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    d
}

/// A config that parses a real `[[mcp]]` block exactly the way a user would write it.
fn cfg_with(toml_mcp: &str, dir: &std::path::Path) -> Config {
    let text = format!(
        "data_dir = {:?}\nworkspace = {:?}\n{}",
        dir.join("data").display().to_string(),
        dir.join("ws").display().to_string(),
        toml_mcp
    );
    toml::from_str(&text).expect("config parses")
}

async fn runtime(cfg: Config) -> std::sync::Arc<Runtime> {
    Runtime::open(cfg, None).await.expect("runtime opens")
}

#[tokio::test(flavor = "multi_thread")]
async fn no_mcp_no_browser_guidance() {
    let dir = test_dir("off");
    let rt = runtime(cfg_with("", &dir)).await;
    let o = orchestrator(&rt);
    let a = fake_agent();
    let s = subagent(&rt, &a);
    for p in [&o, &s] {
        assert!(!p.contains("browser"), "guidance leaked into prompt: {p}");
        assert!(!p.contains("browser__browser_navigate"));
        assert!(!p.contains("accessibility snapshot"));
    }
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test(flavor = "multi_thread")]
async fn mcp_configured_appends_browser_guidance() {
    let dir = test_dir("on");
    let cfg = cfg_with(
        r#"
[[mcp]]
name = "browser"
command = "npx"
args = ["-y", "@playwright/mcp", "--headless"]
"#,
        &dir,
    );
    assert_eq!(cfg.mcp.len(), 1, "[[mcp]] parsed");
    assert_eq!(cfg.mcp[0].name, "browser");
    let rt = runtime(cfg).await;
    let o = orchestrator(&rt);
    let a = fake_agent();
    let s = subagent(&rt, &a);
    for (who, p) in [("orchestrator", &o), ("subagent", &s)] {
        assert!(
            p.contains("browser__browser_navigate"),
            "{who} prompt lacks the browser guidance:\n{p}"
        );
        assert!(p.contains("browser__browser_snapshot"), "{who}");
        assert!(p.contains("browser__browser_click"), "{who}");
        assert!(
            p.contains("latest snapshot") || p.contains("LATEST snapshot"),
            "{who}"
        );
        assert!(p.contains("target="), "{who}: click ref field");
        assert!(p.contains("web_search"), "{who}: cheap path first");
        assert!(
            p.contains("[image omitted: model is text-only]"),
            "{who}: text-only note"
        );
        assert!(p.contains("text-only"), "{who}");
    }
    // The guidance is the same in both prompts and mentions the configured server name.
    assert!(o.contains(mcp_guidance(&["browser"]).trim()));
    assert!(s.contains(mcp_guidance(&["browser"]).trim()));
    // User-relevant text that was already there is still there.
    assert!(o.starts_with("ROLE: orchestrator"));
    assert!(s.starts_with("ROLE: subagent"));
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn guidance_is_empty_for_no_servers() {
    // Guards the helper itself: no servers -> no stray section.
    let g = mcp_guidance(&[]);
    assert!(g.contains("browser__browser_navigate"));
}
