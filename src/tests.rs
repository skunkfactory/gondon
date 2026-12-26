// Runtime integration tests: the real scheduler, mailboxes, goals, tools and SQLite, driven by a scripted fake model.

use crate::agent::{Agent, AgentId, ORCHESTRATOR, Status};
use crate::config::{Config, Policy};
use crate::goals::{Goal, GoalStatus};
use crate::irc::MailKind;
use crate::memory::{Publish, Query};
use crate::model::{ChatRequest, ChatResponse, DeltaSink, Message, ModelError, Provider, ToolCall};
use crate::runtime::{Runtime, SpawnSpec, build_context};
use crate::store::json_rows;
use async_trait::async_trait;
use dashmap::DashMap;
use parking_lot::Mutex;
use serde_json::{Value, json};
use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Duration, Instant};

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
    /// Simulated latency for subagents (the orchestrator answers instantly).
    child_latency: Duration,
}

impl Fake {
    fn new(
        child_latency_ms: u64,
        script: impl Fn(&Call) -> Result<ChatResponse, String> + Send + Sync + 'static,
    ) -> Arc<Self> {
        Arc::new(Self {
            script: Box::new(script),
            calls: DashMap::new(),
            child_latency: Duration::from_millis(child_latency_ms),
        })
    }

    /// Script for subagents only; the orchestrator just acknowledges whatever it is woken with.
    fn workers(
        child_latency_ms: u64,
        script: impl Fn(&Call) -> Result<ChatResponse, String> + Send + Sync + 'static,
    ) -> Arc<Self> {
        Self::new(child_latency_ms, move |c| {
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
        if agent != ORCHESTRATOR {
            tokio::time::sleep(self.child_latency).await;
        }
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

fn last_user(msgs: &[Message]) -> String {
    msgs.iter()
        .rev()
        .find_map(|m| match m {
            Message::User { text } => Some(text.clone()),
            _ => None,
        })
        .unwrap_or_default()
}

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

fn test_dir(name: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("gondon-test-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    d
}

fn config(dir: &std::path::Path) -> Config {
    let mut cfg = Config {
        data_dir: dir.join("data"),
        workspace: dir.join("ws"),
        ..Config::default()
    };
    cfg.tools.shell_orchestrator = Policy::Allow;
    cfg.tools.shell_subagent = Policy::Allow;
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

/// Polls `f` until true; on timeout panics with every agent's state so hangs are diagnosable.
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
            panic!(
                "timed out waiting for: {what}\nqueue={} executing={}\n{}",
                rt.sched.queue_len(),
                rt.sched
                    .executing
                    .load(std::sync::atomic::Ordering::Relaxed),
                dump.join("\n")
            );
        }
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
}

fn orch(rt: &Runtime) -> Arc<Agent> {
    rt.registry.get(ORCHESTRATOR).expect("orchestrator")
}

/// A goal with no agent that never completes, so dependents stay blocked.
fn gate(rt: &Runtime) -> u64 {
    let id = rt.goals.next_id();
    rt.goals.insert(Goal {
        id,
        parent: None,
        title: "gate".into(),
        criteria: String::new(),
        agent_id: None,
        status: GoalStatus::Active,
        priority: 0,
        progress: 0.0,
        deps: vec![],
        deadline: None,
        result: None,
        error: None,
        created_at: 0,
        retries: 0,
        max_retries: 0,
    });
    id
}

fn spec(objective: &str) -> SpawnSpec {
    SpawnSpec {
        objective: objective.into(),
        ..Default::default()
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn parent_wakes_once_when_all_children_report() {
    let fake = Fake::new(150, |c| match (c.agent, c.n) {
        (0, 0) => tools(vec![(
            "spawn_agents",
            json!({"agents": [{"objective": "a"}, {"objective": "b"}, {"objective": "c"}]}),
        )]),
        (0, _) => text("ok"),
        (id, _) => complete(&format!("child {id} done")),
    });
    let rt = start(config(&test_dir("wake-once")), fake.clone()).await;
    rt.user_chat("go".into());
    until(&rt, "3 children complete", || {
        (1..=3).all(|i| {
            rt.registry
                .get(i)
                .is_some_and(|a| a.state.lock().status == Status::Completed)
        })
    })
    .await;
    until(&rt, "orchestrator asleep", || {
        status(&rt, 0) == Status::Waiting && rt.sched.queue_len() == 0 && fake.calls(0) >= 3
    })
    .await;
    tokio::time::sleep(Duration::from_millis(300)).await;
    // spawn turn, post-spawn turn, one wake for all results: never one wake per child.
    assert_eq!(fake.calls(0), 3);
    let hist = rt
        .store
        .read_sync(|c| {
            json_rows(
                c,
                "SELECT data FROM messages WHERE agent = 0 ORDER BY seq",
                [],
            )
        })
        .unwrap();
    let all = hist
        .iter()
        .map(|v| v["msg"]["text"].as_str().unwrap_or("").to_string())
        .collect::<Vec<_>>()
        .join("\n");
    for i in 1..=3 {
        assert!(
            all.contains(&format!("child {i} done")),
            "result of child {i} delivered to the parent"
        );
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn dependency_blocks_then_hands_over_result() {
    let seen = Arc::new(Mutex::new(String::new()));
    let s2 = seen.clone();
    let fake = Fake::workers(300, move |c| match c.agent {
        1 => tools(vec![(
            "complete_task",
            json!({"summary": "a done", "result": {"answer": 42}}),
        )]),
        _ => {
            *s2.lock() = last_user(c.msgs);
            complete("b done")
        }
    });
    let rt = start(config(&test_dir("deps")), fake).await;
    let a = rt.spawn(&orch(&rt), vec![spec("produce")]).unwrap();
    let ga = a[0]["goal_id"].as_u64().unwrap();
    let b = rt
        .spawn(
            &orch(&rt),
            vec![SpawnSpec {
                depends_on: vec![ga],
                ..spec("consume")
            }],
        )
        .unwrap();
    let bid = b[0]["agent_id"].as_u64().unwrap() as AgentId;
    assert_eq!(status(&rt, bid), Status::Blocked);
    until(&rt, "b completes", || status(&rt, bid) == Status::Completed).await;
    let s = seen.lock().clone();
    assert!(
        s.contains("All dependencies completed") && s.contains("42"),
        "dependency result handed over, got: {s}"
    );
}

#[tokio::test(flavor = "multi_thread")]
async fn failed_dependency_fails_dependent() {
    let fake = Fake::workers(100, |c| match c.agent {
        1 => tools(vec![("fail_task", json!({"reason": "impossible"}))]),
        _ => complete("should never run"),
    });
    let rt = start(config(&test_dir("dep-fail")), fake.clone()).await;
    let a = rt.spawn(&orch(&rt), vec![spec("doomed")]).unwrap();
    let ga = a[0]["goal_id"].as_u64().unwrap();
    let b = rt
        .spawn(
            &orch(&rt),
            vec![SpawnSpec {
                depends_on: vec![ga],
                ..spec("downstream")
            }],
        )
        .unwrap();
    let bid = b[0]["agent_id"].as_u64().unwrap() as AgentId;
    until(&rt, "b fails", || status(&rt, bid) == Status::Failed).await;
    assert_eq!(
        fake.calls(bid),
        0,
        "a dependent of a failed goal never runs"
    );
    let err = rt
        .registry
        .get(bid)
        .unwrap()
        .state
        .lock()
        .error
        .clone()
        .unwrap_or_default();
    assert!(
        err.contains("dependency"),
        "error names the dependency: {err}"
    );
}

#[tokio::test(flavor = "multi_thread")]
async fn retryable_failure_restarts_goal_with_fresh_history() {
    let fake = Fake::workers(0, |c| {
        let prior_failure = c.msgs.iter().any(|m| matches!(m, Message::User { text } if text.contains("previous attempt at this goal failed")));
        if prior_failure {
            complete("recovered")
        } else {
            Err("provider exploded".into())
        }
    });
    let rt = start(config(&test_dir("retry")), fake).await;
    let a = rt
        .spawn(
            &orch(&rt),
            vec![SpawnSpec {
                max_retries: Some(1),
                ..spec("flaky")
            }],
        )
        .unwrap();
    let (id, gid) = (
        a[0]["agent_id"].as_u64().unwrap() as AgentId,
        a[0]["goal_id"].as_u64().unwrap(),
    );
    until(&rt, "completes on retry", || {
        status(&rt, id) == Status::Completed
    })
    .await;
    assert_eq!(rt.goals.get(gid).unwrap().retries, 1);
}

#[tokio::test(flavor = "multi_thread")]
async fn exhausted_retries_fail_and_notify_parent() {
    let fake = Fake::new(0, |c| {
        if c.agent == 0 {
            text("noted")
        } else {
            Err("always broken".into())
        }
    });
    let rt = start(config(&test_dir("retry-exhaust")), fake).await;
    let a = rt
        .spawn(
            &orch(&rt),
            vec![SpawnSpec {
                max_retries: Some(1),
                ..spec("broken")
            }],
        )
        .unwrap();
    let id = a[0]["agent_id"].as_u64().unwrap() as AgentId;
    until(&rt, "fails for good", || status(&rt, id) == Status::Failed).await;
    rt.store.flush();
    let mail: i64 = rt.store.read_sync(|c| c.query_row("SELECT COUNT(*) FROM mail WHERE recipient = 'agent:0' AND kind = 'result' AND body LIKE 'FAILED%'", [], |r| r.get(0))).unwrap();
    assert_eq!(mail, 1, "parent gets exactly one failure report");
}

#[tokio::test(flavor = "multi_thread")]
async fn empty_response_is_nudged_not_treated_as_answer() {
    let fake = Fake::workers(0, |c| match c.n {
        0 => Ok(ChatResponse {
            stop: "length".into(),
            ..Default::default()
        }),
        _ => {
            assert!(
                last_user(c.msgs).contains("output token limit"),
                "model is told why"
            );
            complete("real answer")
        }
    });
    let rt = start(config(&test_dir("empty")), fake).await;
    let a = rt.spawn(&orch(&rt), vec![spec("think hard")]).unwrap();
    let id = a[0]["agent_id"].as_u64().unwrap() as AgentId;
    until(&rt, "completes", || status(&rt, id) == Status::Completed).await;
    let r = rt
        .registry
        .get(id)
        .unwrap()
        .state
        .lock()
        .result
        .clone()
        .unwrap();
    assert_eq!(r["summary"], "real answer");
}

#[tokio::test(flavor = "multi_thread")]
async fn orchestrator_model_error_is_reported_and_recoverable() {
    let fake = Fake::new(0, |c| match c.n {
        0 => Err("HTTP 403 Forbidden: Just a moment...".into()),
        _ => text("back online"),
    });
    let rt = start(config(&test_dir("orch-error")), fake.clone()).await;
    rt.user_chat("hello".into());
    until(&rt, "error reported", || {
        fake.calls(0) == 1 && status(&rt, 0) == Status::Waiting
    })
    .await;
    rt.user_chat("again".into());
    until(&rt, "retried on next message", || {
        fake.calls(0) == 2 && status(&rt, 0) == Status::Waiting
    })
    .await;
    rt.store.flush();
    let chat: Vec<String> = rt
        .store
        .read_sync(|c| {
            let mut s =
                c.prepare("SELECT text FROM chat WHERE role = 'orchestrator' ORDER BY id")?;
            s.query_map([], |r| r.get(0))?.collect()
        })
        .unwrap();
    assert_eq!(chat.len(), 2, "{chat:?}");
    assert!(
        chat[0].starts_with("Error: ") && chat[0].contains("403"),
        "{chat:?}"
    );
    assert_eq!(chat[1], "back online");
}

#[tokio::test(flavor = "multi_thread")]
async fn wait_timer_wakes_with_subtree_report() {
    let seen = Arc::new(Mutex::new(String::new()));
    let s2 = seen.clone();
    let fake = Fake::new(0, move |c| match (c.agent, c.n) {
        (0, 0) => tools(vec![("wait", json!({"seconds": 1}))]),
        (0, _) => {
            *s2.lock() = last_user(c.msgs);
            text("checked")
        }
        _ => complete("x"),
    });
    let rt = start(config(&test_dir("wait")), fake.clone()).await;
    rt.user_chat("monitor".into());
    until(&rt, "timer wake", || fake.calls(0) >= 2).await;
    let s = seen.lock().clone();
    assert!(
        s.contains("system from gondon")
            && s.contains("Timer elapsed")
            && s.contains("Subtree status"),
        "got: {s}"
    );
}

#[tokio::test(flavor = "multi_thread")]
async fn graceful_restart_restores_unread_mail_and_wait_timers() {
    let dir = test_dir("graceful-restart");
    let cfg = config(&dir);
    // Phase 1: a worker calls wait(2), then gets a progress message, which never wakes anyone, so it stays
    // unread in RAM. A graceful restart must keep both the timer and the unread mail.
    let id = {
        let fake = Fake::workers(0, |_| tools(vec![("wait", json!({"seconds": 2}))]));
        let rt = start(cfg.clone(), fake.clone()).await;
        let a = rt.spawn(&orch(&rt), vec![spec("monitor")]).unwrap();
        let id = a[0]["agent_id"].as_u64().unwrap() as AgentId;
        until(&rt, "worker sleeping on wait()", || {
            fake.calls(id) == 1 && status(&rt, id) == Status::Waiting
        })
        .await;
        rt.send(
            None,
            &format!("agent:{id}"),
            MailKind::Progress,
            "unread-marker".into(),
            None,
        )
        .unwrap();
        rt.sched.pause();
        assert_eq!(rt.save_for_restart(), 1, "the unread mail is saved");
        rt.store.flush();
        id
    };
    // Phase 2: a fresh process on the same database.
    let seen = Arc::new(Mutex::new(String::new()));
    let s2 = seen.clone();
    let fake = Fake::workers(0, move |c| {
        *s2.lock() = last_user(c.msgs);
        complete("resumed")
    });
    let rt = start(cfg, fake).await;
    until(&rt, "timer fires after restart", || {
        status(&rt, id) == Status::Completed
    })
    .await;
    let woke_with = seen.lock().clone();
    assert!(
        woke_with.contains("Timer elapsed"),
        "wait() timer re-armed: {woke_with}"
    );
    assert!(
        woke_with.contains("unread-marker"),
        "unread mail restored: {woke_with}"
    );
}

#[tokio::test(flavor = "multi_thread")]
async fn early_wake_voids_pending_timer() {
    let fake = Fake::new(0, |c| match c.n {
        0 => tools(vec![("wait", json!({"seconds": 2}))]),
        _ => text("woken by user"),
    });
    let rt = start(config(&test_dir("stale-timer")), fake.clone()).await;
    rt.user_chat("start".into());
    until(&rt, "sleeping", || {
        fake.calls(0) == 1 && status(&rt, 0) == Status::Waiting
    })
    .await;
    rt.user_chat("hey".into());
    until(&rt, "woken early", || {
        fake.calls(0) == 2 && status(&rt, 0) == Status::Waiting
    })
    .await;
    tokio::time::sleep(Duration::from_millis(2600)).await;
    assert_eq!(
        fake.calls(0),
        2,
        "the voided timer must not cause another model call"
    );
}

#[tokio::test(flavor = "multi_thread")]
async fn mailbox_is_bounded_but_never_drops_steering() {
    let dir = test_dir("mailbox");
    let mut cfg = config(&dir);
    cfg.tools.mailbox_capacity = 3;
    let rt = Runtime::open(cfg, Some(Fake::new(0, |_| text("unused"))))
        .await
        .unwrap();
    let g = gate(&rt);
    let a = rt
        .spawn(
            &orch(&rt),
            vec![SpawnSpec {
                depends_on: vec![g],
                ..spec("idle")
            }],
        )
        .unwrap();
    let id = a[0]["agent_id"].as_u64().unwrap() as AgentId;
    let results: Vec<bool> = (0..5)
        .map(|i| {
            rt.send(
                Some(0),
                &format!("agent:{id}"),
                MailKind::Dm,
                format!("m{i}"),
                None,
            )
            .is_ok()
        })
        .collect();
    assert_eq!(results, vec![true, true, true, false, false]);
    assert!(
        rt.send(
            None,
            &format!("agent:{id}"),
            MailKind::Steer,
            "stop".into(),
            None
        )
        .is_ok(),
        "steering bypasses the cap"
    );
    assert_eq!(rt.registry.get(id).unwrap().mailbox.lock().len(), 4);
}

#[tokio::test(flavor = "multi_thread")]
async fn spawn_limits_are_enforced() {
    let dir = test_dir("limits");
    let mut cfg = config(&dir);
    cfg.limits.max_depth = 1;
    cfg.limits.max_agents = 3;
    let rt = Runtime::open(cfg, Some(Fake::new(0, |_| text("unused"))))
        .await
        .unwrap();
    let a = rt.spawn(&orch(&rt), vec![spec("one")]).unwrap();
    let child = rt
        .registry
        .get(a[0]["agent_id"].as_u64().unwrap() as AgentId)
        .unwrap();
    assert!(
        rt.spawn(&child, vec![spec("too deep")])
            .unwrap_err()
            .contains("max depth")
    );
    assert!(
        rt.spawn(&orch(&rt), vec![spec("x"), spec("y"), spec("z")])
            .unwrap_err()
            .contains("agent limit")
    );
    assert!(
        rt.spawn(
            &orch(&rt),
            vec![SpawnSpec {
                depends_on: vec![999],
                ..spec("bad dep")
            }]
        )
        .is_err()
    );
}

#[tokio::test(flavor = "multi_thread")]
async fn recovery_reruns_only_idempotent_tools() {
    let dir = test_dir("recovery");
    let cfg = config(&dir);
    // Phase 1: an agent "crashes" mid-turn with two unanswered tool calls. The runtime is never started.
    {
        let rt = Runtime::open(cfg.clone(), Some(Fake::new(0, |_| text("unused"))))
            .await
            .unwrap();
        let a = rt.spawn(&orch(&rt), vec![spec("work")]).unwrap();
        let agent = rt
            .registry
            .get(a[0]["agent_id"].as_u64().unwrap() as AgentId)
            .unwrap();
        let calls = vec![
            ToolCall {
                id: "w".into(),
                name: "write_file".into(),
                args: json!({"path": "side_effect.txt", "content": "boom"}),
            },
            ToolCall {
                id: "l".into(),
                name: "list_dir".into(),
                args: json!({}),
            },
        ];
        rt.append(
            &agent,
            &mut vec![],
            Message::Assistant {
                text: String::new(),
                tool_calls: calls,
            },
        );
        agent.state.lock().status = Status::AwaitingTool;
        rt.persist(&agent);
        rt.store.flush();
    }
    // Phase 2: restart on the same database.
    let seen = Arc::new(Mutex::new(vec![]));
    let s2 = seen.clone();
    let fake = Fake::workers(0, move |c| {
        *s2.lock() = tool_texts(c.msgs);
        complete("resumed")
    });
    let rt = start(cfg, fake).await;
    until(&rt, "resumed agent completes", || {
        rt.registry
            .get(1)
            .is_some_and(|a| a.state.lock().status == Status::Completed)
    })
    .await;
    let tools = seen.lock().clone();
    let write = tools
        .iter()
        .find(|t| t.0 == "write_file")
        .expect("write_file answered");
    let list = tools
        .iter()
        .find(|t| t.0 == "list_dir")
        .expect("list_dir answered");
    assert!(
        write.2 && write.1.contains("NOT re-executed"),
        "side-effecting tool reported, not replayed: {write:?}"
    );
    assert!(!list.2, "idempotent tool re-ran: {list:?}");
    assert!(!rt.workspace.join("side_effect.txt").exists());
}

#[tokio::test(flavor = "multi_thread")]
async fn shell_runs_in_workspace_and_timeout_kills() {
    let seen = Arc::new(Mutex::new(vec![]));
    let s2 = seen.clone();
    let fake = Fake::workers(0, move |c| match c.n {
        0 => tools(vec![
            ("shell", json!({"command": "pwd"})),
            ("shell", json!({"command": "sleep 30", "timeout_s": 1})),
        ]),
        _ => {
            *s2.lock() = tool_texts(c.msgs);
            complete("done")
        }
    });
    let rt = start(config(&test_dir("shell")), fake).await;
    let a = rt.spawn(&orch(&rt), vec![spec("shell")]).unwrap();
    let id = a[0]["agent_id"].as_u64().unwrap() as AgentId;
    let t = Instant::now();
    until(&rt, "completes", || status(&rt, id) == Status::Completed).await;
    assert!(
        t.elapsed() < Duration::from_secs(15),
        "timeout must kill the command, not wait 30s"
    );
    let outs = seen.lock().clone();
    let pwd: Value = serde_json::from_str(&outs[0].1).unwrap();
    let ws_name = rt
        .workspace
        .file_name()
        .unwrap()
        .to_string_lossy()
        .to_string();
    assert!(
        pwd["stdout"].as_str().unwrap().contains(&ws_name),
        "cwd is the workspace: {pwd}"
    );
    let slept: Value = serde_json::from_str(&outs[1].1).unwrap();
    assert_eq!(slept["killed"], true);
    assert_eq!(slept["reason"], "timeout");
}

#[cfg(windows)]
#[tokio::test(flavor = "multi_thread")]
async fn windows_sandbox_confines_writes_to_workspace() {
    let outside = std::env::temp_dir().join(format!("gondon-outside-{}.txt", std::process::id()));
    let _ = std::fs::remove_file(&outside);
    let target = outside.display().to_string().replace('\\', "/");
    let seen = Arc::new(Mutex::new(vec![]));
    let s2 = seen.clone();
    let fake = Fake::workers(0, move |c| {
        *s2.lock() = tool_texts(c.msgs);
        match c.n {
            0 => tools(vec![("shell", json!({"command": "echo hi > inside.txt"}))]),
            1 => tools(vec![(
                "shell",
                json!({"command": format!("echo bad > '{target}'")}),
            )]),
            _ => complete("done"),
        }
    });
    let rt = start(config(&test_dir("win-sandbox")), fake).await;
    let a = rt.spawn(&orch(&rt), vec![spec("sandbox")]).unwrap();
    let id = a[0]["agent_id"].as_u64().unwrap() as AgentId;
    until(&rt, "completes", || status(&rt, id) == Status::Completed).await;
    let first: Value = serde_json::from_str(&seen.lock()[0].1).unwrap();
    assert_eq!(first["sandbox"], "job+low-integrity", "{first}");
    assert!(
        rt.workspace.join("inside.txt").exists(),
        "workspace must stay writable: {first}"
    );
    let escaped = outside.exists();
    let _ = std::fs::remove_file(&outside);
    assert!(
        !escaped,
        "sandboxed shell wrote outside the workspace: {:?}",
        seen.lock()[1]
    );
}

#[cfg(unix)]
#[tokio::test(flavor = "multi_thread")]
async fn shell_returns_when_a_background_program_keeps_its_output_open() {
    // A server left running with inherited stdout/stderr must not hold the agent until it exits.
    let cmd = "echo early; echo oops >&2; sleep 25 & echo $! > bg.pid";
    let seen = Arc::new(Mutex::new(vec![]));
    let s2 = seen.clone();
    let fake = Fake::workers(0, move |c| {
        *s2.lock() = tool_texts(c.msgs);
        match c.n {
            0 => tools(vec![("shell", json!({"command": cmd}))]),
            1 => tools(vec![("shell", json!({"command": "echo plain"}))]),
            _ => complete("done"),
        }
    });
    let rt = start(config(&test_dir("background")), fake).await;
    let a = rt.spawn(&orch(&rt), vec![spec("background")]).unwrap();
    let id = a[0]["agent_id"].as_u64().unwrap() as AgentId;
    let t = Instant::now();
    until(&rt, "completes", || status(&rt, id) == Status::Completed).await;
    let took = t.elapsed();
    let pid: i32 = std::fs::read_to_string(rt.workspace.join("bg.pid"))
        .unwrap()
        .trim()
        .parse()
        .unwrap();
    let alive = unsafe { libc::kill(pid, 0) } == 0;
    if alive {
        unsafe { libc::kill(pid, libc::SIGKILL) };
    }
    assert!(
        took < Duration::from_secs(15),
        "the command waited {took:?} for a background program"
    );
    assert!(alive, "the background program itself is left running");
    let outs = seen.lock().clone();
    let bg: Value = serde_json::from_str(&outs[0].1).unwrap();
    assert_eq!(bg["exit_code"], 0, "{bg}");
    assert_eq!(bg["stdout"], "early\n", "output so far is kept: {bg}");
    assert_eq!(bg["stderr"], "oops\n", "{bg}");
    assert!(
        bg["note"].as_str().unwrap_or("").contains("background"),
        "the agent is told why output may be incomplete: {bg}"
    );
    let plain: Value = serde_json::from_str(&outs[1].1).unwrap();
    assert_eq!(plain["stdout"], "plain\n");
    assert!(plain.get("note").is_none(), "no note normally: {plain}");
}

#[cfg(unix)]
#[tokio::test(flavor = "multi_thread")]
async fn timeout_kills_descendants_that_left_the_process_group() {
    // perl moves itself into a new process group (as `timeout`/`setsid` do), records its pid, then hangs.
    let cmd =
        r#"perl -e 'setpgrp(0,0); open(F,">escapee.pid"); print F $$; close F; sleep 300' & wait"#;
    let fake = Fake::workers(0, move |c| match c.n {
        0 => tools(vec![("shell", json!({"command": cmd, "timeout_s": 2}))]),
        _ => complete("done"),
    });
    let rt = start(config(&test_dir("escape")), fake).await;
    let a = rt.spawn(&orch(&rt), vec![spec("escape")]).unwrap();
    let id = a[0]["agent_id"].as_u64().unwrap() as AgentId;
    until(&rt, "completes", || status(&rt, id) == Status::Completed).await;
    let pid: i32 = std::fs::read_to_string(rt.workspace.join("escapee.pid"))
        .unwrap()
        .trim()
        .parse()
        .unwrap();
    tokio::time::sleep(Duration::from_millis(200)).await;
    let alive = unsafe { libc::kill(pid, 0) } == 0;
    if alive {
        unsafe { libc::kill(pid, libc::SIGKILL) };
    }
    assert!(!alive, "process {pid} escaped the timeout kill");
}

#[tokio::test(flavor = "multi_thread")]
async fn file_tools_round_trip_and_refuse_escapes() {
    let seen = Arc::new(Mutex::new(vec![]));
    let s2 = seen.clone();
    let fake = Fake::workers(0, move |c| match c.n {
        0 => tools(vec![(
            "write_file",
            json!({"path": "dir/a.txt", "content": "hello\nworld"}),
        )]),
        1 => tools(vec![
            ("read_file", json!({"path": "dir/a.txt", "offset": 2})),
            (
                "write_file",
                json!({"path": "../escape.txt", "content": "x"}),
            ),
        ]),
        _ => {
            *s2.lock() = tool_texts(c.msgs);
            complete("done")
        }
    });
    let dir = test_dir("files");
    let rt = start(config(&dir), fake).await;
    let a = rt.spawn(&orch(&rt), vec![spec("files")]).unwrap();
    let id = a[0]["agent_id"].as_u64().unwrap() as AgentId;
    until(&rt, "completes", || status(&rt, id) == Status::Completed).await;
    let outs = seen.lock().clone();
    assert_eq!(outs[1].1, "world");
    assert!(outs[2].2, "escape rejected");
    assert!(!dir.join("escape.txt").exists());
}

#[tokio::test(flavor = "multi_thread")]
async fn memory_dedups_supersedes_and_finds() {
    let rt = Runtime::open(
        config(&test_dir("memory")),
        Some(Fake::new(0, |_| text("unused"))),
    )
    .await
    .unwrap();
    let p = |title: &str, content: &str, supersedes| Publish {
        kind: "fact".into(),
        title: title.into(),
        content: content.into(),
        tags: vec!["Physics".into()],
        source: Some(7),
        goal: None,
        confidence: None,
        supersedes,
    };
    let first = rt
        .memory
        .publish(p(
            "speed of light",
            "The speed of light in vacuum is 299792458 m/s.",
            None,
        ))
        .await;
    assert!(first.duplicate_of.is_none());
    let dup = rt
        .memory
        .publish(p(
            "again",
            "the speed of light  in vacuum is 299792458 m/s.",
            None,
        ))
        .await;
    assert_eq!(
        dup.duplicate_of,
        Some(first.id),
        "whitespace/case-insensitive exact duplicate"
    );
    rt.memory
        .publish(p("unrelated", "Bananas are botanically berries.", None))
        .await;
    let fixed = rt
        .memory
        .publish(p(
            "speed of light (exact)",
            "c = 299792458 m/s exactly, by definition of the metre.",
            Some(first.id),
        ))
        .await;

    let hits = rt
        .memory
        .search(
            Query {
                query: "how fast is light in vacuum".into(),
                ..Default::default()
            },
            None,
        )
        .await
        .unwrap();
    let ids: Vec<u64> = hits.iter().filter_map(|h| h["id"].as_u64()).collect();
    assert_eq!(
        ids.first(),
        Some(&fixed.id),
        "correction ranks first: {ids:?}"
    );
    assert!(
        !ids.contains(&first.id),
        "superseded entries hidden by default"
    );
    let tagged = rt
        .memory
        .search(
            Query {
                tag: Some("physics".into()),
                agent: Some(7),
                ..Default::default()
            },
            None,
        )
        .await
        .unwrap();
    assert_eq!(tagged.len(), 2, "tag + source filters, superseded excluded");
}

#[test]
fn context_trimming_keeps_head_and_never_orphans_tool_results() {
    let mut hist = vec![
        Message::System { text: "sys".into() },
        Message::User {
            text: "objective".into(),
        },
    ];
    for i in 0..200 {
        hist.push(Message::Assistant {
            text: String::new(),
            tool_calls: vec![ToolCall {
                id: format!("{i}"),
                name: "t".into(),
                args: json!({}),
            }],
        });
        hist.push(Message::Tool {
            call_id: format!("{i}"),
            name: "t".into(),
            text: "x".repeat(400),
            is_error: false,
        });
    }
    let ctx = build_context(&hist, 3000);
    assert!(matches!(&ctx[0], Message::System { text } if text == "sys"));
    assert!(matches!(&ctx[1], Message::User { text } if text == "objective"));
    assert!(matches!(&ctx[2], Message::User { text } if text.contains("omitted")));
    assert!(
        matches!(ctx[3], Message::Assistant { .. }),
        "tail never starts with an orphaned tool result"
    );
    assert!(ctx.iter().map(Message::est_tokens).sum::<usize>() <= 3000 + 100);
    assert!(
        matches!(ctx.last(), Some(Message::Tool { call_id, .. }) if call_id == "199"),
        "newest kept"
    );
}
