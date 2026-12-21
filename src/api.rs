// HTTP + WebSocket API and embedded web GUI.

use crate::agent::{AgentId, Status};
use crate::memory::Query;
use crate::runtime::{Runtime, hist_item};
use crate::store::json_rows;
use axum::extract::ws::{Message as WsMsg, WebSocket, WebSocketUpgrade};
use axum::extract::{Path, Query as Q, State};
use axum::http::{StatusCode, header};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use parking_lot::Mutex;
use serde::Deserialize;
use serde_json::{Value, json};
use std::collections::HashSet;
use std::sync::atomic::Ordering;
use std::sync::{Arc, LazyLock};
use std::time::Duration;
use sysinfo::{Pid, ProcessRefreshKind, ProcessesToUpdate, System};

type S = State<Arc<Runtime>>;
type R = Result<Json<Value>, (StatusCode, String)>;

fn nf(what: &str) -> (StatusCode, String) {
    (StatusCode::NOT_FOUND, format!("{what} not found"))
}

fn ise(e: impl std::fmt::Display) -> (StatusCode, String) {
    (StatusCode::INTERNAL_SERVER_ERROR, e.to_string())
}

pub fn router(rt: Arc<Runtime>) -> Router {
    Router::new()
        .route(
            "/",
            get(|| async {
                asset(
                    "text/html; charset=utf-8",
                    include_str!("../web/index.html"),
                )
            }),
        )
        .route(
            "/app.js",
            get(|| async {
                asset(
                    "text/javascript; charset=utf-8",
                    include_str!("../web/app.js"),
                )
            }),
        )
        .route(
            "/style.css",
            get(|| async { asset("text/css; charset=utf-8", include_str!("../web/style.css")) }),
        )
        .route(
            "/api/stats",
            get(|State(rt): S| async move { Json(stats(&rt)) }),
        )
        .route("/api/agents", get(agents))
        .route("/api/agents/{id}", get(agent).patch(patch_agent))
        .route("/api/agents/{id}/history", get(history))
        .route("/api/agents/{id}/tools", get(tool_runs))
        .route("/api/agents/{id}/interrupt", post(interrupt))
        .route("/api/agents/{id}/terminate", post(terminate))
        .route("/api/agents/{id}/message", post(message))
        .route("/api/messages", get(messages))
        .route(
            "/api/channels",
            get(|State(rt): S| async move { Json(json!({"items": rt.channels.list()})) }),
        )
        .route(
            "/api/goals",
            get(|State(rt): S| async move { Json(json!({"items": rt.goals.list()})) }),
        )
        .route("/api/goals/{id}", axum::routing::patch(patch_goal))
        .route("/api/memory/search", get(memory_search))
        .route("/api/memory/events", get(memory_events))
        .route("/api/chat", get(chat_history).post(chat))
        .route(
            "/api/limits",
            get(|State(rt): S| async move { limits_json(&rt) }).post(set_limits),
        )
        .route("/api/files", get(files_list))
        .route("/api/files/read", get(files_read))
        .route("/api/approvals", get(approvals))
        .route("/api/restart", post(restart))
        .route("/api/approvals/{id}", post(resolve_approval))
        .route("/api/events", get(events))
        .route("/ws", get(ws))
        .with_state(rt)
}

fn asset(ctype: &'static str, body: &'static str) -> Response {
    (
        [
            (header::CONTENT_TYPE, ctype),
            (header::CACHE_CONTROL, "no-cache"),
        ],
        body,
    )
        .into_response()
}

static SYS: LazyLock<Mutex<(System, f32, u64, usize)>> =
    LazyLock::new(|| Mutex::new((System::new(), 0.0, 0, 0)));

/// Refreshes process CPU/RSS; called once a second by the stats ticker.
fn sample_process() {
    let pid = Pid::from_u32(std::process::id());
    let mut g = SYS.lock();
    g.0.refresh_processes_specifics(
        ProcessesToUpdate::Some(&[pid]),
        true,
        ProcessRefreshKind::nothing().with_cpu().with_memory(),
    );
    if let Some(p) = g.0.process(pid) {
        let (cpu, mem) = (p.cpu_usage(), p.memory());
        let threads = p.tasks().map(|t| t.len()).unwrap_or(0);
        g.1 = cpu;
        g.2 = mem;
        g.3 = threads;
    }
}

pub fn process_rss() -> u64 {
    sample_process();
    SYS.lock().2
}

pub fn stats(rt: &Runtime) -> Value {
    let c = rt.registry.counts();
    let mut agents = json!({"total": c.iter().sum::<usize>()});
    for (s, n) in Status::ALL.iter().zip(c) {
        agents[s.as_str()] = json!(n);
    }
    let (gt, ga, gc, gf) = rt.goals.counts();
    let u = &rt.models.usage;
    let (cpu, rss, threads) = {
        let g = SYS.lock();
        (g.1, g.2, g.3)
    };
    let t = &rt.cfg.models.tiers;
    json!({
        "agents": agents,
        "goals": {"total": gt, "active": ga, "completed": gc, "failed": gf},
        "scheduler": {"max_active": rt.sched.max_active(), "executing": rt.sched.executing.load(Ordering::Relaxed),
                      "queue_len": rt.sched.queue_len(), "turns": rt.sched.turns.load(Ordering::Relaxed),
                      "dispatch_p50_us": rt.sched.dispatch_latency.quantile(0.5), "dispatch_p99_us": rt.sched.dispatch_latency.quantile(0.99)},
        "models": {"orchestrator": rt.cfg.models.orchestrator, "subagent": rt.cfg.models.subagent,
                   "tiers": {"low": t.low, "medium": t.medium, "high": t.high}, "failover": rt.cfg.models.failover},
        "usage": {"requests": u.requests.load(Ordering::Relaxed), "inflight": u.inflight.load(Ordering::Relaxed),
                  "input_tokens": u.input_tokens.load(Ordering::Relaxed), "output_tokens": u.output_tokens.load(Ordering::Relaxed),
                  "cost_usd": u.cost_micro.load(Ordering::Relaxed) as f64 / 1e6, "errors": u.errors.load(Ordering::Relaxed)},
        "memory": {"entries": rt.memory.len(), "embedder": rt.memory.embedder_name(), "searches": rt.memory.searches.load(Ordering::Relaxed)},
        "messages": {"delivered": rt.mails.load(Ordering::Relaxed)},
        "process": {"cpu_percent": cpu, "rss_bytes": rss, "threads": threads},
        "db": {"writes": rt.store.writes.load(Ordering::Relaxed)},
        "pending_approvals": rt.approvals.len(),
        "uptime_s": rt.started.elapsed().as_secs(),
        "restarting": rt.restarting.load(Ordering::Relaxed),
    })
}

#[derive(Deserialize, Default)]
struct RestartReq {
    /// Max seconds to wait for running turns before restarting anyway (they resume after restart).
    drain_s: Option<u64>,
}

async fn restart(State(rt): S, body: Option<Json<RestartReq>>) -> R {
    let drain = body
        .map(|b| b.0)
        .unwrap_or_default()
        .drain_s
        .unwrap_or(120)
        .min(3600);
    if !rt.restart(Duration::from_secs(drain)) {
        return Err((StatusCode::CONFLICT, "restart already in progress".into()));
    }
    Ok(Json(
        json!({"ok": true, "drain_s": drain, "executing": rt.sched.executing.load(Ordering::Relaxed)}),
    ))
}

/// Emits a `stats` event every second.
pub fn start_stats(rt: Arc<Runtime>) {
    tokio::spawn(async move {
        let mut t = tokio::time::interval(Duration::from_secs(1));
        loop {
            t.tick().await;
            tokio::task::spawn_blocking(sample_process).await.ok();
            rt.events.emit("stats", None, stats(&rt));
        }
    });
}

#[derive(Deserialize)]
struct ListQ {
    status: Option<String>,
    q: Option<String>,
    parent: Option<AgentId>,
    offset: Option<usize>,
    limit: Option<usize>,
}

async fn agents(State(rt): S, Q(q): Q<ListQ>) -> Json<Value> {
    let status = q.status.filter(|s| !s.is_empty());
    let (total, items) = rt.registry.list(
        status.as_deref(),
        q.q.as_deref(),
        q.parent,
        q.offset.unwrap_or(0),
        q.limit.unwrap_or(100).min(500),
    );
    Json(json!({"total": total, "items": items}))
}

async fn agent(State(rt): S, Path(id): Path<AgentId>) -> R {
    Ok(Json(
        rt.registry.get(id).ok_or_else(|| nf("agent"))?.detail(),
    ))
}

// ───────── workspace file browser (read-only) ─────────

const FILES_MAX_ENTRIES: usize = 5000;
const FILES_MAX_READ: u64 = 2 * 1024 * 1024;

fn mtime_ms(md: &std::fs::Metadata) -> i64 {
    md.modified()
        .ok()
        .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
        .map_or(0, |d| d.as_millis() as i64)
}

/// Flat listing of the workspace: `[{path, dir, size, mtime}]`, paths relative with `/`.
/// Symlinks are skipped so the walk never leaves the workspace.
async fn files_list(State(rt): S) -> R {
    let root = rt.workspace.clone();
    let (items, truncated) = tokio::task::spawn_blocking(move || {
        let mut out = Vec::new();
        let mut stack = vec![root.clone()];
        let mut truncated = false;
        while let Some(dir) = stack.pop() {
            let Ok(rd) = std::fs::read_dir(&dir) else {
                continue;
            };
            for e in rd.flatten() {
                if out.len() >= FILES_MAX_ENTRIES {
                    truncated = true;
                    break;
                }
                let Ok(ft) = e.file_type() else { continue };
                if ft.is_symlink() {
                    continue;
                }
                let p = e.path();
                let Ok(rel) = p.strip_prefix(&root) else {
                    continue;
                };
                let rel = rel
                    .components()
                    .map(|c| c.as_os_str().to_string_lossy())
                    .collect::<Vec<_>>()
                    .join("/");
                let md = e.metadata().ok();
                let size = md.as_ref().map_or(0, |m| m.len());
                let mtime = md.as_ref().map_or(0, mtime_ms);
                if ft.is_dir() {
                    stack.push(p);
                }
                out.push(json!({"path": rel, "dir": ft.is_dir(), "size": size, "mtime": mtime}));
            }
        }
        (out, truncated)
    })
    .await
    .map_err(ise)?;
    Ok(Json(json!({"items": items, "truncated": truncated})))
}

#[derive(Deserialize)]
struct FileQ {
    path: String,
}

/// Reads one workspace file as text (first 2 MiB). Paths go through the same
/// confinement check as the agents' file tools.
async fn files_read(State(rt): S, Q(q): Q<FileQ>) -> R {
    let path = crate::tools::fs::resolve(&rt.workspace, &q.path)
        .map_err(|e| (StatusCode::BAD_REQUEST, e))?;
    let rel = q.path.clone();
    let v = tokio::task::spawn_blocking(move || -> Result<Value, (StatusCode, String)> {
        let md = std::fs::metadata(&path).map_err(|_| nf("file"))?;
        if !md.is_file() {
            return Err((StatusCode::BAD_REQUEST, "not a file".into()));
        }
        use std::io::Read;
        let mut buf = Vec::new();
        std::fs::File::open(&path)
            .map_err(ise)?
            .take(FILES_MAX_READ)
            .read_to_end(&mut buf)
            .map_err(ise)?;
        let binary = buf.iter().take(8192).any(|&b| b == 0);
        let text = if binary {
            String::new()
        } else {
            String::from_utf8_lossy(&buf).into_owned()
        };
        Ok(json!({
            "path": rel, "size": md.len(), "mtime": mtime_ms(&md),
            "binary": binary, "truncated": md.len() > FILES_MAX_READ, "text": text,
        }))
    })
    .await
    .map_err(ise)??;
    Ok(Json(v))
}

#[derive(Deserialize)]
struct PageQ {
    before: Option<i64>,
    limit: Option<i64>,
    agent: Option<AgentId>,
    channel: Option<String>,
}

async fn history(State(rt): S, Path(id): Path<AgentId>, Q(q): Q<PageQ>) -> R {
    let before = q.before.unwrap_or(i64::MAX);
    let limit = q.limit.unwrap_or(50).clamp(1, 500);
    let rows = rt
        .store
        .read(move |c| {
            let mut st = c.prepare_cached("SELECT seq, data FROM messages WHERE agent = ?1 AND seq < ?2 ORDER BY seq DESC LIMIT ?3")?;
            let r = st.query_map(rusqlite::params![id, before, limit], |r| Ok((r.get::<_, u32>(0)?, r.get::<_, String>(1)?)))?;
            r.collect::<rusqlite::Result<Vec<_>>>()
        })
        .await
        .map_err(ise)?;
    let mut items: Vec<Value> = rows
        .into_iter()
        .filter_map(|(seq, d)| {
            let v: Value = serde_json::from_str(&d).ok()?;
            let m = serde_json::from_value(v["msg"].clone()).ok()?;
            Some(hist_item(seq, v["ts"].as_i64().unwrap_or(0), &m))
        })
        .collect();
    items.reverse();
    Ok(Json(json!({"items": items})))
}

async fn tool_runs(State(rt): S, Path(id): Path<AgentId>, Q(q): Q<PageQ>) -> R {
    let limit = q.limit.unwrap_or(50).clamp(1, 500);
    let items = rt
        .store
        .read(move |c| {
            json_rows(
                c,
                "SELECT data FROM tool_runs WHERE agent = ?1 ORDER BY id DESC LIMIT ?2",
                rusqlite::params![id, limit],
            )
        })
        .await
        .map_err(ise)?;
    Ok(Json(json!({"items": items})))
}

#[derive(Deserialize, Default)]
struct TextBody {
    text: Option<String>,
    priority: Option<u8>,
    note: Option<String>,
    reason: Option<String>,
}

async fn interrupt(State(rt): S, Path(id): Path<AgentId>, body: Option<Json<TextBody>>) -> R {
    let note = body.and_then(|b| b.0.note);
    if rt.interrupt(id, note) {
        Ok(Json(json!({"ok": true})))
    } else {
        Err(nf("agent"))
    }
}

async fn terminate(State(rt): S, Path(id): Path<AgentId>, body: Option<Json<TextBody>>) -> R {
    let reason = body
        .and_then(|b| b.0.reason)
        .unwrap_or_else(|| "terminated by user".into());
    if rt.terminate(id, &reason) {
        Ok(Json(json!({"ok": true})))
    } else {
        Err(nf("agent"))
    }
}

async fn message(State(rt): S, Path(id): Path<AgentId>, Json(b): Json<TextBody>) -> R {
    let text = b
        .text
        .filter(|t| !t.trim().is_empty())
        .ok_or((StatusCode::BAD_REQUEST, "text required".into()))?;
    if id == crate::agent::ORCHESTRATOR {
        rt.user_chat(text);
        return Ok(Json(json!({"ok": true})));
    }
    rt.send(
        None,
        &format!("agent:{id}"),
        crate::irc::MailKind::Steer,
        text,
        None,
    )
    .map_err(|e| (StatusCode::CONFLICT, e))?;
    Ok(Json(json!({"ok": true})))
}

async fn patch_agent(State(rt): S, Path(id): Path<AgentId>, Json(b): Json<TextBody>) -> R {
    let a = rt.registry.get(id).ok_or_else(|| nf("agent"))?;
    if let Some(p) = b.priority {
        let g = {
            let mut st = a.state.lock();
            st.priority = p;
            st.goal_id
        };
        if let Some(g) = g {
            rt.update_goal(g, |g| g.priority = p);
        }
        rt.persist(&a);
        rt.emit_agent(&a);
    }
    Ok(Json(json!({"ok": true})))
}

async fn patch_goal(State(rt): S, Path(id): Path<u64>, Json(b): Json<TextBody>) -> R {
    let p = b
        .priority
        .ok_or((StatusCode::BAD_REQUEST, "priority required".into()))?;
    let g = rt
        .update_goal(id, |g| g.priority = p)
        .ok_or_else(|| nf("goal"))?;
    if let Some(a) = g.agent_id.and_then(|i| rt.registry.get(i)) {
        a.state.lock().priority = p;
        rt.persist(&a);
        rt.emit_agent(&a);
    }
    Ok(Json(json!({"ok": true})))
}

async fn messages(State(rt): S, Q(q): Q<PageQ>) -> R {
    let before = q.before.unwrap_or(i64::MAX);
    let limit = q.limit.unwrap_or(100).clamp(1, 1000);
    let chan = q
        .channel
        .filter(|c| !c.is_empty())
        .map(|c| format!("#{}", c.trim_start_matches('#')));
    let agent = q.agent;
    let rows = rt
        .store
        .read(move |c| {
            let (sql, p): (&str, Vec<rusqlite::types::Value>) = match (&chan, agent) {
                (Some(ch), _) => ("SELECT id, sender, recipient, kind, body, ts, status, goal FROM mail WHERE recipient = ?1 AND id < ?2 ORDER BY id DESC LIMIT ?3",
                                  vec![ch.clone().into(), before.into(), limit.into()]),
                (None, Some(a)) => ("SELECT id, sender, recipient, kind, body, ts, status, goal FROM mail WHERE (sender = ?1 OR recipient = ?4) AND id < ?2 ORDER BY id DESC LIMIT ?3",
                                    vec![(a as i64).into(), before.into(), limit.into(), format!("agent:{a}").into()]),
                (None, None) => ("SELECT id, sender, recipient, kind, body, ts, status, goal FROM mail WHERE id < ?1 ORDER BY id DESC LIMIT ?2",
                                 vec![before.into(), limit.into()]),
            };
            let mut st = c.prepare_cached(sql)?;
            let r = st.query_map(rusqlite::params_from_iter(p), |r| {
                Ok(json!({"id": r.get::<_, i64>(0)?, "from": r.get::<_, Option<i64>>(1)?, "to": r.get::<_, String>(2)?, "kind": r.get::<_, String>(3)?,
                          "body": r.get::<_, String>(4)?, "ts": r.get::<_, i64>(5)?, "status": r.get::<_, String>(6)?, "goal_id": r.get::<_, Option<i64>>(7)?}))
            })?;
            r.collect::<rusqlite::Result<Vec<_>>>()
        })
        .await
        .map_err(ise)?;
    Ok(Json(json!({"items": rows})))
}

async fn memory_search(State(rt): S, Q(q): Q<Query>) -> R {
    let rows = rt.memory.search(q, None).await.map_err(ise)?;
    Ok(Json(json!({"items": rows})))
}

async fn memory_events(State(rt): S, Q(q): Q<PageQ>) -> R {
    let limit = q.limit.unwrap_or(100).clamp(1, 1000);
    let rows = rt
        .store
        .read(move |c| {
            let mut st =
                c.prepare_cached("SELECT id, data FROM mem_events ORDER BY id DESC LIMIT ?1")?;
            let r = st.query_map([limit], |r| {
                Ok((r.get::<_, i64>(0)?, r.get::<_, String>(1)?))
            })?;
            r.collect::<rusqlite::Result<Vec<_>>>()
        })
        .await
        .map_err(ise)?;
    let items: Vec<Value> = rows
        .into_iter()
        .filter_map(|(id, d)| {
            let mut v: Value = serde_json::from_str(&d).ok()?;
            v["id"] = json!(id);
            Some(v)
        })
        .collect();
    Ok(Json(json!({"items": items})))
}

async fn chat_history(State(rt): S, Q(q): Q<PageQ>) -> R {
    let limit = q.limit.unwrap_or(200).clamp(1, 2000);
    let mut rows = rt
        .store
        .read(move |c| {
            let mut st = c.prepare_cached("SELECT role, text, ts FROM chat ORDER BY id DESC LIMIT ?1")?;
            let r = st.query_map([limit], |r| Ok(json!({"role": r.get::<_, String>(0)?, "text": r.get::<_, String>(1)?, "ts": r.get::<_, i64>(2)?})))?;
            r.collect::<rusqlite::Result<Vec<_>>>()
        })
        .await
        .map_err(ise)?;
    rows.reverse();
    Ok(Json(json!({"items": rows})))
}

async fn chat(State(rt): S, Json(b): Json<TextBody>) -> R {
    let text = b
        .text
        .filter(|t| !t.trim().is_empty())
        .ok_or((StatusCode::BAD_REQUEST, "text required".into()))?;
    rt.user_chat(text);
    Ok(Json(json!({"ok": true})))
}

#[derive(Deserialize)]
struct LimitsPatch {
    max_active: Option<usize>,
    max_agents: Option<usize>,
    max_depth: Option<u8>,
    max_children: Option<usize>,
    max_turns: Option<u32>,
    /// In-flight request limit per provider name, e.g. `{"misery": 128}`; applied live.
    provider_concurrency: Option<std::collections::HashMap<String, usize>>,
}

fn limits_json(rt: &Runtime) -> Json<Value> {
    let mut v = json!(*rt.limits.read());
    v["provider_concurrency"] = json!(rt.models.concurrency());
    Json(v)
}

async fn set_limits(
    State(rt): S,
    Json(p): Json<LimitsPatch>,
) -> Result<Json<Value>, (StatusCode, String)> {
    if let Some(pc) = &p.provider_concurrency
        && let Some(bad) = pc
            .keys()
            .find(|k| !rt.models.concurrency().contains_key(*k))
    {
        return Err((StatusCode::BAD_REQUEST, format!("unknown provider {bad}")));
    }
    {
        let mut l = rt.limits.write();
        if let Some(v) = p.max_active {
            l.max_active = v.clamp(1, 4096);
            rt.sched.set_max_active(l.max_active);
        }
        if let Some(v) = p.max_agents {
            l.max_agents = v.max(1);
        }
        if let Some(v) = p.max_depth {
            l.max_depth = v.min(16);
        }
        if let Some(v) = p.max_children {
            l.max_children = v.max(1);
        }
        if let Some(v) = p.max_turns {
            l.max_turns = v;
        }
    }
    for (name, n) in p.provider_concurrency.unwrap_or_default() {
        rt.models.set_concurrency(&name, n);
    }
    Ok(limits_json(&rt))
}

async fn approvals(State(rt): S) -> Json<Value> {
    let items: Vec<Value> = rt.approvals.iter().map(|a| a.info.clone()).collect();
    Json(json!({"items": items}))
}

#[derive(Deserialize)]
struct Decision {
    approve: bool,
}

async fn resolve_approval(State(rt): S, Path(id): Path<u64>, Json(d): Json<Decision>) -> R {
    if rt.resolve_approval(id, d.approve) {
        Ok(Json(json!({"ok": true})))
    } else {
        Err(nf("approval"))
    }
}

async fn events(State(rt): S, Q(q): Q<PageQ>) -> Json<Value> {
    Json(json!({"items": rt.events.recent(q.limit.unwrap_or(100).clamp(1, 500) as usize)}))
}

async fn ws(State(rt): S, up: WebSocketUpgrade) -> impl IntoResponse {
    up.on_upgrade(move |s| ws_loop(rt, s))
}

/// Streams events; `delta` (token stream) only for agents the client subscribed to. Lagging clients skip ahead.
async fn ws_loop(rt: Arc<Runtime>, mut sock: WebSocket) {
    let mut rx = rt.events.subscribe();
    let mut subs: HashSet<AgentId> = HashSet::new();
    loop {
        tokio::select! {
            ev = rx.recv() => match ev {
                Ok(ev) => {
                    if ev.kind == "delta" && !ev.agent_id.is_some_and(|a| subs.contains(&a)) {
                        continue;
                    }
                    let Ok(text) = serde_json::to_string(&*ev) else { continue };
                    if sock.send(WsMsg::Text(text.into())).await.is_err() {
                        return;
                    }
                }
                Err(tokio::sync::broadcast::error::RecvError::Lagged(n)) => {
                    let msg = json!({"seq": 0, "ts": crate::util::now_ms(), "kind": "log", "agent_id": null, "data": {"level": "warn", "text": format!("ws lagged; skipped {n} events")}});
                    if sock.send(WsMsg::Text(msg.to_string().into())).await.is_err() {
                        return;
                    }
                }
                Err(_) => return,
            },
            msg = sock.recv() => match msg {
                Some(Ok(WsMsg::Text(t))) => {
                    if let Ok(v) = serde_json::from_str::<Value>(&t)
                        && let Some(ids) = v.pointer("/subscribe/agents").and_then(Value::as_array) {
                            subs = ids.iter().filter_map(Value::as_u64).map(|x| x as AgentId).collect();
                        }
                }
                Some(Ok(WsMsg::Close(_))) | None | Some(Err(_)) => return,
                _ => {}
            },
        }
    }
}
