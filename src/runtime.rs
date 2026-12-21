// The runtime: agent lifecycle, one-turn step function, mail delivery/wakeups, completion/failure propagation, recovery.

use crate::agent::{Agent, AgentId, AgentState, ORCHESTRATOR, Registry, Status, perm};
use crate::config::{Config, Limits, Policy};
use crate::events::EventBus;
use crate::goals::{DepState, Goal, GoalStatus, Goals};
use crate::irc::{Channels, Mail, MailKind};
use crate::memory::Memory;
use crate::model::{Delta, Message, ModelError, ModelRouter, Provider, ToolCall, Usage};
use crate::prompts;
use crate::scheduler::{Histogram, Scheduler};
use crate::store::{Op, Store, json_rows};
use crate::tools::{Finish, ToolCtx, ToolOut, ToolRegistry};
use crate::util::{clip, clip_note, now_ms};
use dashmap::DashMap;
use parking_lot::RwLock;
use serde::Deserialize;
use serde_json::{Value, json};
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};
use tokio::sync::oneshot;
use tokio_util::sync::CancellationToken;

pub struct Approval {
    pub info: Value,
    tx: oneshot::Sender<bool>,
}

pub struct Runtime {
    pub cfg: Config,
    pub limits: RwLock<Limits>,
    pub registry: Registry,
    pub goals: Goals,
    pub channels: Channels,
    pub sched: Arc<Scheduler>,
    pub models: ModelRouter,
    pub memory: Arc<Memory>,
    pub tools: ToolRegistry,
    /// Per-agent MCP client processes. Empty (no servers) when `cfg.mcp` is empty.
    pub mcp: Arc<crate::mcp::SessionManager>,
    pub store: Arc<Store>,
    pub events: Arc<EventBus>,
    pub approvals: DashMap<u64, Approval>,
    next_approval: AtomicU64,
    next_tool_run: AtomicU64,
    pub workspace: PathBuf,
    pub started: Instant,
    pub mail_latency: Histogram,
    pub mails: AtomicU64,
    pub recovery_ms: AtomicU64,
    /// Set once a graceful restart begins; the GUI shows progress from it.
    pub restarting: std::sync::atomic::AtomicBool,
}

#[derive(Debug, Default, Deserialize)]
pub struct SpawnSpec {
    pub name: Option<String>,
    pub objective: String,
    #[serde(default)]
    pub criteria: String,
    pub priority: Option<u8>,
    pub complexity: Option<String>,
    pub model: Option<String>,
    #[serde(default)]
    pub depends_on: Vec<u64>,
    pub deadline_s: Option<u64>,
    #[serde(default)]
    pub channels: Vec<String>,
    pub permissions: Option<Vec<String>>,
    pub max_retries: Option<u32>,
}

const RESULT_MAIL_CHARS: usize = 600;
const CONDENSE_RESULTS_OVER: usize = 20;

/// Starts every configured MCP server (concurrently, each spawn+handshake+`tools/list` bounded by its
/// `start_timeout_s`) and registers the tools they announce. Any failure only warns: an MCP server can
/// never keep Gondon from booting.
async fn mcp_startup(
    cfg: &Config,
    ws: &std::path::Path,
    tools: &mut ToolRegistry,
) -> Arc<crate::mcp::SessionManager> {
    let probes = cfg.mcp.iter().map(|srv| async move {
        let budget = Duration::from_secs(srv.start_timeout_s.max(1));
        let fut = async {
            let mut client = crate::mcp::McpClient::spawn(Arc::new(srv.to_runtime()), ws).await?;
            client.handshake().await?;
            let infos = client.list_tools(budget, &CancellationToken::new()).await?;
            client.shutdown().await;
            Ok::<_, String>(infos)
        };
        (tokio::time::timeout(budget, fut).await, srv)
    });
    let results = futures::future::join_all(probes).await;
    // Only servers that actually started make it into the manager; the rest contribute no tools.
    let mut ready: Vec<(
        Arc<crate::mcp::McpServer>,
        Vec<crate::mcp::McpToolInfo>,
        Option<Vec<String>>,
    )> = Vec::with_capacity(cfg.mcp.len());
    for (res, srv) in results {
        let infos = match res {
            Ok(Ok(i)) => i,
            Ok(Err(e)) => {
                tracing::warn!(server = %srv.name, %e, "mcp server unavailable; continuing without it");
                continue;
            }
            Err(_) => {
                tracing::warn!(
                    server = %srv.name,
                    timeout_s = srv.start_timeout_s.max(1),
                    "mcp server unavailable; continuing without it"
                );
                continue;
            }
        };
        ready.push((Arc::new(srv.to_runtime()), infos, srv.include.clone()));
    }
    let servers: Vec<Arc<crate::mcp::McpServer>> =
        ready.iter().map(|(s, _, _)| s.clone()).collect();
    let sm = crate::mcp::SessionManager::new(servers, cfg.mcp_max_sessions.max(1));
    sm.set_workspace(ws);
    for (server, infos, include) in ready {
        let n = crate::tools::mcp::n_tools(tools, &server, infos, include.as_ref(), &sm);
        tracing::info!(server = %server.name, tools = n, "mcp server ready");
    }
    sm
}

impl Runtime {
    pub async fn open(
        cfg: Config,
        scripted: Option<Arc<dyn Provider>>,
    ) -> anyhow::Result<Arc<Self>> {
        let t0 = Instant::now();
        std::fs::create_dir_all(&cfg.workspace)?;
        let workspace = dunce::canonicalize(&cfg.workspace)?;
        let store = Arc::new(Store::open(&cfg.data_dir)?);
        let events = Arc::new(EventBus::new());
        let embedder =
            crate::memory::embed::load(cfg.memory.model_dir.as_deref(), cfg.memory.hash_dim)?;
        let memory = Memory::open(
            embedder,
            store.clone(),
            events.clone(),
            cfg.memory.dedup_threshold,
        )?;
        let models = ModelRouter::new(&cfg, scripted)?;
        // MCP servers are started before the Arc is shared (tool registration needs `&mut`); a server
        // that fails to start is skipped with a warning — it must never keep Gondon from booting.
        let mut tools = ToolRegistry::builtin();
        let mcp = mcp_startup(&cfg, &workspace, &mut tools).await;
        let rt = Arc::new(Self {
            limits: RwLock::new(cfg.limits.clone()),
            sched: Scheduler::new(cfg.limits.max_active),
            registry: Registry::new(),
            goals: Goals::new(),
            channels: Channels::new(),
            models,
            memory,
            tools,
            mcp,
            store,
            events,
            approvals: DashMap::new(),
            next_approval: AtomicU64::new(1),
            next_tool_run: AtomicU64::new(1),
            workspace,
            started: Instant::now(),
            mail_latency: Histogram::default(),
            mails: AtomicU64::new(0),
            recovery_ms: AtomicU64::new(0),
            restarting: false.into(),
            cfg,
        });
        rt.recover()?;
        rt.recovery_ms
            .store(t0.elapsed().as_millis() as u64, Ordering::Relaxed);
        Ok(rt)
    }

    /// Starts the dispatcher and maintenance loops.
    pub fn start(self: &Arc<Self>) {
        let rt = self.clone();
        tokio::spawn(self.sched.clone().run(move |id| rt.clone().step(id)));
        if self.mcp.has_servers() {
            self.mcp.clone().spawn_reaper();
        }
        let rt = self.clone();
        tokio::spawn(async move {
            let mut tick = tokio::time::interval(Duration::from_secs(1));
            let mut n = 0u64;
            loop {
                tick.tick().await;
                rt.check_deadlines();
                n += 1;
                if n.is_multiple_of(3600) {
                    let m = &rt.cfg.memory;
                    let dropped = rt.memory.retain(m.retention_days, m.max_entries);
                    if dropped > 0 {
                        tracing::info!(dropped, "memory retention purge");
                    }
                }
            }
        });
    }

    // ---------- persistence helpers ----------

    pub fn persist(&self, a: &Agent) {
        self.store.put(Op::Agent {
            id: a.id,
            data: a.persist_json(),
        });
    }

    pub fn emit_agent(&self, a: &Agent) {
        self.events.emit("agent", Some(a.id), a.summary());
    }

    fn save_goal(&self, g: &Goal) {
        self.store.put(Op::Goal {
            id: g.id,
            data: serde_json::to_string(g).unwrap_or_default(),
        });
        self.events.emit(
            "goal",
            g.agent_id,
            serde_json::to_value(g).unwrap_or_default(),
        );
    }

    pub fn update_goal(&self, id: u64, f: impl FnOnce(&mut Goal)) -> Option<Goal> {
        let (_, g) = self.goals.update(id, f)?;
        self.save_goal(&g);
        Some(g)
    }

    fn set_status(&self, a: &Agent, status: Status, activity: &str) {
        {
            let mut st = a.state.lock();
            st.status = status;
            st.activity = activity.to_string();
            st.last_active_at = now_ms();
        }
        self.emit_agent(a);
    }

    pub fn set_activity(&self, a: &Agent, activity: String) {
        a.state.lock().activity = activity;
        self.emit_agent(a);
    }

    /// Appends a conversation message (in-memory cache if loaded, SQLite always) and emits it.
    pub(crate) fn append(&self, a: &Agent, hist: &mut Vec<Message>, msg: Message) {
        let seq = {
            let mut st = a.state.lock();
            st.hist_len += 1;
            st.hist_len - 1
        };
        let ts = now_ms();
        let item = hist_item(seq, ts, &msg);
        self.store.put(Op::Msg {
            agent: a.id,
            seq,
            data: json!({"ts": ts, "msg": &msg}).to_string(),
        });
        self.events.emit("history", Some(a.id), item);
        hist.push(msg);
    }

    /// Loads the full conversation (`Store::read` waits for this agent's queued writes to commit).
    async fn load_history(&self, id: AgentId) -> Vec<Message> {
        self.store
            .read(move |c| {
                json_rows(
                    c,
                    "SELECT data FROM messages WHERE agent = ?1 ORDER BY seq",
                    [id],
                )
            })
            .await
            .unwrap_or_default()
            .into_iter()
            .filter_map(|v| serde_json::from_value(v["msg"].clone()).ok())
            .collect()
    }

    // ---------- scheduling ----------

    /// Queues the agent for a turn unless it is already queued, finished, or blocked.
    pub fn enqueue(&self, a: &Agent) {
        let prio = {
            let mut st = a.state.lock();
            if st.queued || st.status.terminal() || st.status == Status::Blocked {
                return;
            }
            st.queued = true;
            if matches!(st.status, Status::Idle | Status::Waiting) {
                st.status = Status::Runnable;
                st.activity = "queued".into();
            }
            st.priority
        };
        self.emit_agent(a);
        self.sched.push(a.root, a.id, prio);
    }

    fn live_children(&self, a: &Agent) -> usize {
        let kids = a.state.lock().children.clone();
        kids.iter()
            .filter(|c| {
                self.registry
                    .get(**c)
                    .is_some_and(|c| !c.state.lock().status.terminal())
            })
            .count()
    }

    // ---------- messaging ----------

    /// Delivers mail to one agent's bounded mailbox and wakes it per the mail kind. Returns delivery status.
    pub fn deliver(&self, to: &Agent, mail: Arc<Mail>) -> &'static str {
        let cap = self.cfg.tools.mailbox_capacity;
        {
            if to.state.lock().status.terminal() {
                return "rejected";
            }
            let mut mb = to.mailbox.lock();
            // Results and steering are never dropped: they are bounded by child count and supervisor actions.
            if mb.len() >= cap
                && !matches!(
                    mail.kind,
                    MailKind::Result | MailKind::Steer | MailKind::System
                )
            {
                if mail.kind == MailKind::Progress {
                    return "rejected";
                }
                match mb.iter().position(|m| m.kind == MailKind::Progress) {
                    Some(i) => {
                        mb.remove(i);
                    }
                    None => return "rejected",
                }
            }
            mb.push_back(mail.clone());
        }
        self.mails.fetch_add(1, Ordering::Relaxed);
        let wake = match mail.kind {
            MailKind::Progress => false,
            // A parent sleeping on children wakes once, when the last one reports.
            MailKind::Result => {
                to.id == ORCHESTRATOR && mail.from.is_none() || self.live_children(to) == 0
            }
            k => k.wakes(),
        };
        if wake && matches!(to.state.lock().status, Status::Waiting | Status::Idle) {
            self.enqueue(to);
        }
        "delivered"
    }

    /// Sends mail to "N"/"agent:N", "#channel", "*" or "parent". Returns a delivery report.
    pub fn send(
        &self,
        from: Option<AgentId>,
        to: &str,
        kind: MailKind,
        body: String,
        goal: Option<u64>,
    ) -> Result<Value, String> {
        let to = to.trim();
        let ts = now_ms();
        let mk = |to: String, kind: MailKind| {
            Arc::new(Mail {
                id: self.channels.next_mail_id(),
                from,
                to,
                kind,
                body: body.clone(),
                ts,
                goal_id: goal,
            })
        };
        let (mail, targets): (Arc<Mail>, Vec<AgentId>) = if let Some(ch) = to.strip_prefix('#') {
            let members = self
                .channels
                .fanout(ch, from)
                .ok_or_else(|| format!("no channel #{ch}"))?;
            (
                mk(
                    format!("#{ch}"),
                    if kind == MailKind::Dm {
                        MailKind::Channel
                    } else {
                        kind
                    },
                ),
                members,
            )
        } else if to == "*" {
            let all = self
                .registry
                .agents
                .iter()
                .filter(|a| Some(a.id) != from && !a.state.lock().status.terminal())
                .map(|a| a.id)
                .collect();
            (
                mk(
                    "*".into(),
                    if kind == MailKind::Dm {
                        MailKind::Broadcast
                    } else {
                        kind
                    },
                ),
                all,
            )
        } else {
            let id: AgentId = if to == "parent" {
                from.and_then(|f| self.registry.get(f))
                    .and_then(|a| a.parent)
                    .ok_or("no parent")?
            } else {
                to.trim_start_matches("agent:").parse().map_err(|_| {
                    format!("bad recipient '{to}': use an agent id, #channel, * or parent")
                })?
            };
            (mk(format!("agent:{id}"), kind), vec![id])
        };
        let mut delivered = 0;
        let mut rejected = vec![];
        for t in &targets {
            match self.registry.get(*t) {
                Some(a) if self.deliver(&a, mail.clone()) == "delivered" => delivered += 1,
                _ => rejected.push(*t),
            }
        }
        let status = if targets.is_empty() || delivered > 0 {
            "delivered"
        } else {
            "rejected"
        };
        self.store.put(Op::Mail {
            id: mail.id,
            sender: from,
            to: mail.to.clone(),
            kind: mail.kind.as_str(),
            goal,
            ts,
            status,
            body: mail.body.clone(),
        });
        self.events.emit("mail", from, mail.json(status));
        if targets.len() == 1 && delivered == 0 {
            return Err(format!(
                "mail rejected: recipient {} unknown, finished, or mailbox full",
                targets[0]
            ));
        }
        Ok(json!({"mail_id": mail.id, "delivered": delivered, "rejected": rejected}))
    }

    /// User message to the orchestrator chat.
    pub fn user_chat(&self, text: String) {
        let ts = now_ms();
        self.store.put(Op::Chat {
            role: "user",
            text: text.clone(),
            ts,
        });
        self.events.emit(
            "chat",
            Some(ORCHESTRATOR),
            json!({"role": "user", "text": text, "ts": ts}),
        );
        let _ = self.send(None, "agent:0", MailKind::Steer, text, None);
    }

    /// Renders drained mail for the context; floods of child results are condensed to keep context bounded.
    fn render_mail(&self, mails: &[Arc<Mail>]) -> String {
        let name = |id: Option<AgentId>| {
            id.and_then(|i| self.registry.get(i))
                .map(|a| a.state.lock().name.clone())
                .unwrap_or_default()
        };
        let results = mails.iter().filter(|m| m.kind == MailKind::Result).count();
        let now = now_ms();
        let mut out = String::new();
        for m in mails {
            self.mail_latency
                .record(((now - m.ts).max(0) as u64) * 1000);
            if results > CONDENSE_RESULTS_OVER && m.kind == MailKind::Result {
                continue;
            }
            out.push_str(&m.render(&name(m.from)));
            out.push('\n');
        }
        if results > CONDENSE_RESULTS_OVER {
            out.push_str(&format!("[{results} child results arrived; condensed. Use agent_info(id) for full results]\n"));
            for m in mails.iter().filter(|m| m.kind == MailKind::Result) {
                out.push_str(&format!(
                    "- agent {}: {}\n",
                    m.from.unwrap_or(0),
                    clip(&m.body, 140)
                ));
            }
        }
        out
    }

    // ---------- agent creation ----------

    pub fn ensure_orchestrator(self: &Arc<Self>) {
        if self.registry.get(ORCHESTRATOR).is_some() {
            return;
        }
        let st = AgentState {
            name: "orchestrator".into(),
            objective: "Serve the user: decompose requests, run and supervise subagents, synthesise results.".into(),
            criteria: String::new(),
            status: Status::Waiting,
            activity: "waiting for user".into(),
            model: self.cfg.models.orchestrator.clone(),
            goal_id: None,
            priority: 200,
            created_at: now_ms(),
            last_active_at: now_ms(),
            children: vec![],
            channels: vec!["general".into()],
            turns: 0,
            usage: Usage::default(),
            result: None,
            error: None,
            perms: perm::ALL,
            hist_len: 0,
            history: None,
            queued: false,
            sleep_gen: 0,
            wake_at: None,
            pending_mail: vec![],
        };
        let a = Arc::new(Agent {
            id: ORCHESTRATOR,
            parent: None,
            depth: 0,
            root: ORCHESTRATOR,
            state: parking_lot::Mutex::new(st),
            mailbox: Default::default(),
            cancel: Default::default(),
        });
        self.channels
            .join("general", ORCHESTRATOR, Some("all agents"));
        let mut hist = vec![];
        self.append(
            &a,
            &mut hist,
            Message::System {
                text: prompts::orchestrator(self),
            },
        );
        self.registry.insert(a.clone());
        self.persist(&a);
    }

    fn default_perms(&self) -> u16 {
        let t = &self.cfg.tools;
        let mut p = perm::BASIC | perm::FILE_READ | perm::SPAWN | perm::SUPERVISE;
        if t.shell_subagent != Policy::Deny {
            p |= perm::SHELL;
        }
        if t.file_write_subagent != Policy::Deny {
            p |= perm::FILE_WRITE;
        }
        if t.network_subagent != Policy::Deny {
            p |= perm::NETWORK;
        }
        p
    }

    /// Policy for a tool permission bit given the caller's role.
    pub fn policy(&self, bit: u16, orchestrator: bool) -> Policy {
        let t = &self.cfg.tools;
        match bit {
            perm::SHELL if orchestrator => t.shell_orchestrator,
            perm::SHELL => t.shell_subagent,
            perm::FILE_WRITE if !orchestrator => t.file_write_subagent,
            perm::NETWORK if !orchestrator => t.network_subagent,
            _ => Policy::Allow,
        }
    }

    /// Creates subagents under `parent` within limits. All-or-nothing.
    pub fn spawn(
        self: &Arc<Self>,
        parent: &Arc<Agent>,
        specs: Vec<SpawnSpec>,
    ) -> Result<Vec<Value>, String> {
        let lim = self.limits.read().clone();
        let n = specs.len();
        if n == 0 {
            return Err("no agents specified".into());
        }
        let depth = parent.depth + 1;
        if depth > lim.max_depth {
            return Err(format!(
                "max depth {} reached; do the work yourself",
                lim.max_depth
            ));
        }
        let (parent_goal, parent_perms, kids) = {
            let st = parent.state.lock();
            (st.goal_id, st.perms, st.children.len())
        };
        if parent.id != ORCHESTRATOR && kids + n > lim.max_children {
            return Err(format!(
                "max {} children per agent (have {kids})",
                lim.max_children
            ));
        }
        let live = self
            .registry
            .agents
            .iter()
            .filter(|a| !a.state.lock().status.terminal())
            .count();
        if live + n > lim.max_agents {
            return Err(format!(
                "agent limit {} reached ({live} live)",
                lim.max_agents
            ));
        }
        for s in &specs {
            if s.objective.trim().is_empty() {
                return Err("every agent needs an objective".into());
            }
            self.goals.validate_deps(None, parent_goal, &s.depends_on)?;
        }
        let mut out = Vec::with_capacity(n);
        for s in specs {
            out.push(self.spawn_one(parent, s, depth, parent_goal, parent_perms, &lim));
        }
        self.persist(parent);
        self.emit_agent(parent);
        Ok(out)
    }

    fn spawn_one(
        self: &Arc<Self>,
        parent: &Arc<Agent>,
        s: SpawnSpec,
        depth: u8,
        parent_goal: Option<u64>,
        parent_perms: u16,
        lim: &Limits,
    ) -> Value {
        let id = self.registry.next_id();
        let gid = self.goals.next_id();
        let tiers = &self.cfg.models.tiers;
        let model = s
            .model
            .filter(|m| self.models.known(m))
            .or_else(|| match s.complexity.as_deref() {
                Some("low") => tiers.low.clone(),
                Some("medium") => tiers.medium.clone(),
                Some("high") => tiers.high.clone(),
                _ => None,
            })
            .unwrap_or_else(|| self.cfg.models.subagent.clone());
        let mut perms = parent_perms & self.default_perms() & !perm::BROADCAST;
        if let Some(req) = &s.permissions {
            perms &= req
                .iter()
                .map(|p| perm::parse(p))
                .fold(perm::BASIC | perm::FILE_READ, |a, b| a | b);
        }
        if depth >= lim.max_depth {
            perms &= !perm::SPAWN;
        }
        let priority = s
            .priority
            .unwrap_or_else(|| parent.state.lock().priority.saturating_sub(10).max(1));
        let blocked = matches!(self.goals.dep_state(&s.depends_on), DepState::Waiting);
        let name = s
            .name
            .filter(|n| !n.is_empty())
            .unwrap_or_else(|| format!("agent-{id}"));
        let goal = Goal {
            id: gid,
            parent: parent_goal,
            title: clip(&s.objective, 200).to_string(),
            criteria: s.criteria.clone(),
            agent_id: Some(id),
            status: if blocked {
                GoalStatus::Blocked
            } else {
                GoalStatus::Pending
            },
            priority,
            progress: 0.0,
            deps: s.depends_on.clone(),
            deadline: s.deadline_s.map(|d| now_ms() + d as i64 * 1000),
            result: None,
            error: None,
            created_at: now_ms(),
            retries: 0,
            max_retries: s.max_retries.unwrap_or(1).min(5),
        };
        self.goals.insert(goal.clone());
        self.save_goal(&goal);
        let mut channels = s.channels.clone();
        channels.push("general".into());
        channels.dedup();
        let st = AgentState {
            name,
            objective: s.objective,
            criteria: s.criteria,
            status: if blocked {
                Status::Blocked
            } else {
                Status::Idle
            },
            activity: if blocked {
                "waiting on dependencies".into()
            } else {
                "created".into()
            },
            model,
            goal_id: Some(gid),
            priority,
            created_at: now_ms(),
            last_active_at: now_ms(),
            children: vec![],
            channels: channels.clone(),
            turns: 0,
            usage: Usage::default(),
            result: None,
            error: None,
            perms,
            hist_len: 0,
            history: None,
            queued: false,
            sleep_gen: 0,
            wake_at: None,
            pending_mail: vec![],
        };
        let a = Arc::new(Agent {
            id,
            parent: Some(parent.id),
            depth,
            root: if parent.id == ORCHESTRATOR {
                id
            } else {
                parent.root
            },
            state: parking_lot::Mutex::new(st),
            mailbox: Default::default(),
            cancel: Default::default(),
        });
        for c in &channels {
            self.channels.join(c, id, None);
        }
        parent.state.lock().children.push(id);
        self.registry.insert(a.clone());
        self.seed_history(&a, None);
        self.persist(&a);
        self.emit_agent(&a);
        if !blocked {
            self.enqueue(&a);
        }
        json!({"agent_id": id, "goal_id": gid, "model": a.state.lock().model, "blocked": blocked})
    }

    /// Writes the system prompt and objective as the first two messages.
    fn seed_history(&self, a: &Agent, previous_failure: Option<&str>) {
        let mut hist = vec![];
        self.append(
            a,
            &mut hist,
            Message::System {
                text: prompts::subagent(self, a),
            },
        );
        let mut task = prompts::task(self, a);
        if let Some(e) = previous_failure {
            task.push_str(&format!(
                "\n\nA previous attempt at this goal failed: {e}\nAvoid repeating that failure."
            ));
        }
        self.append(a, &mut hist, Message::User { text: task });
    }

    // ---------- the turn ----------

    /// Runs one turn: drain mail, call the model, run tools, then requeue, sleep, or finish.
    pub async fn step(self: Arc<Self>, id: AgentId) {
        let Some(a) = self.registry.get(id) else {
            return;
        };
        let (cancel, cached) = {
            let mut st = a.state.lock();
            st.queued = false;
            // Any wake voids a pending wait() timer; the agent can call wait again.
            st.sleep_gen += 1;
            st.wake_at = None;
            if st.status.terminal() || st.status == Status::Blocked {
                return;
            }
            st.status = Status::Executing;
            st.activity = "preparing turn".into();
            st.last_active_at = now_ms();
            (a.cancel.lock().clone(), st.history.take())
        };
        self.emit_agent(&a);
        let mut hist = match cached {
            Some(h) => h,
            None => self.load_history(id).await,
        };
        self.recover_dangling_tools(&a, &mut hist).await;
        let mails: Vec<Arc<Mail>> = a.mailbox.lock().drain(..).collect();
        if !mails.is_empty() {
            let text = self.render_mail(&mails);
            self.append(&a, &mut hist, Message::User { text });
        }
        let nothing_new = matches!(hist.last(), Some(Message::Assistant { tool_calls, .. }) if tool_calls.is_empty());
        if nothing_new {
            return self.sleep(&a, hist, "waiting for mail");
        }
        let (model, perms, turns) = {
            let st = a.state.lock();
            (st.model.clone(), st.perms, st.turns)
        };
        let cap = self.limits.read().max_turns;
        if cap > 0 && turns >= cap && id != ORCHESTRATOR {
            a.state.lock().history = None;
            return self.fail(&a, format!("turn budget exhausted ({turns} turns)"), true);
        }
        let specs = self.tools.specs_for(perms, id == ORCHESTRATOR);
        let ctx = build_context(&hist, self.context_budget(&model));
        self.set_status(&a, Status::AwaitingModel, "thinking");
        let events = self.events.clone();
        let mut buf = String::new();
        let mut buf_reasoning = false;
        let mut last = Instant::now();
        let flush = |buf: &mut String, reasoning: bool| {
            if !buf.is_empty() {
                events.emit(
                    "delta",
                    Some(id),
                    json!({"text": std::mem::take(buf), "reasoning": reasoning}),
                );
            }
        };
        let mut on_delta = |d: Delta<'_>| {
            let (t, r) = match d {
                Delta::Text(t) => (t, false),
                Delta::Reasoning(t) => (t, true),
            };
            if r != buf_reasoning {
                flush(&mut buf, buf_reasoning);
                buf_reasoning = r;
            }
            buf.push_str(t);
            if buf.len() >= 160 || last.elapsed() > Duration::from_millis(120) {
                flush(&mut buf, buf_reasoning);
                last = Instant::now();
            }
        };
        let res = self
            .models
            .chat(&model, &ctx, &specs, &mut on_delta, &cancel)
            .await;
        if !buf.is_empty() {
            self.events.emit(
                "delta",
                Some(id),
                json!({"text": buf, "reasoning": buf_reasoning}),
            );
        }
        let (resp, served) = match res {
            Ok(r) => r,
            Err(ModelError::Cancelled) => return self.interrupted(&a, hist),
            Err(e) => {
                a.state.lock().history = None;
                return self.fail(&a, format!("model error: {e}"), true);
            }
        };
        {
            let mut st = a.state.lock();
            st.usage.add(&resp.usage);
            st.turns += 1;
            if served != model {
                st.activity = format!("served by failover {served}");
            }
        }
        // Reasoning models can burn the whole output budget thinking and return nothing. Don't treat that as an
        // answer (which would end the turn silently): tell the model and retry, bounded by max_turns.
        if resp.tool_calls.is_empty() && resp.text.trim().is_empty() {
            let why = if resp.stop == "length" {
                "hit the output token limit before answering"
            } else {
                "was empty"
            };
            self.append(
                &a,
                &mut hist,
                Message::User {
                    text: format!("[gondon] Your previous response {why}. Think briefly and act now: call tools or reply in text."),
                },
            );
            a.state.lock().history = Some(hist);
            self.persist(&a);
            return self.enqueue(&a);
        }
        let calls = resp.tool_calls.clone();
        self.append(
            &a,
            &mut hist,
            Message::Assistant {
                text: resp.text.clone(),
                tool_calls: resp.tool_calls,
            },
        );
        if calls.is_empty() {
            return self.end_turn_text(&a, hist, resp.text);
        }
        let names: Vec<&str> = calls.iter().map(|c| c.name.as_str()).collect();
        self.set_status(
            &a,
            Status::AwaitingTool,
            &format!("running {}", names.join(", ")),
        );
        let outs =
            futures::future::join_all(calls.iter().map(|c| self.run_tool(&a, c, &cancel, false)))
                .await;
        let mut finish = None;
        for (c, out) in calls.iter().zip(outs) {
            // Complete/Fail outrank Sleep regardless of call order in the batch.
            if matches!(out.finish, Some(Finish::Complete(_) | Finish::Fail(_)))
                || (finish.is_none() && out.finish.is_some())
            {
                finish = out.finish;
            }
            let text = clip_note(out.text, self.cfg.tools.output_chars);
            self.append(
                &a,
                &mut hist,
                Message::Tool {
                    call_id: c.id.clone(),
                    name: c.name.clone(),
                    text,
                    is_error: out.is_error,
                },
            );
        }
        match finish {
            Some(Finish::Complete(v)) => {
                drop(hist);
                self.complete(&a, v)
            }
            Some(Finish::Fail(e)) => self.fail(&a, e, false),
            Some(Finish::Sleep(d)) => self.sleep_for(&a, hist, d),
            None if cancel.is_cancelled() => self.interrupted(&a, hist),
            None => {
                a.state.lock().history = Some(hist);
                self.persist(&a);
                self.enqueue(&a);
            }
        }
    }

    fn end_turn_text(self: &Arc<Self>, a: &Arc<Agent>, hist: Vec<Message>, text: String) {
        if a.id == ORCHESTRATOR {
            let ts = now_ms();
            self.store.put(Op::Chat {
                role: "orchestrator",
                text: text.clone(),
                ts,
            });
            self.events.emit(
                "chat",
                Some(ORCHESTRATOR),
                json!({"role": "orchestrator", "text": text, "ts": ts}),
            );
            a.state.lock().error = None;
            return self.sleep(a, hist, "waiting for user");
        }
        let live = self.live_children(a);
        if live > 0 {
            return self.sleep(a, hist, &format!("waiting on {live} children"));
        }
        self.complete(a, json!({"summary": text}));
    }

    /// The orchestrator is the user's only entry point, so it never becomes terminal: a failed turn
    /// (provider down, auth, Cloudflare block...) is reported in chat and it goes back to waiting with its
    /// history and subagents intact. The user's next message retries.
    fn orchestrator_error(self: &Arc<Self>, a: &Arc<Agent>, err: &str) {
        let text = format!("Error: {err}");
        let ts = now_ms();
        self.store.put(Op::Chat {
            role: "orchestrator",
            text: text.clone(),
            ts,
        });
        self.events.emit(
            "chat",
            Some(ORCHESTRATOR),
            json!({"role": "orchestrator", "text": text, "ts": ts}),
        );
        {
            let mut st = a.state.lock();
            st.status = Status::Waiting;
            st.activity = "error; send a message to retry".into();
            st.error = Some(clip(err, 2000).to_string());
        }
        tracing::warn!(%err, "orchestrator turn failed; waiting for user");
        self.persist(a);
    }

    /// Ends the turn: drop the history cache (idle agents keep no conversation in RAM) and re-check mail.
    fn sleep(&self, a: &Agent, hist: Vec<Message>, why: &str) {
        drop(hist);
        self.set_status(a, Status::Waiting, why);
        self.persist(a);
        // Mail that arrived while we were executing found us non-Waiting and did not enqueue.
        let pending_wake = a
            .mailbox
            .lock()
            .iter()
            .any(|m| m.kind.wakes() && m.kind != MailKind::Result)
            || {
                let has_result = a.mailbox.lock().iter().any(|m| m.kind == MailKind::Result);
                has_result && self.live_children(a) == 0
            };
        if pending_wake {
            self.enqueue(a);
        }
    }

    /// Parks the agent for `d`. Mail still wakes it early (normal rules); otherwise a timer wakes it with a
    /// status report of its subtree. A generation counter voids timers from earlier sleeps.
    fn sleep_for(self: &Arc<Self>, a: &Arc<Agent>, hist: Vec<Message>, d: Duration) {
        let deadline = now_ms() + d.as_millis() as i64;
        let generation = {
            let mut st = a.state.lock();
            st.sleep_gen += 1;
            st.wake_at = Some(deadline);
            st.sleep_gen
        };
        // `sleep` persists the state, wake_at included, so a restart can re-arm this timer.
        self.sleep(
            a,
            hist,
            &format!("monitoring; next check in {}s", d.as_secs()),
        );
        self.arm_timer(a, generation, deadline);
    }

    /// Delivers a timer-elapsed status report at `deadline` (unix ms) unless the agent woke since.
    fn arm_timer(self: &Arc<Self>, a: &Arc<Agent>, generation: u64, deadline: i64) {
        let (rt, a) = (self.clone(), a.clone());
        tokio::spawn(async move {
            tokio::time::sleep(Duration::from_millis((deadline - now_ms()).max(0) as u64)).await;
            {
                let mut st = a.state.lock();
                if st.sleep_gen != generation || st.status != Status::Waiting {
                    return;
                }
                st.wake_at = None;
            }
            let body = format!("Timer elapsed. {}", rt.subtree_report(&a));
            let mail = Arc::new(Mail {
                id: rt.channels.next_mail_id(),
                from: None,
                to: format!("agent:{}", a.id),
                kind: MailKind::System,
                body,
                ts: now_ms(),
                goal_id: None,
            });
            rt.deliver(&a, mail);
        });
    }

    /// Saves every unread mailbox into agent state so startup recovery can restore it (wait() deadlines are
    /// already persisted). Call with the scheduler paused. Returns the number of saved messages.
    pub(crate) fn save_for_restart(&self) -> usize {
        let mut saved = 0;
        for a in self.registry.agents.iter() {
            let mail: Vec<Mail> = a.mailbox.lock().iter().map(|m| (**m).clone()).collect();
            if !mail.is_empty() {
                saved += mail.len();
                a.state.lock().pending_mail = mail;
                self.persist(&a);
            }
        }
        saved
    }

    /// Graceful restart: stop dispatching, let running turns finish (up to `drain`), save every unread
    /// mailbox into agent state, flush SQLite, then re-exec the binary (picking up a rebuilt binary and
    /// edited config). Startup recovery restores mailboxes and `wait` timers, so the run resumes as it was.
    /// Returns false if a restart is already in progress.
    pub fn restart(self: &Arc<Self>, drain: Duration) -> bool {
        if self.restarting.swap(true, Ordering::SeqCst) {
            return false;
        }
        self.sched.pause();
        let rt = self.clone();
        tokio::spawn(async move {
            let t0 = Instant::now();
            let executing = || rt.sched.executing.load(Ordering::Relaxed);
            tracing::info!(executing = executing(), "restart: draining running turns");
            rt.events.emit(
                "restart",
                None,
                json!({"phase": "draining", "executing": executing()}),
            );
            while executing() > 0 && t0.elapsed() < drain {
                tokio::time::sleep(Duration::from_millis(250)).await;
            }
            let abandoned = executing();
            let saved = rt.save_for_restart();
            let store = rt.store.clone();
            let _ = tokio::task::spawn_blocking(move || store.flush()).await;
            tracing::info!(
                abandoned,
                saved_mail = saved,
                "restart: state saved; re-executing"
            );
            rt.events.emit(
                "restart",
                None,
                json!({"phase": "exec", "abandoned_turns": abandoned, "saved_mail": saved}),
            );
            tokio::time::sleep(Duration::from_millis(200)).await; // let the event reach clients
            let err = crate::util::reexec();
            // Only reached if exec failed: carry on serving rather than leave a dead process.
            tracing::error!("restart failed, resuming in place: {err}");
            for a in rt.registry.agents.iter() {
                a.state.lock().pending_mail.clear();
            }
            rt.restarting.store(false, Ordering::SeqCst);
            rt.sched.resume();
            rt.events.emit(
                "restart",
                None,
                json!({"phase": "failed", "error": err.to_string()}),
            );
        });
        true
    }

    /// Compact status of the agent's descendants (depth-first, capped) for monitoring check-ins.
    pub fn subtree_report(&self, a: &Agent) -> String {
        let mut out = String::from("Subtree status:");
        let mut stack: Vec<(AgentId, usize)> = a
            .state
            .lock()
            .children
            .iter()
            .rev()
            .map(|c| (*c, 1))
            .collect();
        let mut n = 0;
        while let Some((id, depth)) = stack.pop() {
            let Some(c) = self.registry.get(id) else {
                continue;
            };
            n += 1;
            if n > 60 {
                out.push_str(&format!("\n… {} more (use list_agents)", stack.len() + 1));
                break;
            }
            let st = c.state.lock();
            let progress = st
                .goal_id
                .and_then(|g| self.goals.get(g))
                .map(|g| g.progress)
                .unwrap_or(0.0);
            out.push_str(&format!(
                "\n{}- agent {} {} [{}] {:.0}% turns={} | {}",
                "  ".repeat(depth - 1),
                id,
                st.name,
                st.status.as_str(),
                progress * 100.0,
                st.turns,
                clip(&st.activity, 100)
            ));
            stack.extend(st.children.iter().rev().map(|k| (*k, depth + 1)));
        }
        if n == 0 {
            out.push_str(" no children.");
        }
        out
    }

    fn interrupted(&self, a: &Agent, hist: Vec<Message>) {
        *a.cancel.lock() = CancellationToken::new();
        if a.state.lock().status.terminal() {
            return;
        }
        self.sleep(a, hist, "interrupted");
    }

    /// On resume after a crash, the last assistant turn may have tool calls without results.
    /// Idempotent tools re-run; others get an error result so the model can verify state instead of repeating effects.
    async fn recover_dangling_tools(self: &Arc<Self>, a: &Arc<Agent>, hist: &mut Vec<Message>) {
        let Some(pos) = hist
            .iter()
            .rposition(|m| matches!(m, Message::Assistant { .. }))
        else {
            return;
        };
        let Message::Assistant { tool_calls, .. } = &hist[pos] else {
            return;
        };
        let answered: Vec<String> = hist[pos + 1..]
            .iter()
            .filter_map(|m| match m {
                Message::Tool { call_id, .. } => Some(call_id.clone()),
                _ => None,
            })
            .collect();
        let missing: Vec<ToolCall> = tool_calls
            .iter()
            .filter(|c| !answered.contains(&c.id))
            .cloned()
            .collect();
        let cancel = CancellationToken::new();
        for c in missing {
            let out = match self.tools.get(&c.name) {
                Some(t) if t.idempotent() => self.run_tool(a, &c, &cancel, true).await,
                _ => ToolOut::err(format!(
                    "Gondon restarted while `{}` was running. It was NOT re-executed because it may have side effects. Inspect the current state before retrying.",
                    c.name
                )),
            };
            self.append(
                a,
                hist,
                Message::Tool {
                    call_id: c.id,
                    name: c.name,
                    text: out.text,
                    is_error: out.is_error,
                },
            );
        }
    }

    fn context_budget(&self, model: &str) -> usize {
        let info = self.models.model_info(model);
        info.context_tokens
            .map(|c| c.saturating_sub(info.max_output_tokens.unwrap_or(4096) as usize + 2000))
            .unwrap_or(self.cfg.tools.context_tokens)
            .max(2000)
    }

    /// Executes one tool call with permission, policy, approval, timeout and cancellation, recording a tool run.
    async fn run_tool(
        self: &Arc<Self>,
        a: &Arc<Agent>,
        call: &ToolCall,
        cancel: &CancellationToken,
        recovered: bool,
    ) -> ToolOut {
        let Some(tool) = self.tools.get(&call.name) else {
            return ToolOut::err(format!("unknown tool `{}`", call.name));
        };
        let orch = a.id == ORCHESTRATOR;
        let perms = a.state.lock().perms;
        if !tool.allowed(perms, orch) {
            return ToolOut::err(format!("permission denied for `{}`", call.name));
        }
        if let Err(e) = crate::tools::check_args(tool.spec(), &call.args) {
            return ToolOut::err(e);
        }
        if self.policy(tool.perm(), orch) == Policy::Ask
            && !self.approve(a, &call.name, &call.args).await
        {
            return ToolOut::err(format!("`{}` was rejected by the operator", call.name));
        }
        let run_id = self.next_tool_run.fetch_add(1, Ordering::Relaxed);
        let started = now_ms();
        let mut rec = json!({"id": run_id, "agent_id": a.id, "call_id": call.id, "name": call.name, "args": call.args,
                             "output": null, "is_error": false, "status": "running", "started_at": started, "duration_ms": null, "recovered": recovered});
        self.store.put(Op::ToolRun {
            id: run_id,
            agent: a.id,
            status: "running",
            data: rec.to_string(),
        });
        self.events.emit("tool", Some(a.id), rec.clone());
        let ctx = ToolCtx {
            rt: self.clone(),
            agent: a.clone(),
            cancel: cancel.clone(),
        };
        let out = tokio::select! {
            r = tokio::time::timeout(tool.timeout(), tool.call(ctx, call.args.clone())) =>
                r.unwrap_or_else(|_| ToolOut::err(format!("`{}` timed out after {:?}", call.name, tool.timeout()))),
            _ = cancel.cancelled() => ToolOut::err("cancelled by supervisor".into()),
        };
        rec["output"] = json!(clip(&out.text, 4000));
        rec["is_error"] = json!(out.is_error);
        rec["status"] = json!("done");
        rec["duration_ms"] = json!(now_ms() - started);
        self.store.put(Op::ToolRun {
            id: run_id,
            agent: a.id,
            status: "done",
            data: rec.to_string(),
        });
        self.events.emit("tool", Some(a.id), rec);
        out
    }

    async fn approve(&self, a: &Agent, tool: &str, args: &Value) -> bool {
        let id = self.next_approval.fetch_add(1, Ordering::Relaxed);
        let info =
            json!({"id": id, "agent_id": a.id, "tool": tool, "args": args, "created_at": now_ms()});
        let (tx, rx) = oneshot::channel();
        self.approvals.insert(
            id,
            Approval {
                info: info.clone(),
                tx,
            },
        );
        self.events.emit("approval", Some(a.id), info);
        self.set_activity(a, format!("awaiting operator approval for {tool}"));
        let ok = matches!(
            tokio::time::timeout(Duration::from_secs(1800), rx).await,
            Ok(Ok(true))
        );
        self.approvals.remove(&id);
        ok
    }

    pub fn resolve_approval(&self, id: u64, approve: bool) -> bool {
        let Some((_, ap)) = self.approvals.remove(&id) else {
            return false;
        };
        let mut info = ap.info;
        info["resolved"] = json!(true);
        info["approved"] = json!(approve);
        self.events.emit(
            "approval",
            info["agent_id"].as_u64().map(|x| x as u32),
            info,
        );
        ap.tx.send(approve).is_ok()
    }

    // ---------- completion, failure, cancellation ----------

    pub fn complete(self: &Arc<Self>, a: &Arc<Agent>, result: Value) {
        {
            let mut st = a.state.lock();
            if st.status.terminal() {
                return;
            }
            st.status = Status::Completed;
            st.activity = "completed".into();
            st.result = Some(result.clone());
            st.history = None;
            st.last_active_at = now_ms();
        }
        a.mailbox.lock().clear();
        self.mcp.close(a.id);
        self.persist(a);
        self.emit_agent(a);
        self.cancel_descendants(a, "parent completed");
        let gid = a.state.lock().goal_id;
        if let Some(g) = gid {
            self.update_goal(g, |g| {
                g.status = GoalStatus::Completed;
                g.progress = 1.0;
                g.result = Some(result.clone());
            });
        }
        let summary = result
            .get("summary")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_string();
        let mut body = format!(
            "COMPLETED goal {}: {}",
            gid.unwrap_or(0),
            clip(&summary, RESULT_MAIL_CHARS)
        );
        if let Some(r) = result.get("result").filter(|r| !r.is_null()) {
            body.push_str(&format!(
                "\nresult: {}",
                clip(&r.to_string(), RESULT_MAIL_CHARS)
            ));
        }
        if let Some(p) = a.parent {
            let _ = self.send(
                Some(a.id),
                &format!("agent:{p}"),
                MailKind::Result,
                body,
                gid,
            );
        }
        if let Some(g) = gid {
            self.resolve_dependents(g);
        }
    }

    /// Fails the agent's current attempt. Retryable failures restart the goal with a fresh conversation while retries remain.
    pub fn fail(self: &Arc<Self>, a: &Arc<Agent>, err: String, retryable: bool) {
        if a.state.lock().status.terminal() {
            return;
        }
        if a.id == ORCHESTRATOR {
            return self.orchestrator_error(a, &err);
        }
        let gid = a.state.lock().goal_id;
        let retry = retryable
            && gid.and_then(|g| self.goals.get(g)).is_some_and(|g| {
                g.retries < g.max_retries && g.deadline.is_none_or(|d| d > now_ms())
            });
        self.cancel_descendants(a, "parent attempt failed");
        if retry {
            let g = gid.expect("retry implies goal");
            self.update_goal(g, |g| g.retries += 1);
            self.store.put(Op::ClearMsgs { agent: a.id });
            {
                let mut st = a.state.lock();
                st.hist_len = 0;
                st.turns = 0;
                st.history = None;
                st.children.clear();
                st.status = Status::Idle;
                st.activity = format!("retrying after: {}", clip(&err, 120));
            }
            tracing::info!(agent = a.id, %err, "retrying goal");
            self.seed_history(a, Some(&err));
            self.persist(a);
            self.enqueue(a);
            return;
        }
        {
            let mut st = a.state.lock();
            st.status = Status::Failed;
            st.error = Some(err.clone());
            st.activity = "failed".into();
            st.history = None;
        }
        a.mailbox.lock().clear();
        self.mcp.close(a.id);
        self.persist(a);
        self.emit_agent(a);
        tracing::warn!(agent = a.id, %err, "agent failed");
        if let Some(g) = gid {
            self.update_goal(g, |g| {
                g.status = GoalStatus::Failed;
                g.error = Some(err.clone());
            });
        }
        if let Some(p) = a.parent {
            let _ = self.send(
                Some(a.id),
                &format!("agent:{p}"),
                MailKind::Result,
                format!(
                    "FAILED goal {}: {}",
                    gid.unwrap_or(0),
                    clip(&err, RESULT_MAIL_CHARS)
                ),
                gid,
            );
        }
        if let Some(g) = gid {
            self.resolve_dependents(g);
        }
    }

    /// Unblocks dependents whose deps are all complete (handing them the dep results); fails those with a failed dep.
    fn resolve_dependents(self: &Arc<Self>, gid: u64) {
        for g in self.goals.dependents(gid) {
            let Some(agent) = g.agent_id.and_then(|i| self.registry.get(i)) else {
                continue;
            };
            if agent.state.lock().status != Status::Blocked {
                continue;
            }
            match self.goals.dep_state(&g.deps) {
                DepState::Waiting => {}
                DepState::Failed(d) => {
                    agent.state.lock().status = Status::Idle;
                    self.fail(&agent, format!("dependency goal {d} failed"), false);
                }
                DepState::Ready => {
                    let mut body = String::from("All dependencies completed. Their results:\n");
                    for d in &g.deps {
                        if let Some(dg) = self.goals.get(*d) {
                            let r = dg.result.map(|r| r.to_string()).unwrap_or_default();
                            body.push_str(&format!(
                                "- goal {d} ({}): {}\n",
                                dg.title,
                                clip(&r, 1500)
                            ));
                        }
                    }
                    self.update_goal(g.id, |g| g.status = GoalStatus::Pending);
                    let mail = Arc::new(Mail {
                        id: self.channels.next_mail_id(),
                        from: None,
                        to: format!("agent:{}", agent.id),
                        kind: MailKind::System,
                        body,
                        ts: now_ms(),
                        goal_id: Some(g.id),
                    });
                    agent.mailbox.lock().push_back(mail);
                    self.set_status(&agent, Status::Idle, "dependencies ready");
                    self.enqueue(&agent);
                }
            }
        }
    }

    fn cancel_descendants(self: &Arc<Self>, a: &Agent, reason: &str) {
        let kids = a.state.lock().children.clone();
        for k in kids {
            if let Some(c) = self.registry.get(k) {
                self.cancel_tree(&c, reason);
            }
        }
    }

    /// Cancels an agent and its whole subtree. Does not notify the parent.
    pub fn cancel_tree(self: &Arc<Self>, a: &Arc<Agent>, reason: &str) {
        {
            let mut st = a.state.lock();
            if st.status.terminal() {
                return;
            }
            st.status = Status::Cancelled;
            st.error = Some(reason.to_string());
            st.activity = format!("cancelled: {reason}");
            st.history = None;
        }
        a.cancel.lock().cancel();
        // Closes per-agent MCP children (browser processes); covers terminate()/cancel_descendants().
        self.mcp.close(a.id);
        a.mailbox.lock().clear();
        self.persist(a);
        self.emit_agent(a);
        let gid = a.state.lock().goal_id;
        if let Some(g) = gid {
            self.update_goal(g, |g| {
                g.status = GoalStatus::Cancelled;
                g.error = Some(reason.to_string());
            });
            self.resolve_dependents(g);
        }
        self.cancel_descendants(a, reason);
    }

    /// Supervisor terminate: cancels the subtree and tells the parent.
    pub fn terminate(self: &Arc<Self>, id: AgentId, reason: &str) -> bool {
        let Some(a) = self.registry.get(id).filter(|_| id != ORCHESTRATOR) else {
            return false;
        };
        self.cancel_tree(&a, reason);
        if let Some(p) = a.parent {
            let gid = a.state.lock().goal_id;
            let _ = self.send(
                None,
                &format!("agent:{p}"),
                MailKind::Result,
                format!("agent {id} TERMINATED by supervisor: {reason}"),
                gid,
            );
        }
        true
    }

    /// Stops the agent's in-flight turn; an optional steering note is delivered for its next turn.
    pub fn interrupt(&self, id: AgentId, note: Option<String>) -> bool {
        let Some(a) = self.registry.get(id) else {
            return false;
        };
        let busy = matches!(
            a.state.lock().status,
            Status::Executing | Status::AwaitingModel | Status::AwaitingTool
        );
        if busy {
            a.cancel.lock().cancel();
        }
        if let Some(n) = note.filter(|n| !n.is_empty()) {
            let _ = self.send(None, &format!("agent:{id}"), MailKind::Steer, n, None);
        }
        true
    }

    fn check_deadlines(self: &Arc<Self>) {
        let now = now_ms();
        let overdue: Vec<Goal> = self
            .goals
            .map
            .read()
            .values()
            .filter(|g| !g.status.terminal() && g.deadline.is_some_and(|d| d < now))
            .cloned()
            .collect();
        for g in overdue {
            if let Some(a) = g.agent_id.and_then(|i| self.registry.get(i)) {
                a.cancel.lock().cancel();
                self.fail(&a, "deadline exceeded".into(), false);
            }
        }
    }

    // ---------- recovery ----------

    /// Rebuilds registry, goals, channels and counters from SQLite; re-queues agents that were mid-flight.
    fn recover(self: &Arc<Self>) -> anyhow::Result<()> {
        let agents = self
            .store
            .read_sync(|c| json_rows(c, "SELECT data FROM agents ORDER BY id", []))?;
        let goals = self
            .store
            .read_sync(|c| json_rows(c, "SELECT data FROM goals", []))?;
        let max_mail: Option<i64> = self
            .store
            .read_sync(|c| c.query_row("SELECT MAX(id) FROM mail", [], |r| r.get(0)))?;
        let max_run: Option<i64> = self
            .store
            .read_sync(|c| c.query_row("SELECT MAX(id) FROM tool_runs", [], |r| r.get(0)))?;
        self.channels.bump_mail(max_mail.unwrap_or(0) as u64);
        self.next_tool_run
            .fetch_max(max_run.unwrap_or(0) as u64 + 1, Ordering::Relaxed);
        // Tool runs that never finished are marked interrupted for the UI; the conversation-level fix happens on resume.
        self.store.read_sync(|c| {
            c.execute("UPDATE tool_runs SET status = 'interrupted', data = json_set(data, '$.status', 'interrupted') WHERE status = 'running'", [])
        })?;
        for g in goals {
            if let Ok(g) = serde_json::from_value::<Goal>(g) {
                self.goals.bump(g.id);
                self.goals.insert(g);
            }
        }
        let mut resume = vec![];
        for v in agents {
            let Ok(mut st) = serde_json::from_value::<AgentState>(v["state"].clone()) else {
                continue;
            };
            let id = v["id"].as_u64().unwrap_or(0) as AgentId;
            if matches!(
                st.status,
                Status::Runnable
                    | Status::Executing
                    | Status::AwaitingModel
                    | Status::AwaitingTool
                    | Status::Idle
            ) {
                st.status = Status::Waiting;
                st.activity = "resuming after restart".into();
                resume.push(id);
            }
            // Databases written before the orchestrator was made unkillable may hold it in a terminal state.
            if id == ORCHESTRATOR && st.status.terminal() {
                st.status = Status::Waiting;
                st.activity = "waiting for user".into();
                st.error = None;
            }
            for c in &st.channels {
                self.channels.join(c, id, None);
            }
            self.registry.bump_next(id);
            self.registry.insert(Arc::new(Agent {
                id,
                parent: v["parent"].as_u64().map(|p| p as AgentId),
                depth: v["depth"].as_u64().unwrap_or(0) as u8,
                root: v["root"].as_u64().unwrap_or(id as u64) as AgentId,
                state: parking_lot::Mutex::new(st),
                mailbox: Default::default(),
                cancel: Default::default(),
            }));
        }
        self.ensure_orchestrator();
        for id in &resume {
            if let Some(a) = self.registry.get(*id) {
                self.enqueue(&a);
            }
        }
        // Graceful restart left unread mail and wait() deadlines in agent state: put them back.
        let mut restored = 0;
        for a in self.registry.agents.iter() {
            let a = a.clone();
            let (mail, wake_at, generation) = {
                let mut st = a.state.lock();
                (
                    std::mem::take(&mut st.pending_mail),
                    st.wake_at,
                    st.sleep_gen,
                )
            };
            if !mail.is_empty() {
                restored += mail.len();
                for m in mail {
                    self.deliver(&a, Arc::new(m));
                }
                self.persist(&a);
            }
            if let Some(at) = wake_at
                && a.state.lock().status == Status::Waiting
            {
                self.arm_timer(&a, generation, at);
            }
        }
        if restored > 0 {
            tracing::info!(restored, "restored unread mail after restart");
        }
        // Results that were in mailboxes at crash time are lost from RAM but persisted as mail; a parent
        // whose children all finished while it slept gets a nudge so it can collect via agent_info.
        for a in self.registry.agents.iter() {
            let a = a.clone();
            let st = a.state.lock().status;
            if st == Status::Waiting
                && !resume.contains(&a.id)
                && a.id != ORCHESTRATOR
                && a.mailbox.lock().is_empty()
                && self.live_children(&a) == 0
                && !a.state.lock().children.is_empty()
            {
                let mail = Arc::new(Mail { id: self.channels.next_mail_id(), from: None, to: format!("agent:{}", a.id), kind: MailKind::System, body: "Gondon restarted. Your children have finished; inspect them with agent_info and complete your goal.".into(), ts: now_ms(), goal_id: None });
                self.deliver(&a, mail);
            }
        }
        if !resume.is_empty() {
            tracing::info!(count = resume.len(), "resuming agents after restart");
        }
        Ok(())
    }
}

/// Trims history to the token budget: always system + objective, then the newest suffix that fits, never starting
/// on an orphaned tool result.
pub fn build_context(hist: &[Message], budget: usize) -> Vec<Message> {
    let total: usize = hist.iter().map(Message::est_tokens).sum();
    if total <= budget || hist.len() <= 3 {
        return hist.to_vec();
    }
    let head = 2.min(hist.len());
    let mut used: usize = hist[..head].iter().map(Message::est_tokens).sum::<usize>() + 50;
    let mut start = hist.len();
    while start > head && used + hist[start - 1].est_tokens() <= budget {
        start -= 1;
        used += hist[start].est_tokens();
    }
    while start < hist.len() && matches!(hist[start], Message::Tool { .. }) {
        start += 1;
    }
    let mut out = hist[..head].to_vec();
    out.push(Message::User {
        text: format!("[{} earlier messages omitted to fit the context window; use memory_search for earlier findings]", start - head),
    });
    out.extend_from_slice(&hist[start..]);
    out
}

pub fn hist_item(seq: u32, ts: i64, m: &Message) -> Value {
    match m {
        Message::System { text } => {
            json!({"seq": seq, "ts": ts, "role": "system", "text": text, "tool_calls": [], "tool_call_id": null, "tool_name": null, "is_error": false})
        }
        Message::User { text } => {
            json!({"seq": seq, "ts": ts, "role": "user", "text": text, "tool_calls": [], "tool_call_id": null, "tool_name": null, "is_error": false})
        }
        Message::Assistant { text, tool_calls } => {
            json!({"seq": seq, "ts": ts, "role": "assistant", "text": text, "tool_calls": tool_calls, "tool_call_id": null, "tool_name": null, "is_error": false})
        }
        Message::Tool {
            call_id,
            name,
            text,
            is_error,
        } => {
            json!({"seq": seq, "ts": ts, "role": "tool", "text": text, "tool_calls": [], "tool_call_id": call_id, "tool_name": name, "is_error": is_error})
        }
    }
}
