// MCP (Model Context Protocol) stdio client: newline-delimited JSON-RPC 2.0 over a child process' stdin/stdout,
// plus a session manager that owns one child per agent (and shares one when `per_agent = false`).
//
// This module is standalone: it never references `crate::runtime::Runtime`; callers pass an `AgentId` (and
// `orchestrator: bool` where role filtering matters).

use crate::agent::AgentId;
use crate::tools::{Roles, ToolOut};
use dashmap::DashMap;
use parking_lot::Mutex as BlockingMutex;
use serde_json::{Value, json};
use std::collections::HashMap;
use std::path::Path;
use std::process::Stdio;
use std::sync::Arc;
use std::sync::atomic::{AtomicI64, AtomicU64, Ordering};
use std::time::Duration;
use tokio::io::{AsyncBufReadExt, AsyncReadExt, AsyncWriteExt, BufReader};
use tokio::process::Command;
use tokio::sync::{Mutex, mpsc, oneshot};
use tokio::task::JoinHandle;
use tokio_util::sync::CancellationToken;

/// MCP revision this client speaks in `initialize`.
pub const PROTOCOL_VERSION: &str = "2024-11-05";
/// Cap on `tools/list` pagination pages, so a broken server cannot loop us forever.
const MAX_TOOL_PAGES: usize = 32;
/// How often the session reaper wakes up.
const REAP_TICK_S: u64 = 20;
/// Default `PLAYWRIGHT_BROWSERS_PATH` for browser-ish servers when the parent env has none.
const DEFAULT_BROWSERS_PATH: &str = "/ms-playwright";
/// JSON-RPC error code for server-initiated methods we do not implement.
const METHOD_NOT_FOUND: i64 = -32601;

// ---------------------------------------------------------------------------------------------
// Framing: JSON-RPC 2.0, one JSON value per line.
// ---------------------------------------------------------------------------------------------

/// Why a line could not be parsed as a JSON-RPC message.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FrameError {
    /// Not valid JSON.
    BadJson(String),
    /// Valid JSON but not an object.
    NotObject,
    /// JSON-RPC 2.0 requires a non-null `id` on requests and responses.
    MissingId,
}

impl std::fmt::Display for FrameError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            FrameError::BadJson(e) => write!(f, "invalid json: {e}"),
            FrameError::NotObject => write!(f, "message is not a json object"),
            FrameError::MissingId => write!(f, "message has no id"),
        }
    }
}

impl std::error::Error for FrameError {}

/// Serialises one message as a newline-terminated frame.
pub fn encode_frame(v: &Value) -> Vec<u8> {
    let mut out = v.to_string().into_bytes();
    out.push(b'\n');
    out
}

/// Parses one received line (trailing CR/LF tolerated) into a JSON value.
pub fn parse_frame(line: &str) -> Result<Value, FrameError> {
    let v: Value =
        serde_json::from_str(line.trim()).map_err(|e| FrameError::BadJson(e.to_string()))?;
    if !v.is_object() {
        return Err(FrameError::NotObject);
    }
    Ok(v)
}

/// Builds a JSON-RPC 2.0 request. A `None` params is omitted.
pub fn rpc_request(id: u64, method: &str, params: Option<Value>) -> Value {
    let mut v = json!({"jsonrpc": "2.0", "id": id, "method": method});
    if let Some(p) = params {
        v["params"] = p;
    }
    v
}

/// Builds a JSON-RPC 2.0 notification (no `id`).
pub fn rpc_notification(method: &str, params: Option<Value>) -> Value {
    let mut v = json!({"jsonrpc": "2.0", "method": method});
    if let Some(p) = params {
        v["params"] = p;
    }
    v
}

/// An error object returned by the peer.
#[derive(Debug, Clone, PartialEq)]
pub struct RpcError {
    pub code: i64,
    pub message: String,
}

impl std::fmt::Display for RpcError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{} (code {})", self.message, self.code)
    }
}

/// A parsed inbound message.
#[derive(Debug, Clone, PartialEq)]
pub enum MessageKind {
    /// A reply to one of our requests: `result` is `Err` for a JSON-RPC error object.
    Response {
        id: u64,
        result: Result<Value, RpcError>,
    },
    /// A request the server sends us; we always answer "method not found".
    ServerRequest {
        id: u64,
        method: String,
        params: Value,
    },
    /// A notification (no id); we only log it.
    Notification { method: String, params: Value },
}

/// Extracts the numeric id of a message, if any (string ids are not used by us).
fn msg_id(v: &Value) -> Option<u64> {
    v.get("id").and_then(Value::as_u64)
}

/// Classifies an inbound message as response, server request, or notification.
pub fn split_message(v: Value) -> Result<MessageKind, FrameError> {
    let method = v.get("method").and_then(Value::as_str).map(str::to_owned);
    let method = match method {
        Some(m) => m,
        None => {
            // No method: must be a response, which needs an id and exactly one of result/error.
            let id = msg_id(&v).ok_or(FrameError::MissingId)?;
            if let Some(err) = v.get("error").filter(|e| !e.is_null()) {
                let code = err.get("code").and_then(Value::as_i64).unwrap_or(0);
                let message = err
                    .get("message")
                    .and_then(Value::as_str)
                    .unwrap_or("unknown error")
                    .to_owned();
                return Ok(MessageKind::Response {
                    id,
                    result: Err(RpcError { code, message }),
                });
            }
            let result = v.get("result").cloned().unwrap_or(Value::Null);
            return Ok(MessageKind::Response {
                id,
                result: Ok(result),
            });
        }
    };
    let params = v.get("params").cloned().unwrap_or(Value::Null);
    match msg_id(&v) {
        Some(id) => Ok(MessageKind::ServerRequest { id, method, params }),
        None => Ok(MessageKind::Notification { method, params }),
    }
}

// ---------------------------------------------------------------------------------------------
// Server configuration and tool/content types.
// ---------------------------------------------------------------------------------------------

/// Runtime form of one configured MCP server (`[[mcp]]` in the config file).
#[derive(Clone)]
pub struct McpServer {
    pub name: String,
    pub command: String,
    pub args: Vec<String>,
    pub env: HashMap<String, String>,
    pub roles: Roles,
    /// Per-call timeout.
    pub call_timeout_s: u64,
    /// Spawn + handshake budget.
    pub start_timeout_s: u64,
    /// False serves every agent from one client (browser-less servers).
    pub per_agent: bool,
    /// Cap on simultaneous per-agent sessions; 0 inherits the manager's cap.
    pub max_sessions: usize,
    /// Close an agent's client after this long unused; 0 = never.
    pub idle_timeout_s: u64,
}

impl Default for McpServer {
    fn default() -> Self {
        Self {
            name: String::new(),
            command: String::new(),
            args: Vec::new(),
            env: HashMap::new(),
            roles: Roles::Any,
            call_timeout_s: 120,
            start_timeout_s: 20,
            per_agent: true,
            max_sessions: 0,
            idle_timeout_s: 600,
        }
    }
}

impl McpServer {
    /// Whether this server's tools are offered to an agent in the given role.
    #[cfg(test)]
    fn visible_to(&self, orchestrator: bool) -> bool {
        match self.roles {
            Roles::Any => true,
            Roles::Orchestrator => orchestrator,
            Roles::Subagent => !orchestrator,
        }
    }

    fn start_timeout(&self) -> Duration {
        Duration::from_secs(self.start_timeout_s.max(1))
    }

    fn idle_timeout(&self) -> Option<Duration> {
        (self.idle_timeout_s > 0).then(|| Duration::from_secs(self.idle_timeout_s))
    }

    /// Effective cap on concurrently live sessions for this server.
    fn session_cap(&self, manager_cap: usize) -> usize {
        if self.max_sessions > 0 {
            self.max_sessions
        } else {
            manager_cap.max(1)
        }
    }
}

/// One tool advertised by `tools/list`.
#[derive(Debug, Clone)]
pub struct McpToolInfo {
    pub name: String,
    pub description: String,
    pub input_schema: Value,
}

/// Result of `tools/call`.
#[derive(Debug, Clone, Default)]
pub struct CallToolResult {
    pub content: Vec<Content>,
    pub is_error: bool,
}

/// One content block of a tool result. Unknown kinds are kept verbatim in `Other`.
#[derive(Debug, Clone, PartialEq)]
pub enum Content {
    Text(String),
    Image { mime: String, data: String },
    Resource(Value),
    Other(String),
}

impl CallToolResult {
    /// Parses the `result` object of a `tools/call` response.
    pub fn from_value(v: &Value) -> Self {
        let content = v
            .get("content")
            .and_then(Value::as_array)
            .map(|parts| parts.iter().map(Content::from_value).collect())
            .unwrap_or_default();
        Self {
            content,
            is_error: v.get("isError").and_then(Value::as_bool).unwrap_or(false),
        }
    }
}

impl Content {
    /// Parses one content block; anything unrecognised becomes `Other(<type>)`.
    pub fn from_value(v: &Value) -> Self {
        let kind = v.get("type").and_then(Value::as_str).unwrap_or("");
        match kind {
            "text" => Content::Text(
                v.get("text")
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .to_owned(),
            ),
            "image" => Content::Image {
                mime: v
                    .get("mimeType")
                    .and_then(Value::as_str)
                    .unwrap_or("image/png")
                    .to_owned(),
                data: v
                    .get("data")
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .to_owned(),
            },
            "resource" => Content::Resource(v.get("resource").cloned().unwrap_or(Value::Null)),
            _ => Content::Other(kind.to_owned()),
        }
    }
}

/// Renders MCP content as model-facing text: text parts in order, placeholders for non-text parts,
/// clipped to `max_chars` with a truncation note.
pub fn convert_content(parts: &[Content], is_error: bool, max_chars: usize) -> ToolOut {
    let mut out: Vec<String> = Vec::with_capacity(parts.len());
    for p in parts {
        out.push(match p {
            Content::Text(t) => t.clone(),
            Content::Image { .. } => "[image omitted: model is text-only]".to_owned(),
            Content::Resource(r) => placeholder("resource", resource_hint(r)),
            Content::Other(kind) => {
                placeholder(if kind.is_empty() { "content" } else { kind }, None)
            }
        });
    }
    let mut text = out.join("\n");
    if text.trim().is_empty() {
        text = "(no output)".to_owned();
    }
    let text = crate::util::clip_note(text, max_chars);
    if is_error {
        ToolOut::err(text)
    } else {
        ToolOut::ok(text)
    }
}

fn placeholder(kind: &str, hint: Option<String>) -> String {
    match hint {
        Some(h) => format!("[{kind} omitted: {h}]"),
        None => format!("[{kind} omitted]"),
    }
}

/// Short identifier for a resource block: its uri, else its first line of text.
fn resource_hint(r: &Value) -> Option<String> {
    let uri = r.get("uri").and_then(Value::as_str).or_else(|| {
        let v = r
            .get("uri")
            .or_else(|| r.get("blob"))
            .or_else(|| r.get("data"))?;
        v.as_str()
    });
    let hint = match uri {
        Some(u) => u.to_owned(),
        None => {
            let text = r.get("text").and_then(Value::as_str).unwrap_or("");
            text.lines().next().unwrap_or("").to_owned()
        }
    };
    let hint = crate::util::clip(&hint, 120).trim().to_owned();
    (!hint.is_empty()).then_some(hint)
}

// ---------------------------------------------------------------------------------------------
// The client: one child process.
// ---------------------------------------------------------------------------------------------

type Pending = DashMap<u64, oneshot::Sender<Result<Value, RpcError>>>;

/// One MCP server child process. Requests are correlated by id through `pending`; a background task
/// reads stdout lines and routes them, failing every waiting request when the pipe closes.
pub struct McpClient {
    server: Arc<McpServer>,
    child: tokio::process::Child,
    /// Frames queued for the child's stdin; a writer task owns the pipe so the reader (and server
    /// requests) can never block on it. `closing` makes the writer end (closing stdin) after the frame.
    outbox: Option<mpsc::Sender<(Value, bool)>>,
    /// Set by [`McpClient::kill_blocking`]: never send again, the writer is gone.
    killed: bool,
    pending: Arc<Pending>,
    next_id: AtomicU64,
    reader: JoinHandle<()>,
    writer: JoinHandle<()>,
    stderr: Option<JoinHandle<String>>,
}

/// SIGKILLs the process group led by `pid` (the client's child, spawned with `process_group(0)`), so
/// a browser's helper processes die with it.
///
/// This uses `libc::kill` directly and deliberately avoids shelling out to `kill`: procps < 4.0.5
/// parses a negative pid such as `kill -KILL -12345` as `-1` when the digits begin with `1`, i.e.
/// it sends SIGKILL to **every process in the container**. The `pid > 1` guard keeps that class of
/// mistake impossible even if a bogus pid arrives here.
#[cfg(unix)]
fn kill_group(pid: u32) {
    if pid <= 1 {
        return;
    }
    // Safe: `kill` is async-signal-safe and takes no pointers; a negative pid addresses the group.
    unsafe {
        libc::kill(-(pid as i32), libc::SIGKILL);
    }
}

impl Drop for McpClient {
    fn drop(&mut self) {
        // kill_on_drop kills the child; abort helpers so nothing outlives the client.
        self.reader.abort();
        self.writer.abort();
        if let Some(h) = self.stderr.take() {
            h.abort();
        }
    }
}

impl McpClient {
    /// Spawns the configured command in `ws` with piped stdin/stdout and a drained stderr. The child
    /// runs in its own process group (`kill_on_drop` kills the group on Unix).
    pub async fn spawn(server: Arc<McpServer>, ws: &Path) -> Result<Self, String> {
        let mut cmd = Command::new(&server.command);
        cmd.args(&server.args)
            .current_dir(ws)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .kill_on_drop(true);
        // Own process group on Unix: killing the server also kills the browser/child processes it
        // started, so nothing outlives the client (and no helper keeps the stdout pipe open).
        #[cfg(unix)]
        cmd.process_group(0);
        for (k, v) in &server.env {
            cmd.env(k, v);
        }
        if std::env::var_os("PLAYWRIGHT_BROWSERS_PATH").is_none() {
            cmd.env("PLAYWRIGHT_BROWSERS_PATH", DEFAULT_BROWSERS_PATH);
        }
        let mut child = cmd
            .spawn()
            .map_err(|e| format!("mcp server `{}` failed to start: {e}", server.name))?;
        let stdin = child
            .stdin
            .take()
            .ok_or_else(|| format!("mcp server `{}`: no stdin pipe", server.name))?;
        let stdout = child
            .stdout
            .take()
            .ok_or_else(|| format!("mcp server `{}`: no stdout pipe", server.name))?;
        let stderr = child.stderr.take();
        let name = server.name.clone();
        let stderr_task = stderr.map(|s| {
            let name = name.clone();
            tokio::spawn(drain_stderr(s, name))
        });
        let (outbox, rx) = mpsc::channel::<(Value, bool)>(64);
        let writer = tokio::spawn(write_loop(stdin, rx, name.clone()));
        let pending: Arc<Pending> = Arc::new(DashMap::new());
        let reader = tokio::spawn(read_loop(
            BufReader::new(stdout),
            pending.clone(),
            outbox.clone(),
            name.clone(),
        ));
        Ok(Self {
            server,
            child,
            outbox: Some(outbox),
            pending,
            killed: false,
            next_id: AtomicU64::new(1),
            reader,
            writer,
            stderr: stderr_task,
        })
    }

    /// Drops this client's pipes and kills its child/process group *synchronously*, so nothing has
    /// to be polled: usable from a non-async context (the reader/writer tasks then end by themselves).
    pub fn kill_blocking(&mut self) {
        // Dropping the sender makes the writer flush, shut stdin down and exit (see `write_loop`).
        self.killed = true;
        self.outbox = None;
        self.kill_now();
        self.reader.abort();
        self.writer.abort();
    }

    /// `initialize` + `notifications/initialized`, bounded by `start_timeout_s`.
    pub async fn handshake(&mut self) -> Result<(), String> {
        let params = json!({
            "protocolVersion": PROTOCOL_VERSION,
            "capabilities": {},
            "clientInfo": {"name": "gondon", "version": env!("CARGO_PKG_VERSION")},
        });
        let no_cancel = CancellationToken::new();
        match self
            .request(
                "initialize",
                params,
                self.server.start_timeout(),
                &no_cancel,
            )
            .await
        {
            Ok(_) => {}
            Err(e) => return Err(self.start_error(e).await),
        }
        if let Err(e) = self.notify("notifications/initialized", None).await {
            return Err(self.start_error(e).await);
        }
        tracing::debug!(server = %self.server.name, pid = ?self.pid(), "mcp server ready");
        Ok(())
    }

    /// Formats a startup failure, appending the tail of the child's stderr.
    async fn start_error(&mut self, err: String) -> String {
        let mut extra = String::new();
        if let Some(h) = self.stderr.take() {
            h.abort();
        }
        if let Some(mut pipe) = self.child.stderr.take() {
            let mut buf = String::new();
            let _ = tokio::time::timeout(Duration::from_millis(200), pipe.read_to_string(&mut buf))
                .await;
            let tail = tail_lines(&buf, 8);
            if !tail.is_empty() {
                extra = format!(": {tail}");
            }
        }
        format!(
            "mcp server `{}` failed to start: {err}{extra}",
            self.server.name
        )
    }

    /// Queues one frame for the stdin writer task.
    async fn send(&self, msg: &Value) -> Result<(), String> {
        self.queue(msg, false).await
    }

    /// Queues a frame; `closing` makes the writer close stdin once it is flushed. Takes `&self` so
    /// several agents' requests can share one client behind a lock guard.
    async fn queue(&self, msg: &Value, closing: bool) -> Result<(), String> {
        let outbox = match &self.outbox {
            Some(tx) if !self.killed => tx.clone(),
            _ => {
                return Err(format!(
                    "mcp server `{}` stdin closed: server exited",
                    self.server.name
                ));
            }
        };
        outbox.send((msg.clone(), closing)).await.map_err(|_| {
            format!(
                "mcp server `{}` stdin closed: server exited",
                self.server.name
            )
        })
    }

    /// Sends a notification (no reply expected).
    pub async fn notify(&mut self, method: &str, params: Option<Value>) -> Result<(), String> {
        self.send(&rpc_notification(method, params)).await
    }

    /// Issues a request and waits for its reply, racing timeout and cancellation.
    pub async fn request(
        &self,
        method: &str,
        params: Value,
        timeout: Duration,
        cancel: &CancellationToken,
    ) -> Result<Value, String> {
        let id = self.next_id.fetch_add(1, Ordering::Relaxed);
        let (tx, rx) = oneshot::channel();
        self.pending.insert(id, tx);
        if let Err(e) = self.send(&rpc_request(id, method, Some(params))).await {
            self.pending.remove(&id);
            return Err(e);
        }
        let clock = tokio::time::sleep(timeout);
        tokio::pin!(clock);
        let result = tokio::select! {
            biased;
            resp = rx => match resp {
                Ok(Ok(v)) => Ok(v),
                Ok(Err(e)) => Err(format!("mcp `{}` {method} failed: {e}", self.server.name)),
                // The reader dropped the sender: the child is gone.
                Err(_) => Err(format!("mcp server `{}` exited during {method}", self.server.name)),
            },
            () = &mut clock => Err(format!(
                "mcp `{}` {method} timed out after {}s",
                self.server.name,
                timeout.as_secs()
            )),
            () = cancel.cancelled() => Err(format!("mcp `{}` {method} cancelled", self.server.name)),
        };
        self.pending.remove(&id);
        result
    }

    /// `tools/list`, following `nextCursor` up to a bounded number of pages.
    pub async fn list_tools(
        &self,
        timeout: Duration,
        cancel: &CancellationToken,
    ) -> Result<Vec<McpToolInfo>, String> {
        let mut out = Vec::new();
        let mut cursor: Option<String> = None;
        for _ in 0..MAX_TOOL_PAGES {
            let params = match &cursor {
                Some(c) => json!({"cursor": c}),
                None => json!({}),
            };
            let v = self.request("tools/list", params, timeout, cancel).await?;
            for t in v
                .get("tools")
                .and_then(Value::as_array)
                .into_iter()
                .flatten()
            {
                let Some(name) = t.get("name").and_then(Value::as_str) else {
                    continue;
                };
                out.push(McpToolInfo {
                    name: name.to_owned(),
                    description: t
                        .get("description")
                        .and_then(Value::as_str)
                        .unwrap_or("")
                        .to_owned(),
                    input_schema: t
                        .get("inputSchema")
                        .cloned()
                        .unwrap_or_else(|| json!({"type": "object"})),
                });
            }
            cursor = v
                .get("nextCursor")
                .and_then(Value::as_str)
                .filter(|c| !c.is_empty())
                .map(str::to_owned);
            if cursor.is_none() {
                break;
            }
        }
        Ok(out)
    }

    /// `tools/call`; the raw result is decoded into [`CallToolResult`].
    pub async fn call_tool(
        &self,
        tool: &str,
        args: Value,
        timeout: Duration,
        cancel: &CancellationToken,
    ) -> Result<CallToolResult, String> {
        let params = json!({"name": tool, "arguments": args});
        let v = self.request("tools/call", params, timeout, cancel).await?;
        Ok(CallToolResult::from_value(&v))
    }

    /// OS pid of the child, if it is still running.
    pub fn pid(&self) -> Option<u32> {
        self.child.id()
    }

    /// True once the child has exited (`try_wait` reaps it, making the pid free for reuse).
    pub fn is_dead(&mut self) -> bool {
        match self.child.try_wait() {
            Ok(Some(_)) | Err(_) => true,
            Ok(None) => false,
        }
    }

    /// Ends this client's child immediately (`child.start_kill`): no graceful shutdown frame, so a
    /// still-handshaking child cannot become a second boot probe. The caller must drop the client.
    #[allow(dead_code)] // Public API: not every embedder kills immediately (the tools use `shutdown`).
    pub fn kill_now(&mut self) {
        // A still-handshaking child may not answer a shutdown frame; kill it (and its group) outright.
        #[cfg(unix)]
        if let Some(pid) = self.child.id() {
            kill_group(pid);
        }
        let _ = self.child.start_kill();
    }

    /// Asks the child to exit (`notifications/shutdown`, then EOF on stdin), waiting at most ~2s;
    /// the child is killed on drop if it lingers.
    pub async fn shutdown(mut self) {
        let bye = rpc_notification("shutdown", None);
        let _ = tokio::time::timeout(Duration::from_millis(200), self.queue(&bye, true)).await;
        // Let the writer flush the frame and close stdin before waiting on the child.
        let _ = tokio::time::timeout(Duration::from_millis(500), &mut self.writer).await;
        if let Ok(Some(_)) = self.child.try_wait() {
            return;
        }
        let _ = tokio::time::timeout(Duration::from_secs(1), self.child.wait()).await;
        // Dropping `self` kills the child if it is still alive (kill_on_drop).
    }
}

/// Reads child stdout line by line, routes replies to `pending`, answers server requests with
/// "method not found", and fails everything still waiting when the pipe closes.
async fn read_loop<R: tokio::io::AsyncRead + Unpin>(
    r: R,
    pending: Arc<Pending>,
    outbox: mpsc::Sender<(Value, bool)>,
    name: String,
) {
    let mut lines = BufReader::new(r).lines();
    while let Ok(Some(line)) = lines.next_line().await {
        if line.trim().is_empty() {
            continue;
        }
        let v = match parse_frame(&line) {
            Ok(v) => v,
            Err(e) => {
                tracing::debug!(server = %name, %e, line = %crate::util::clip(&line, 200), "mcp unparsable line");
                continue;
            }
        };
        match split_message(v) {
            Ok(MessageKind::Response { id, result }) => {
                if let Some((_, tx)) = pending.remove(&id) {
                    let _ = tx.send(result);
                } else {
                    tracing::debug!(server = %name, id, "mcp reply to unknown request");
                }
            }
            Ok(MessageKind::Notification { method, params }) => {
                tracing::debug!(server = %name, %method, %params, "mcp notification");
            }
            Ok(MessageKind::ServerRequest { id, method, .. }) => {
                // We implement no server-initiated requests; answer so the server never hangs.
                tracing::debug!(server = %name, %method, "mcp server request answered with error");
                let err = json!({"jsonrpc": "2.0", "id": id, "error": {"code": METHOD_NOT_FOUND, "message": "method not found"}});
                let _ = outbox.send((err, false)).await;
            }
            Err(e) => tracing::debug!(server = %name, %e, "mcp malformed message"),
        }
    }
    // Normalise the map now that the ids are unreachable.
    pending.clear();
    tracing::debug!(server = %name, "mcp server stdout closed; failing pending requests");
}

/// Writes queued frames to the child's stdin; ends when the client drops the sender or the pipe breaks.
async fn write_loop(
    mut stdin: tokio::process::ChildStdin,
    mut rx: mpsc::Receiver<(Value, bool)>,
    name: String,
) {
    while let Some((msg, closing)) = rx.recv().await {
        let frame = encode_frame(&msg);
        if stdin.write_all(&frame).await.is_err() || stdin.flush().await.is_err() {
            tracing::debug!(server = %name, "mcp stdin closed");
            break;
        }
        if closing {
            break;
        }
    }
    // EOF on stdin tells a well-behaved server to exit.
    let _ = stdin.shutdown().await;
}

/// Drains a child's stderr to `tracing::debug!`; returns the last lines for startup diagnostics.
async fn drain_stderr<R: tokio::io::AsyncRead + Unpin>(mut r: R, name: String) -> String {
    let mut buf = [0u8; 4096];
    let mut tail = String::new();
    loop {
        match r.read(&mut buf).await {
            Ok(0) | Err(_) => break,
            Ok(n) => {
                let chunk = String::from_utf8_lossy(&buf[..n]).to_string();
                for line in chunk.lines().filter(|l| !l.trim().is_empty()) {
                    tracing::debug!(server = %name, "mcp stderr: {line}");
                }
                tail.push_str(&chunk);
                if tail.len() > 8192 {
                    let cut = tail.len() - 8192;
                    let mut end = cut;
                    while end < tail.len() && !tail.is_char_boundary(end) {
                        end += 1;
                    }
                    tail = tail[end..].to_owned();
                }
            }
        }
    }
    tail
}

/// Last `n` non-empty lines of `s`, clipped for log/error display.
fn tail_lines(s: &str, n: usize) -> String {
    let lines: Vec<&str> = s.lines().map(str::trim).filter(|l| !l.is_empty()).collect();
    let start = lines.len().saturating_sub(n);
    crate::util::clip(&lines[start..].join(" | "), 500).to_owned()
}

// ---------------------------------------------------------------------------------------------
// Sessions: one client per agent (or one shared client when `per_agent = false`).
// ---------------------------------------------------------------------------------------------

/// Clients owned by one agent, plus the time they were last used.
pub struct AgentSession {
    /// Server name -> client. The clients are always honest about their child (`kill_on_drop`).
    pub clients: HashMap<String, Arc<Mutex<McpClient>>>,
    /// Last use, by server name (`CallToolResult`-level granularity keeps the reaper simple).
    pub last_used: HashMap<String, AtomicI64>,
    /// Time the session was created or last touched at all (`close`/`reap` bookkeeping).
    pub touched: AtomicI64,
}

impl AgentSession {
    fn new() -> Self {
        Self {
            clients: HashMap::new(),
            last_used: HashMap::new(),
            touched: AtomicI64::new(crate::util::now_ms()),
        }
    }

    /// Records use of one server's client.
    fn touch(&mut self, server: &str) {
        let now = crate::util::now_ms();
        self.touched.store(now, Ordering::Relaxed);
        match self.last_used.get_mut(server) {
            Some(t) => t.store(now, Ordering::Relaxed),
            None => {
                self.last_used
                    .insert(server.to_owned(), AtomicI64::new(now));
            }
        }
    }

    fn idle_ms(&self, server: &str) -> i64 {
        let last = self
            .last_used
            .get(server)
            .map(|t| t.load(Ordering::Relaxed))
            .unwrap_or_else(|| self.touched.load(Ordering::Relaxed));
        crate::util::now_ms() - last
    }
}

struct Shared {
    /// Clients for servers with `per_agent = false`, keyed by server name.
    shared: BlockingMutex<HashMap<String, Arc<Mutex<McpClient>>>>,
    /// Serialises spawns so two agents never start two shared clients concurrently.
    spawn: tokio::sync::Mutex<()>,
}

/// Owns the MCP children: lazily spawned per agent, reused across calls, closed on idle or agent exit.
pub struct SessionManager {
    servers: Vec<Arc<McpServer>>,
    max_sessions: usize,
    sessions: DashMap<AgentId, AgentSession>,
    shared: Shared,
    ws: BlockingMutex<std::path::PathBuf>,
}

impl SessionManager {
    /// Builds a manager for `servers`; `max_sessions` caps live per-agent sessions (ignored for shared ones).
    pub fn new(servers: Vec<Arc<McpServer>>, max_sessions: usize) -> Arc<Self> {
        Arc::new(Self {
            servers,
            max_sessions: max_sessions.max(1),
            sessions: DashMap::new(),
            shared: Shared {
                shared: BlockingMutex::new(HashMap::new()),
                spawn: tokio::sync::Mutex::new(()),
            },
            ws: BlockingMutex::new(std::path::PathBuf::from(".")),
        })
    }

    /// Directory the servers are spawned in (normally the workspace). Call once at startup.
    pub fn set_workspace(&self, ws: &Path) {
        *self.ws.lock() = ws.to_path_buf();
    }

    /// True when at least one server is configured (the reaper then has work to do).
    pub fn has_servers(&self) -> bool {
        !self.servers.is_empty()
    }

    /// Configured servers.
    #[cfg(test)]
    pub fn servers(&self) -> &[Arc<McpServer>] {
        &self.servers
    }

    /// Looks up a configured server by name.
    pub fn server(&self, name: &str) -> Option<Arc<McpServer>> {
        self.servers.iter().find(|s| s.name == name).cloned()
    }

    /// Number of live agent sessions (the value reported by "browser busy"); used by tests.
    #[cfg(test)]
    pub fn n_sessions(&self) -> usize {
        self.sessions.len()
    }

    /// Returns the client for `agent` and `server`, spawning (and handshaking) it on first use, and
    /// reusing it across calls. Callers that need a *new* child pass `fresh = true` (the retry after
    /// a transport error does, so a crashed server is really replaced).
    async fn client_either(
        &self,
        agent: AgentId,
        server: &str,
        fresh: bool,
    ) -> Result<Arc<Mutex<McpClient>>, String> {
        let srv = self
            .server(server)
            .ok_or_else(|| format!("unknown mcp server `{server}`"))?;
        if srv.per_agent {
            self.agent_client(agent, &srv, fresh).await
        } else {
            self.shared_client(&srv, fresh).await
        }
    }

    /// Like [`SessionManager::client`], but respawns once and retries when the child died or a call
    /// failed with a transport error.
    pub async fn call(
        &self,
        agent: AgentId,
        server: &str,
        tool: &str,
        args: Value,
        timeout: Duration,
        cancel: &CancellationToken,
    ) -> Result<CallToolResult, String> {
        let srv = self
            .server(server)
            .ok_or_else(|| format!("unknown mcp server `{server}`"))?;
        // One retry, never more: a server that keeps dying must surface its error, not loop.
        let mut attempt = 0;
        loop {
            let client = self.client_either(agent, server, attempt > 0).await?;
            // Drop our reference before locking: a client held only by the map (and by a call that
            // already failed on it) can then be reclaimed by `forget` instead of lingering.
            let dead_before = client_is_dead(&client);
            let outcome = {
                let mut guard = client.lock().await;
                if dead_before || guard.is_dead() {
                    Err(format!(
                        "mcp server `{}` exited during tools/call",
                        srv.name
                    ))
                } else {
                    guard.call_tool(tool, args.clone(), timeout, cancel).await
                }
            };
            match outcome {
                Ok(r) => return Ok(r),
                Err(e) => {
                    if cancel.is_cancelled() {
                        return Err(e);
                    }
                    if attempt == 0 && is_transport_error(&e) {
                        attempt += 1;
                        tracing::debug!(server = %srv.name, %e, "mcp call failed; respawning once");
                        // Drop this reference first so `evict` can reclaim the client and kill the
                        // dead child; a client still in flight is left to its caller (retry fails).
                        drop(client);
                        self.evict(agent, &srv).await;
                        continue;
                    }
                    return Err(e);
                }
            }
        }
    }

    /// Drops the client for one `(agent, server)` pair, e.g. after a transport error.
    async fn evict(&self, agent: AgentId, srv: &Arc<McpServer>) {
        if srv.per_agent {
            self.forget(agent, &srv.name);
        } else if let Some(m) = self.shared.shared.lock().remove(&srv.name) {
            close_client(m);
        }
    }

    /// Drops the client for one `(agent, server)` pair so the next call respawns it. A busy client
    /// (a call in flight) is left alone: that call owns the pipe, and the next call re-checks.
    fn forget(&self, agent: AgentId, server: &str) {
        let mut s = match self.sessions.get_mut(&agent) {
            Some(s) => s,
            None => return,
        };
        let Some(c) = s.clients.get(server).cloned() else {
            return;
        };
        if Arc::strong_count(&c) > 1 && c.try_lock().is_err() {
            tracing::debug!(agent, server, "mcp client busy; leaving it for its caller");
            return;
        }
        s.clients.remove(server);
        s.last_used.remove(server);
        drop(s);
        drop(c); // the last reference: kill_on_drop reaps the child
    }

    async fn agent_client(
        &self,
        agent: AgentId,
        srv: &Arc<McpServer>,
        fresh: bool,
    ) -> Result<Arc<Mutex<McpClient>>, String> {
        if !fresh {
            if let Some(existing) = self.reuse(agent, &srv.name) {
                return Ok(existing);
            }
        }
        let _guard = self.shared.spawn.lock().await;
        // Re-check under the lock: another task may have spawned it meanwhile.
        if !fresh {
            if let Some(existing) = self.reuse(agent, &srv.name) {
                return Ok(existing);
            }
        }
        let n = self.sessions.len();
        let cap = srv.session_cap(self.max_sessions);
        if !self.sessions.contains_key(&agent) && n >= cap {
            return Err(busy_message(n));
        }
        let c = Arc::new(Mutex::new(self.spawn_client(srv).await?));
        tracing::debug!(agent, server = %srv.name, pid = ?c.try_lock().ok().and_then(|g| g.pid()), fresh, "mcp session ready");
        let mut s = self.sessions.entry(agent).or_insert_with(AgentSession::new);
        s.clients.insert(srv.name.clone(), c.clone());
        s.touch(&srv.name);
        Ok(c)
    }

    /// Returns an existing live client for `(agent, server)` and marks it used. A client whose child
    /// already exited is dropped (never handed out: error messages would point at a corpse).
    fn reuse(&self, agent: AgentId, server: &str) -> Option<Arc<Mutex<McpClient>>> {
        let c = {
            let mut s = self.sessions.get_mut(&agent)?;
            let c = s.clients.get(server).cloned()?;
            s.touch(server);
            c
        };
        let dead = client_is_dead(&c);
        if dead {
            self.forget(agent, server);
            return None;
        }
        Some(c)
    }

    async fn shared_client(
        &self,
        srv: &Arc<McpServer>,
        fresh: bool,
    ) -> Result<Arc<Mutex<McpClient>>, String> {
        if !fresh {
            if let Some(c) = self.live_shared(&srv.name) {
                return Ok(c);
            }
        }
        let _guard = self.shared.spawn.lock().await;
        if !fresh {
            if let Some(c) = self.live_shared(&srv.name) {
                return Ok(c);
            }
        }
        let c = Arc::new(Mutex::new(self.spawn_client(srv).await?));
        self.shared
            .shared
            .lock()
            .insert(srv.name.clone(), c.clone());
        Ok(c)
    }

    /// The shared client for `server` if its child is still alive.
    fn live_shared(&self, server: &str) -> Option<Arc<Mutex<McpClient>>> {
        let c = self.shared.shared.lock().get(server).cloned()?;
        if c.try_lock().is_ok_and(|mut g| g.is_dead()) {
            self.shared.shared.lock().remove(server);
            drop(c);
            return None;
        }
        Some(c)
    }

    /// Spawns and handshakes a client, bounded by `start_timeout_s`.
    async fn spawn_client(&self, srv: &Arc<McpServer>) -> Result<McpClient, String> {
        let ws = self.ws.lock().clone();
        let mut client =
            tokio::time::timeout(srv.start_timeout(), McpClient::spawn(srv.clone(), &ws))
                .await
                .map_err(|_| {
                    format!(
                        "mcp server `{}` failed to start: timed out after {}s",
                        srv.name, srv.start_timeout_s
                    )
                })??;
        tokio::time::timeout(srv.start_timeout(), client.handshake())
            .await
            .map_err(|_| {
                format!(
                    "mcp server `{}` failed to start: handshake timed out after {}s",
                    srv.name, srv.start_timeout_s
                )
            })??;
        Ok(client)
    }

    /// Closes every client this agent owns; the children die on drop.
    pub fn close(&self, agent: AgentId) {
        let Some((_, session)) = self.sessions.remove(&agent) else {
            return;
        };
        let clients: Vec<Arc<Mutex<McpClient>>> = session.clients.into_values().collect();
        if clients.is_empty() {
            return;
        }
        tracing::debug!(agent, clients = clients.len(), "closing mcp session");
        // Synchronous: the caller may be `complete()`/`fail()`/`cancel_tree()` in a context where a
        // spawned task is not guaranteed to run again (tests, shutdown) and the child must not linger.
        for c in clients {
            close_client(c);
        }
    }

    /// Drops all sessions synchronously (shutdown/restart): `kill_on_drop` reaps the children.
    pub fn close_all_blocking(&self) {
        self.sessions.clear();
        let shared: Vec<Arc<Mutex<McpClient>>> = {
            let mut g = self.shared.shared.lock();
            g.drain().map(|(_, v)| v).collect()
        };
        // Still-referenced clients die when their last owner drops them (`kill_on_drop`).
        drop(shared);
    }

    /// Closes sessions idle for longer than their server's `idle_timeout_s` (0 = never).
    pub fn reap_idle(&self) {
        let mut expired: Vec<AgentId> = Vec::new();
        for s in self.sessions.iter() {
            let stale = s.clients.keys().any(|name| {
                self.server(name)
                    .and_then(|srv| srv.idle_timeout())
                    .is_some_and(|t| s.idle_ms(name) >= t.as_millis() as i64)
            });
            if stale {
                expired.push(*s.key());
            }
        }
        for id in expired {
            tracing::debug!(agent = id, "reaping idle mcp session");
            self.close(id);
        }
    }

    /// Spawns the background reaper (tick every ~20s).
    pub fn spawn_reaper(self: &Arc<Self>) -> JoinHandle<()> {
        let me = self.clone();
        tokio::spawn(async move {
            let mut tick = tokio::time::interval(Duration::from_secs(REAP_TICK_S));
            tick.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
            loop {
                tick.tick().await;
                me.reap_idle();
            }
        })
    }
}

impl Drop for SessionManager {
    fn drop(&mut self) {
        self.close_all_blocking();
    }
}

/// True when the client's child has exited. A busy lock means another task is mid-call, so the
/// child was alive a moment ago: report "alive" rather than handing the pipe to a corpse.
fn client_is_dead(c: &Arc<Mutex<McpClient>>) -> bool {
    c.try_lock().is_ok_and(|mut g| g.is_dead())
}

/// Whether an error string means the child/pipe is gone (worth a respawn).
fn is_transport_error(e: &str) -> bool {
    [
        "stdin closed",
        "exited",
        "broken pipe",
        "Broken pipe",
        "closed pipe",
        "EOF",
    ]
    .iter()
    .any(|s| e.contains(s))
}

/// Error returned when a new agent needs a session but `max_sessions` are already live.
fn busy_message(n: usize) -> String {
    format!("browser busy: {n} sessions in use, retry later")
}

/// Ends one client's child. Synchronous on purpose: the reaper must work even if the runtime stops
/// polling tasks (tests, `Drop` during shutdown).
fn close_client(c: Arc<Mutex<McpClient>>) {
    match Arc::try_unwrap(c) {
        Ok(m) => m.into_inner().kill_blocking(),
        Err(shared) => {
            // Still referenced elsewhere (in-flight call): kill the child through a brief lock; the
            // in-flight request then fails with "server exited" instead of hanging.
            if let Ok(mut guard) = shared.try_lock() {
                guard.kill_blocking();
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn text(s: &str) -> Content {
        Content::Text(s.to_owned())
    }

    #[test]
    fn frame_round_trip() {
        let v = rpc_request(7, "tools/list", Some(json!({})));
        let frame = encode_frame(&v);
        assert_eq!(*frame.last().unwrap(), b'\n');
        let line = String::from_utf8(frame).unwrap();
        assert_eq!(parse_frame(&line).unwrap(), v);
        // Tolerates CRLF and surrounding whitespace.
        assert_eq!(parse_frame(&format!("{}\r\n", v.to_string())).unwrap(), v);
        assert_eq!(parse_frame(&format!("  {}  ", v.to_string())).unwrap(), v);
    }

    #[test]
    fn frame_bad_json() {
        assert!(matches!(
            parse_frame("{not json"),
            Err(FrameError::BadJson(_))
        ));
        assert!(matches!(parse_frame(""), Err(FrameError::BadJson(_))));
    }

    #[test]
    fn frame_rejects_non_object() {
        assert_eq!(parse_frame("[1,2,3]").unwrap_err(), FrameError::NotObject);
        assert_eq!(parse_frame("42").unwrap_err(), FrameError::NotObject);
        assert_eq!(parse_frame("\"hi\"").unwrap_err(), FrameError::NotObject);
    }

    #[test]
    fn request_vs_notification() {
        let req = rpc_request(1, "initialize", Some(json!({"a": 1})));
        assert_eq!(req["jsonrpc"], "2.0");
        assert_eq!(req["id"], 1);
        assert_eq!(req["method"], "initialize");
        assert_eq!(req["params"]["a"], 1);

        let notif = rpc_notification("notifications/initialized", None);
        assert_eq!(notif["jsonrpc"], "2.0");
        assert!(notif.get("id").is_none());
        assert!(notif.get("params").is_none());
        assert_eq!(
            split_message(notif).unwrap(),
            MessageKind::Notification {
                method: "notifications/initialized".into(),
                params: Value::Null
            }
        );
    }

    #[test]
    fn split_response_ok_and_error() {
        let ok =
            split_message(json!({"jsonrpc": "2.0", "id": 5, "result": {"tools": []}})).unwrap();
        match ok {
            MessageKind::Response { id, result } => {
                assert_eq!(id, 5);
                assert_eq!(result.unwrap()["tools"], json!([]));
            }
            other => panic!("expected response, got {other:?}"),
        }
        let err = split_message(
            json!({"jsonrpc": "2.0", "id": 6, "error": {"code": -32601, "message": "nope"}}),
        )
        .unwrap();
        match err {
            MessageKind::Response { id, result } => {
                assert_eq!(id, 6);
                assert_eq!(
                    result.unwrap_err(),
                    RpcError {
                        code: -32601,
                        message: "nope".into()
                    }
                );
            }
            other => panic!("expected response, got {other:?}"),
        }
    }

    #[test]
    fn split_server_request_and_missing_id() {
        let req = split_message(json!({"jsonrpc": "2.0", "id": 3, "method": "ping", "params": {}}))
            .unwrap();
        assert_eq!(
            req,
            MessageKind::ServerRequest {
                id: 3,
                method: "ping".into(),
                params: json!({})
            }
        );
        // A response without an id cannot be routed.
        assert_eq!(
            split_message(json!({"jsonrpc": "2.0", "result": {}})).unwrap_err(),
            FrameError::MissingId
        );
    }

    #[test]
    fn content_parses_blocks() {
        let parts: Vec<Content> = json!([
            {"type": "text", "text": "hi"},
            {"type": "image", "mimeType": "image/png", "data": "AAAA"},
            {"type": "resource", "resource": {"uri": "file:///tmp/x.txt", "text": "body"}},
            {"type": "audio", "data": "zzz"},
        ])
        .as_array()
        .unwrap()
        .iter()
        .map(Content::from_value)
        .collect();
        assert_eq!(parts[0], text("hi"));
        assert_eq!(
            parts[1],
            Content::Image {
                mime: "image/png".into(),
                data: "AAAA".into()
            }
        );
        assert!(matches!(parts[2], Content::Resource(_)));
        assert_eq!(parts[3], Content::Other("audio".into()));

        let r = CallToolResult::from_value(
            &json!({"content": [{"type": "text", "text": "ok"}], "isError": true}),
        );
        assert!(r.is_error);
        assert_eq!(r.content.len(), 1);
    }

    #[test]
    fn convert_text_image_resource() {
        let parts = vec![
            text("first"),
            Content::Image {
                mime: "image/png".into(),
                data: "AAAA".into(),
            },
            Content::Resource(json!({"uri": "file:///tmp/x.txt"})),
            Content::Other("audio".into()),
            text("last"),
        ];
        let out = convert_content(&parts, false, 10_000);
        assert!(!out.is_error);
        assert!(out.finish.is_none());
        let expected = [
            "first",
            "[image omitted: model is text-only]",
            "[resource omitted: file:///tmp/x.txt]",
            "[audio omitted]",
            "last",
        ]
        .join("\n");
        assert_eq!(out.text, expected);
        assert!(!out.text.contains("AAAA"), "base64 must never leak");
    }

    #[test]
    fn convert_empty_and_error() {
        let out = convert_content(&[], false, 100);
        assert_eq!(out.text, "(no output)");
        assert!(!out.is_error);

        let out = convert_content(&[text("  ")], false, 100);
        assert_eq!(out.text, "(no output)");

        let out = convert_content(&[text("boom")], true, 100);
        assert!(out.is_error);
        assert_eq!(out.text, "boom");
    }

    #[test]
    fn convert_clips_with_note() {
        let long = "x".repeat(500);
        let out = convert_content(&[text(&long)], false, 100);
        assert!(out.text.contains("…[truncated 400 bytes]"));
        assert!(out.text.len() < 200);
    }

    #[test]
    fn roles_filter() {
        let mk = |roles| McpServer {
            roles,
            ..McpServer::default()
        };
        assert!(mk(Roles::Any).visible_to(false));
        assert!(mk(Roles::Any).visible_to(true));
        assert!(mk(Roles::Orchestrator).visible_to(true));
        assert!(!mk(Roles::Orchestrator).visible_to(false));
        assert!(mk(Roles::Subagent).visible_to(false));
        assert!(!mk(Roles::Subagent).visible_to(true));
    }

    #[test]
    fn tail_lines_keeps_last() {
        assert_eq!(tail_lines("a\n\nb\nc\n", 2), "b | c");
        assert_eq!(tail_lines("", 3), "");
    }

    #[test]
    fn transport_errors_are_detected() {
        assert!(is_transport_error(
            "mcp server `x` stdin closed: broken pipe"
        ));
        assert!(is_transport_error(
            "mcp server `x` exited during tools/call"
        ));
        assert!(!is_transport_error("mcp `x` tools/call failed: boom"));
    }

    // -----------------------------------------------------------------------------------------
    // kill_group: the process-group kill behind `McpClient::kill_now`. Regression for the procps
    // bug where an external `kill -KILL -<pid>` starting with `1` becomes `-1`, i.e. SIGKILL to
    // every process in the container. `libc::kill` has no such parsing step.
    // -----------------------------------------------------------------------------------------

    #[cfg(unix)]
    fn alive(pid: u32) -> bool {
        // A zombie counts as gone: check /proc state where available, else `kill -0`.
        if let Ok(stat) = std::fs::read_to_string(format!("/proc/{pid}/stat")) {
            let state = stat
                .rsplit_once(')')
                .and_then(|(_, rest)| rest.split_whitespace().next());
            return !matches!(state, Some("Z") | None);
        }
        unsafe { libc::kill(pid as i32, 0) == 0 }
    }

    #[cfg(unix)]
    fn wait_gone(pid: u32, ms: u64) -> bool {
        let t = std::time::Instant::now();
        while t.elapsed() < Duration::from_millis(ms) {
            if !alive(pid) {
                return true;
            }
            std::thread::sleep(Duration::from_millis(10));
        }
        !alive(pid)
    }

    #[cfg(unix)]
    #[test]
    fn kill_group_kills_the_group_but_not_bystanders() {
        use std::os::unix::process::CommandExt as _;
        use std::process::{Command as StdCommand, Stdio as StdStdio};
        // The "child" leads its own process group and starts a grandchild in the same group. It
        // prints both pids so the test can verify each one.
        let mut child = StdCommand::new("sh")
            .arg("-c")
            .arg("sh -c 'sleep 120' & echo $!; echo READY; wait")
            .stdin(StdStdio::null())
            .stdout(StdStdio::piped())
            .process_group(0)
            .spawn()
            .expect("spawn the group leader");
        let pid = child.id();
        assert!(pid > 1, "the test needs a real pid, got {pid}");
        // Read the grandchild pid.
        let out = {
            use std::io::{BufRead, BufReader};
            let mut r = BufReader::new(child.stdout.take().expect("stdout"));
            let mut line = String::new();
            r.read_line(&mut line).expect("grandchild pid");
            line
        };
        let grandchild: u32 = out.trim().parse().expect("numeric grandchild pid");
        // A bystander in a DIFFERENT process group: it must survive.
        let mut bystander = StdCommand::new("sleep")
            .arg("120")
            .stdin(StdStdio::null())
            .process_group(0)
            .spawn()
            .expect("spawn the bystander");
        let bystander_pid = bystander.id();
        assert_ne!(pid, bystander_pid);
        assert!(alive(pid), "leader alive before the kill");
        assert!(alive(grandchild), "grandchild alive before the kill");
        assert!(alive(bystander_pid), "bystander alive before the kill");

        kill_group(pid);

        assert!(
            wait_gone(pid, 3000),
            "the group leader ({pid}) must be dead"
        );
        assert!(
            wait_gone(grandchild, 3000),
            "the grandchild ({grandchild}) must die with its group"
        );
        // The whole point of the bug: nothing outside the group is touched.
        assert!(
            alive(bystander_pid),
            "a process in another group must survive"
        );

        // Clean up what we own (never a negative pid from a shell).
        let _ = bystander.kill();
        let _ = bystander.wait();
        let _ = child.wait();
    }

    #[cfg(unix)]
    #[test]
    fn kill_group_refuses_pid_zero_and_one() {
        // Both would address "the caller's group" / "every process": the helper must never do that.
        // If it did, this test process would not survive to report it.
        kill_group(0);
        kill_group(1);
        // Getting here at all is the assertion; also prove we are still able to spawn and kill.
        let mut c = std::process::Command::new("sleep")
            .arg("30")
            .spawn()
            .expect("still alive");
        assert!(alive(std::process::id()), "the test process survived");
        let _ = c.kill();
        let _ = c.wait();
    }

    #[cfg(unix)]
    #[test]
    fn no_source_file_shells_out_to_kill_with_a_negative_pid() {
        // Guards the whole crate, not just this module: procps < 4.0.5 misreads `kill -KILL -12345`
        // (leading `1` becomes `-1`) and SIGKILLs every process in the container.
        fn walk(dir: &Path, out: &mut Vec<std::path::PathBuf>) {
            let Ok(rd) = std::fs::read_dir(dir) else {
                return;
            };
            for e in rd.flatten() {
                let p = e.path();
                if p.is_dir() {
                    walk(&p, out);
                } else if p.extension().is_some_and(|x| x == "rs") {
                    out.push(p);
                }
            }
        }
        let src = Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
        let mut files = Vec::new();
        walk(&src, &mut files);
        assert!(!files.is_empty(), "no sources found under {src:?}");
        for f in files {
            let text = std::fs::read_to_string(&f).expect("read source");
            for (i, line) in text.lines().enumerate() {
                let negative_pid_arg =
                    line.contains("format!(\"-{") || line.contains("format!(\"-{}");
                let external_kill = line.contains("\"kill\"") || line.contains("\"-KILL\"");
                let uses_libc = line.contains("libc::kill");
                if (negative_pid_arg && !uses_libc)
                    || (external_kill && !uses_libc && line.contains('-'))
                {
                    panic!(
                        "{}:{} builds an external kill with a negative pid (use libc::kill): {line}",
                        f.display(),
                        i + 1
                    );
                }
            }
        }
    }
}
