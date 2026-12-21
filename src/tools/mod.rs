// Tool framework: trait, registry with permission-filtered spec caching, argument checking.

mod agents;
pub(crate) mod fs;
pub(crate) mod mcp;
mod memory;
mod shell;
mod web;

use crate::agent::{Agent, perm};
use crate::model::ToolSpec;
use crate::runtime::Runtime;
use async_trait::async_trait;
use dashmap::DashMap;
use futures::future::BoxFuture;
use serde::de::DeserializeOwned;
use serde_json::Value;
use std::collections::HashMap;
use std::sync::Arc;
use std::time::Duration;
use tokio_util::sync::CancellationToken;

/// How a tool ends the agent's turn. Complete/Fail end the goal; Sleep parks the agent until mail or a timer.
pub enum Finish {
    Complete(Value),
    Fail(String),
    Sleep(Duration),
}

pub struct ToolOut {
    pub text: String,
    pub is_error: bool,
    pub finish: Option<Finish>,
}

impl ToolOut {
    pub fn ok(text: impl Into<String>) -> Self {
        Self {
            text: text.into(),
            is_error: false,
            finish: None,
        }
    }
    pub fn err(text: String) -> Self {
        Self {
            text,
            is_error: true,
            finish: None,
        }
    }
    pub fn json(v: Value) -> Self {
        Self::ok(v.to_string())
    }
}

impl<E: std::fmt::Display> From<Result<ToolOut, E>> for ToolOut {
    fn from(r: Result<ToolOut, E>) -> Self {
        r.unwrap_or_else(|e| ToolOut::err(e.to_string()))
    }
}

pub struct ToolCtx {
    pub rt: Arc<Runtime>,
    pub agent: Arc<Agent>,
    pub cancel: CancellationToken,
}

/// Which agents a tool is offered to.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Roles {
    Any,
    Orchestrator,
    /// Goal lifecycle tools: the orchestrator has no goal and must never become terminal.
    Subagent,
}

/// Implement to add a tool; register it in `ToolRegistry`. The core runtime needs no change.
#[async_trait]
pub trait Tool: Send + Sync {
    fn spec(&self) -> &ToolSpec;
    /// Permission bit required (see `agent::perm`).
    fn perm(&self) -> u16;
    /// Safe to re-run after a crash (no external side effects).
    fn idempotent(&self) -> bool;
    fn roles(&self) -> Roles {
        Roles::Any
    }
    fn timeout(&self) -> Duration {
        Duration::from_secs(60)
    }
    async fn call(&self, ctx: ToolCtx, args: Value) -> ToolOut;

    fn allowed(&self, perms: u16, orchestrator: bool) -> bool {
        let role_ok = match self.roles() {
            Roles::Any => true,
            Roles::Orchestrator => orchestrator,
            Roles::Subagent => !orchestrator,
        };
        perms & self.perm() == self.perm() && role_ok
    }
}

type Handler = fn(ToolCtx, Value) -> BoxFuture<'static, ToolOut>;

/// A tool backed by a plain async function. Builtins use this; external tools may implement `Tool` directly.
pub struct FnTool {
    pub spec: ToolSpec,
    pub perm: u16,
    pub idempotent: bool,
    pub roles: Roles,
    pub timeout: Duration,
    pub handler: Handler,
}

#[async_trait]
impl Tool for FnTool {
    fn spec(&self) -> &ToolSpec {
        &self.spec
    }
    fn perm(&self) -> u16 {
        self.perm
    }
    fn idempotent(&self) -> bool {
        self.idempotent
    }
    fn roles(&self) -> Roles {
        self.roles
    }
    fn timeout(&self) -> Duration {
        self.timeout
    }
    async fn call(&self, ctx: ToolCtx, args: Value) -> ToolOut {
        (self.handler)(ctx, args).await
    }
}

/// Builder shorthand used by the builtin modules.
pub(crate) fn tool(
    name: &'static str,
    description: &'static str,
    schema: Value,
    perm: u16,
    idempotent: bool,
    handler: Handler,
) -> FnTool {
    FnTool {
        spec: ToolSpec {
            name,
            description,
            schema,
        },
        perm,
        idempotent,
        roles: Roles::Any,
        timeout: Duration::from_secs(60),
        handler,
    }
}

pub struct ToolRegistry {
    tools: Vec<Arc<dyn Tool>>,
    by_name: HashMap<&'static str, usize>,
    /// Specs per (perms, role): built once, shared by every turn.
    cache: DashMap<(u16, bool), Arc<[ToolSpec]>>,
}

impl ToolRegistry {
    pub fn builtin() -> Self {
        let mut r = Self {
            tools: vec![],
            by_name: HashMap::new(),
            cache: DashMap::new(),
        };
        for t in agents::tools()
            .into_iter()
            .chain(memory::tools())
            .chain(fs::tools())
            .chain(shell::tools())
            .chain(web::tools())
        {
            r.register(Arc::new(t));
        }
        r
    }

    pub fn register(&mut self, t: Arc<dyn Tool>) {
        self.by_name.insert(t.spec().name, self.tools.len());
        self.tools.push(t);
        self.cache.clear();
    }

    pub fn get(&self, name: &str) -> Option<&Arc<dyn Tool>> {
        self.by_name.get(name).map(|&i| &self.tools[i])
    }

    pub fn specs_for(&self, perms: u16, orchestrator: bool) -> Arc<[ToolSpec]> {
        self.cache
            .entry((perms, orchestrator))
            .or_insert_with(|| {
                self.tools
                    .iter()
                    .filter(|t| t.allowed(perms, orchestrator))
                    .map(|t| t.spec().clone())
                    .collect()
            })
            .clone()
    }
}

/// Checks the object shape and required fields from the tool schema; types are checked by each tool's deserialisation.
pub fn check_args(spec: &ToolSpec, args: &Value) -> Result<(), String> {
    if let Some(raw) = args.get("__invalid_json") {
        return Err(format!(
            "arguments for `{}` were not valid JSON: {}",
            spec.name,
            crate::util::clip(&raw.to_string(), 300)
        ));
    }
    let obj = args
        .as_object()
        .ok_or_else(|| format!("arguments for `{}` must be a JSON object", spec.name))?;
    if let Some(req) = spec.schema["required"].as_array() {
        let missing: Vec<&str> = req
            .iter()
            .filter_map(Value::as_str)
            .filter(|k| !obj.contains_key(*k))
            .collect();
        if !missing.is_empty() {
            return Err(format!(
                "`{}` missing required argument(s): {}",
                spec.name,
                missing.join(", ")
            ));
        }
    }
    Ok(())
}

/// Deserialises typed arguments, mapping errors to a tool error.
pub(crate) fn parse<T: DeserializeOwned>(args: Value) -> Result<T, String> {
    serde_json::from_value(args).map_err(|e| format!("invalid arguments: {e}"))
}

pub(crate) const BASIC: u16 = perm::BASIC;
