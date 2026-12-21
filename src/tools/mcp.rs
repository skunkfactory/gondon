// MCP tools: every tool a configured MCP server announces is registered as `<server>__<tool>`.
// Registration is dynamic — `ToolRegistry::builtin()` knows nothing about MCP; names and descriptions
// are interned once at startup with `Box::leak` (bounded to configured servers × tools), never per call.

use super::{Roles, Tool, ToolCtx, ToolOut, ToolRegistry};
use crate::agent::perm;
use crate::mcp::{McpServer, McpToolInfo, SessionManager};
use crate::model::ToolSpec;
use async_trait::async_trait;
use serde_json::Value;
use std::sync::Arc;
use std::time::Duration;

/// Grace added on top of `call_timeout_s` so the inner call times out (with a good message) first.
const TIMEOUT_GRACE_S: u64 = 5;

/// One tool of one MCP server, as seen by the tool framework.
pub struct McpTool {
    spec: ToolSpec,
    server: Arc<McpServer>,
    tool: String,
    sm: Arc<SessionManager>,
    roles: Roles,
    timeout: Duration,
}

impl McpTool {
    /// `schema` is the server's `inputSchema`, registered verbatim.
    pub fn new(
        server: Arc<McpServer>,
        tool: String,
        description: &str,
        schema: Value,
        sm: Arc<SessionManager>,
        roles: Roles,
        timeout: Duration,
    ) -> Arc<dyn Tool> {
        let name: &'static str = Box::leak(format!("{}__{}", server.name, tool).into_boxed_str());
        let desc: &'static str = Box::leak(
            format!("[MCP server `{}`] {}", server.name, description.trim()).into_boxed_str(),
        );
        Arc::new(Self {
            spec: ToolSpec {
                name,
                description: desc,
                schema,
            },
            server,
            tool,
            sm,
            roles,
            timeout,
        })
    }
}

#[async_trait]
impl Tool for McpTool {
    fn spec(&self) -> &ToolSpec {
        &self.spec
    }
    fn perm(&self) -> u16 {
        perm::NETWORK
    }
    fn idempotent(&self) -> bool {
        false
    }
    fn roles(&self) -> Roles {
        self.roles
    }
    fn timeout(&self) -> Duration {
        self.timeout
    }
    async fn call(&self, ctx: ToolCtx, args: Value) -> ToolOut {
        self.call_inner(ctx, args).await
    }
}

impl McpTool {
    /// Handler body: resolve the per-agent client through the session manager (which respawns once on a
    /// transport failure), call the tool, render + clip the content. Failures are prefixed with
    /// `<server>__<tool>: ` so the model can tell which tool broke.
    ///
    /// Nothing is spawned here before permissions were checked: `Runtime::run_tool` calls
    /// `tool.allowed()` (and the approval gate) *before* `tool.call()`, so a denied call never reaches
    /// the session manager at all.
    async fn call_inner(&self, c: ToolCtx, args: Value) -> ToolOut {
        let label = self.spec.name;
        c.rt.set_activity(&c.agent, format!("{}: {}", self.server.name, self.tool));
        let timeout = Duration::from_secs(self.server.call_timeout_s.max(1));
        let res = self
            .sm
            .call(
                c.agent.id,
                &self.server.name,
                &self.tool,
                args,
                timeout,
                &c.cancel,
            )
            .await;
        match res {
            Ok(r) => {
                crate::mcp::convert_content(&r.content, r.is_error, c.rt.cfg.tools.output_chars)
            }
            Err(_) if c.cancel.is_cancelled() => ToolOut::err(format!("{label}: cancelled")),
            Err(e) => ToolOut::err(format!("{label}: {e}")),
        }
    }
}

/// Registers the tools a server announced, honouring its `include` filter when given.
/// Returns how many tools were added.
pub fn n_tools(
    reg: &mut ToolRegistry,
    server: &Arc<McpServer>,
    infos: Vec<McpToolInfo>,
    include: Option<&Vec<String>>,
    sm: &Arc<SessionManager>,
) -> usize {
    let mut n = 0;
    for info in infos {
        if let Some(inc) = include {
            if !inc.iter().any(|i| i.trim() == info.name) {
                continue;
            }
        }
        reg.register(McpTool::new(
            server.clone(),
            info.name,
            &info.description,
            info.input_schema,
            sm.clone(),
            server.roles,
            Duration::from_secs(server.call_timeout_s.max(1) + TIMEOUT_GRACE_S),
        ));
        n += 1;
    }
    n
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mcp::McpToolInfo;
    use serde_json::json;

    fn info(name: &str) -> McpToolInfo {
        McpToolInfo {
            name: name.into(),
            description: format!("does {name}"),
            input_schema: json!({"type":"object","properties":{"q":{"type":"string"}}}),
        }
    }

    fn setup(roles: Roles) -> (Arc<McpServer>, Arc<SessionManager>) {
        let s = Arc::new(McpServer {
            name: "browser".into(),
            command: "true".into(),
            roles,
            call_timeout_s: 30,
            ..Default::default()
        });
        let sm = SessionManager::new(vec![s.clone()], 16);
        (s, sm)
    }

    #[test]
    fn include_filter_selects_tools() {
        let (s, sm) = setup(Roles::Any);
        let mut reg = ToolRegistry::builtin();
        let include = vec!["navigate".to_string(), " snapshot ".to_string()];
        let n = n_tools(
            &mut reg,
            &s,
            vec![info("navigate"), info("snapshot"), info("click")],
            Some(&include),
            &sm,
        );
        assert_eq!(n, 2, "only the included tools are registered");
        assert!(reg.get("browser__navigate").is_some());
        assert!(reg.get("browser__snapshot").is_some(), "whitespace trimmed");
        assert!(reg.get("browser__click").is_none());
    }

    #[test]
    fn no_include_means_every_tool_and_specs_are_verbatim() {
        let (s, sm) = setup(Roles::Subagent);
        let mut reg = ToolRegistry::builtin();
        let n = n_tools(
            &mut reg,
            &s,
            vec![info("navigate"), info("click")],
            None,
            &sm,
        );
        assert_eq!(n, 2);
        let t = reg.get("browser__navigate").expect("registered");
        assert_eq!(t.perm(), perm::NETWORK);
        assert!(!t.idempotent());
        assert!(
            matches!(t.roles(), Roles::Subagent),
            "roles come from config"
        );
        assert_eq!(
            t.spec().schema,
            json!({"type":"object","properties":{"q":{"type":"string"}}}),
            "inputSchema verbatim"
        );
        assert!(
            t.spec().description.contains("browser"),
            "prefixes the server"
        );
        assert_eq!(
            t.timeout(),
            Duration::from_secs(35),
            "call_timeout_s + 5s grace"
        );
    }
}
