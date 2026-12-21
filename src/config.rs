// Gondon configuration: providers, model roles, limits, tool policy, memory. Loaded from TOML.

use crate::tools::Roles;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, Deserialize)]
#[serde(default)]
pub struct Config {
    pub bind: String,
    pub data_dir: PathBuf,
    pub workspace: PathBuf,
    pub providers: Vec<ProviderCfg>,
    pub models: ModelsCfg,
    pub limits: Limits,
    pub tools: ToolsCfg,
    pub memory: MemoryCfg,
    /// MCP stdio servers exposed to agents as `<name>__<tool>`. Empty = no MCP tools at all.
    pub mcp: Vec<McpServerCfg>,
    /// Cap on simultaneous per-agent MCP sessions of one server (a per-`[[mcp]]` override exists).
    pub mcp_max_sessions: usize,
}

impl Default for Config {
    fn default() -> Self {
        Self {
            bind: "127.0.0.1:7777".into(),
            data_dir: "gondon-data".into(),
            workspace: "workspace".into(),
            providers: vec![ProviderCfg::scripted()],
            models: ModelsCfg::default(),
            limits: Limits::default(),
            tools: ToolsCfg::default(),
            memory: MemoryCfg::default(),
            mcp: vec![],
            mcp_max_sessions: 16,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum ProviderKind {
    /// Any OpenAI-compatible `/chat/completions` endpoint (OpenAI, OpenRouter, Groq, Ollama, vLLM, llama.cpp...).
    Openai,
    /// Anthropic Messages API.
    Anthropic,
    /// Deterministic in-process driver for benchmarks and tests. Not an LLM.
    Scripted,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(default)]
pub struct ProviderCfg {
    pub name: String,
    pub kind: ProviderKind,
    pub base_url: String,
    /// Environment variable holding the API key.
    pub api_key_env: Option<String>,
    /// Max simultaneous in-flight requests to this provider (independent of agent count).
    pub max_concurrency: usize,
    pub timeout_s: u64,
    pub max_retries: u32,
    /// Per-model pricing and context window, keyed by model id.
    pub models: HashMap<String, ModelInfo>,
    /// Scripted provider only: simulated model latency.
    pub latency_ms: u64,
    /// User-Agent sent to this provider. Some gateways sit behind Cloudflare bot rules that challenge
    /// unknown agents from datacenter IPs; set a browser UA here if requests get a "Just a moment..." 403.
    pub user_agent: String,
}

impl Default for ProviderCfg {
    fn default() -> Self {
        Self {
            name: String::new(),
            kind: ProviderKind::Openai,
            base_url: String::new(),
            api_key_env: None,
            max_concurrency: 16,
            timeout_s: 180,
            max_retries: 3,
            models: HashMap::new(),
            latency_ms: 50,
            user_agent: concat!(
                "gondon/",
                env!("CARGO_PKG_VERSION"),
                " (+https://github.com/cappuch/gondon)"
            )
            .into(),
        }
    }
}

impl ProviderCfg {
    pub fn scripted() -> Self {
        Self {
            name: "scripted".into(),
            kind: ProviderKind::Scripted,
            max_concurrency: 1024,
            ..Default::default()
        }
    }
}

#[derive(Debug, Clone, Default, Deserialize, Serialize)]
#[serde(default)]
pub struct ModelInfo {
    /// USD per million input tokens.
    pub input_per_mtok: f64,
    /// USD per million output tokens.
    pub output_per_mtok: f64,
    pub context_tokens: Option<usize>,
    pub max_output_tokens: Option<u32>,
    /// Extra request-body fields merged into every request for this model, e.g. `reasoning_effort = "low"`.
    pub extra: serde_json::Map<String, serde_json::Value>,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(default)]
pub struct ModelsCfg {
    /// "provider/model"
    pub orchestrator: String,
    pub subagent: String,
    /// Optional complexity tiers for subagents; `spawn_agents` picks by `complexity`.
    pub tiers: Tiers,
    /// Models tried in order when the primary exhausts its retries.
    pub failover: Vec<String>,
}

impl Default for ModelsCfg {
    fn default() -> Self {
        Self {
            orchestrator: "scripted/orchestrator".into(),
            subagent: "scripted/worker".into(),
            tiers: Tiers::default(),
            failover: vec![],
        }
    }
}

#[derive(Debug, Clone, Default, Deserialize, Serialize)]
#[serde(default)]
pub struct Tiers {
    pub low: Option<String>,
    pub medium: Option<String>,
    pub high: Option<String>,
}

/// Runtime-adjustable limits.
#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(default)]
pub struct Limits {
    /// Agents executing a turn at once (model wait included). Provider concurrency caps requests separately.
    pub max_active: usize,
    /// Registered agents, all states.
    pub max_agents: usize,
    /// Max hierarchy depth below the orchestrator (orchestrator = 0).
    pub max_depth: u8,
    /// Max direct children per subagent. The orchestrator is bounded by `max_agents` only.
    pub max_children: usize,
    /// Model turns per agent attempt. 0 = unlimited.
    pub max_turns: u32,
}

impl Default for Limits {
    fn default() -> Self {
        Self {
            max_active: 64,
            max_agents: 1000,
            max_depth: 4,
            max_children: 16,
            max_turns: 40,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum Policy {
    Allow,
    Ask,
    Deny,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(default)]
pub struct ToolsCfg {
    pub shell_orchestrator: Policy,
    pub shell_subagent: Policy,
    pub file_write_subagent: Policy,
    pub network_subagent: Policy,
    /// Wrap shell commands in an OS sandbox (macOS sandbox-exec, Linux bwrap if installed, Windows job object + low-integrity token).
    pub shell_sandbox: bool,
    /// Allow network inside sandboxed shell.
    pub shell_network: bool,
    pub shell_timeout_s: u64,
    pub output_chars: usize,
    pub fetch_max_bytes: usize,
    /// Permit fetching private/loopback addresses.
    pub fetch_allow_private: bool,
    pub context_tokens: usize,
    pub mailbox_capacity: usize,
}

impl Default for ToolsCfg {
    fn default() -> Self {
        Self {
            shell_orchestrator: Policy::Ask,
            shell_subagent: Policy::Ask,
            file_write_subagent: Policy::Allow,
            network_subagent: Policy::Allow,
            shell_sandbox: true,
            shell_network: false,
            shell_timeout_s: 120,
            output_chars: 12_000,
            fetch_max_bytes: 4 << 20,
            fetch_allow_private: false,
            context_tokens: 32_000,
            mailbox_capacity: 64,
        }
    }
}

#[derive(Debug, Clone, Deserialize)]
#[serde(default)]
pub struct MemoryCfg {
    /// Directory of a Model2Vec static model (model.safetensors + tokenizer.json). None = built-in hashed embedder.
    pub model_dir: Option<PathBuf>,
    pub hash_dim: usize,
    /// Cosine similarity at or above which a same-kind entry counts as a duplicate.
    pub dedup_threshold: f32,
    /// Unverified entries older than this are purged. 0 = keep forever.
    pub retention_days: u32,
    pub max_entries: usize,
}

impl Default for MemoryCfg {
    fn default() -> Self {
        Self {
            model_dir: None,
            hash_dim: 384,
            dedup_threshold: 0.97,
            retention_days: 0,
            max_entries: 200_000,
        }
    }
}

/// One MCP stdio server (e.g. Playwright). Its tools are registered as `<name>__<tool>`.
#[derive(Debug, Clone, Deserialize)]
#[serde(default)]
pub struct McpServerCfg {
    /// Tool prefix: tools are registered as `<name>__<tool>`.
    pub name: String,
    /// Executable to spawn (`npx`, `uvx`, an absolute path...).
    pub command: String,
    #[serde(default)]
    pub args: Vec<String>,
    /// Extra environment variables for the child process.
    #[serde(default)]
    pub env: HashMap<String, String>,
    /// Give each agent its own server process/browser instead of sharing one across agents.
    pub per_agent: bool,
    /// Who may call these tools: "any" | "subagent" | "orchestrator".
    #[serde(default = "default_roles")]
    pub roles: Vec<String>,
    /// Cap on simultaneous sessions (processes) of this server. 0 = inherit `mcp_max_sessions`.
    pub max_sessions: usize,
    /// Idle sessions are reaped after this many seconds. 0 = never.
    pub idle_timeout_s: u64,
    /// Timeout for one `tools/call`. The tool's own timeout is this plus a small grace.
    pub call_timeout_s: u64,
    /// Timeout for spawn + `initialize` + `tools/list` at startup.
    pub start_timeout_s: u64,
    /// Register only these tools (from `tools/list`). None = all.
    pub include: Option<Vec<String>>,
}

fn default_roles() -> Vec<String> {
    vec!["any".to_string()]
}

impl Default for McpServerCfg {
    fn default() -> Self {
        Self {
            name: String::new(),
            command: String::new(),
            args: vec![],
            env: HashMap::new(),
            per_agent: true,
            roles: default_roles(),
            max_sessions: 0,
            idle_timeout_s: 600,
            call_timeout_s: 120,
            start_timeout_s: 20,
            include: None,
        }
    }
}

impl McpServerCfg {
    /// Effective session cap: `max_sessions`, else the global `mcp_max_sessions`.
    pub fn session_cap(&self, global: usize) -> usize {
        if self.max_sessions == 0 {
            global.max(1)
        } else {
            self.max_sessions
        }
    }

    /// Tool visibility from `roles`; unknown strings warn and are ignored (falling back to "any").
    pub fn role(&self) -> Roles {
        let mut out = Roles::Any;
        for r in &self.roles {
            match r.trim().to_ascii_lowercase().as_str() {
                "any" | "" => {
                    out = Roles::Any;
                    break;
                }
                "orchestrator" => out = Roles::Orchestrator,
                "subagent" => {
                    if out != Roles::Orchestrator {
                        out = Roles::Subagent;
                    }
                }
                other => tracing::warn!(
                    server = %self.name,
                    role = other,
                    "unknown mcp role; falling back to \"any\""
                ),
            }
        }
        out
    }

    /// The runtime form handed to `SessionManager` (global session cap applied per server).
    pub fn to_runtime(&self) -> crate::mcp::McpServer {
        self.to_runtime_capped(16)
    }

    /// The runtime form with `max_sessions` resolved against the global cap.
    pub fn to_runtime_capped(&self, global: usize) -> crate::mcp::McpServer {
        crate::mcp::McpServer {
            name: self.name.clone(),
            command: self.command.clone(),
            args: self.args.clone(),
            env: self.env.clone(),
            roles: self.role(),
            call_timeout_s: self.call_timeout_s,
            start_timeout_s: self.start_timeout_s,
            idle_timeout_s: self.idle_timeout_s,
            per_agent: self.per_agent,
            max_sessions: self.session_cap(global),
        }
    }
}

impl Config {
    pub fn load(path: &Path) -> anyhow::Result<Self> {
        let text = std::fs::read_to_string(path)?;
        Ok(toml::from_str(&text)?)
    }
}

/// Split "provider/model" (model may itself contain slashes).
pub fn split_model_ref(r: &str) -> (&str, &str) {
    r.split_once('/').unwrap_or((r, ""))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn no_mcp_section_means_no_servers() {
        let cfg: Config = toml::from_str("").unwrap();
        assert!(cfg.mcp.is_empty());
        assert_eq!(cfg.mcp_max_sessions, 16);
        assert!(Config::default().mcp.is_empty());
    }

    #[test]
    fn mcp_example_block_parses_with_defaults() {
        let cfg: Config = toml::from_str(
            r#"
mcp_max_sessions = 4

[[mcp]]
name = "browser"
command = "npx"
args = ["-y", "@playwright/mcp@0.0.88", "--headless"]
roles = ["subagent"]
include = ["browser_navigate", "browser_snapshot"]

[[mcp]]
name = "fs"
command = "uvx"
args = ["mcp-server-filesystem"]
env = { ROOT = "/workspace" }
per_agent = false
max_sessions = 3
idle_timeout_s = 60
call_timeout_s = 30
start_timeout_s = 5
"#,
        )
        .unwrap();
        assert_eq!(cfg.mcp_max_sessions, 4);
        assert_eq!(cfg.mcp.len(), 2);
        let b = &cfg.mcp[0];
        assert_eq!(b.name, "browser");
        assert_eq!(b.command, "npx");
        assert_eq!(b.args.len(), 3);
        assert_eq!(b.roles, vec!["subagent".to_string()]);
        assert_eq!(b.include.as_ref().map(Vec::len), Some(2));
        // defaults
        assert!(b.per_agent);
        assert_eq!(b.max_sessions, 0); // 0 = inherit mcp_max_sessions
        assert_eq!(b.session_cap(16), 16);
        assert_eq!(cfg.mcp[1].session_cap(16), 3);
        assert_eq!(b.idle_timeout_s, 600);
        assert_eq!(b.call_timeout_s, 120);
        assert_eq!(b.start_timeout_s, 20);
        assert!(b.env.is_empty());
        let f = &cfg.mcp[1];
        assert_eq!(f.env.get("ROOT").map(String::as_str), Some("/workspace"));
        assert!(!f.per_agent);
        assert_eq!(f.max_sessions, 3);
        assert_eq!(f.idle_timeout_s, 60);
        assert_eq!(f.call_timeout_s, 30);
        assert_eq!(f.start_timeout_s, 5);
        assert!(f.include.is_none());
        // omitted `roles` = ["any"]
        assert_eq!(f.roles, vec!["any".to_string()]);
        assert!(matches!(f.role(), Roles::Any));
        assert!(matches!(b.role(), Roles::Subagent));
    }

    #[test]
    fn mcp_roles_map_and_unknown_falls_back_to_any() {
        let mk = |roles: &[&str]| McpServerCfg {
            roles: roles.iter().map(|r| r.to_string()).collect(),
            ..Default::default()
        };
        assert!(matches!(mk(&["any"]).role(), Roles::Any));
        assert!(matches!(mk(&["orchestrator"]).role(), Roles::Orchestrator));
        assert!(matches!(mk(&["subagent"]).role(), Roles::Subagent));
        assert!(matches!(
            mk(&["SubAgents", "orchestrator"]).role(),
            Roles::Orchestrator
        ));
        assert!(matches!(mk(&["bogus"]).role(), Roles::Any));
        assert!(matches!(mk(&[]).role(), Roles::Any));
    }

    #[test]
    fn mcp_to_runtime_carries_everything() {
        let c = McpServerCfg {
            name: "browser".into(),
            command: "npx".into(),
            args: vec!["-y".into()],
            env: HashMap::from([("A".to_string(), "1".to_string())]),
            roles: vec!["subagent".into()],
            call_timeout_s: 7,
            start_timeout_s: 8,
            idle_timeout_s: 9,
            include: Some(vec!["x".into()]),
            ..Default::default()
        };
        let s = c.to_runtime_capped(32);
        assert_eq!(s.name, "browser");
        assert_eq!(s.command, "npx");
        assert_eq!(s.args, vec!["-y".to_string()]);
        assert_eq!(s.env.get("A").map(String::as_str), Some("1"));
        assert!(matches!(s.roles, Roles::Subagent));
        assert!(s.per_agent);
        assert_eq!(s.max_sessions, 32);
        assert_eq!(
            (s.call_timeout_s, s.start_timeout_s, s.idle_timeout_s),
            (7, 8, 9)
        );
    }
}
