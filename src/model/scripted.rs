// Deterministic in-process "model" that drives agents through the real tool/messaging/memory paths.
// Used by `gondon bench` and tests to measure framework overhead without LLM cost. Not an LLM.

use super::{
    ChatRequest, ChatResponse, Delta, DeltaSink, Message, ModelError, Provider, ToolCall, Usage,
};
use async_trait::async_trait;
use serde_json::{Value, json};
use std::time::Duration;

pub struct Scripted {
    latency: Duration,
}

impl Scripted {
    pub fn new(latency_ms: u64) -> Self {
        Self {
            latency: Duration::from_millis(latency_ms),
        }
    }
}

fn call(i: usize, name: &str, args: Value) -> ToolCall {
    ToolCall {
        id: format!("s{i}"),
        name: name.into(),
        args,
    }
}

fn system_field(msgs: &[Message], key: &str) -> Option<String> {
    let Some(Message::System { text }) = msgs.first() else {
        return None;
    };
    text.lines()
        .find_map(|l| l.strip_prefix(key))
        .map(|s| s.trim().to_string())
}

fn orchestrator(msgs: &[Message]) -> ChatResponse {
    let last_user = msgs.iter().rev().find_map(|m| match m {
        Message::User { text } => Some(text.as_str()),
        _ => None,
    });
    let after_tools = matches!(msgs.last(), Some(Message::Tool { .. }));
    if after_tools {
        return ChatResponse {
            text: "Workers spawned; waiting for results.".into(),
            ..Default::default()
        };
    }
    // Mail batches can mix "bench N" with other text mentioning "bench"; take the first numeric one.
    let n = last_user.and_then(|t| {
        t.match_indices("bench ")
            .find_map(|(i, _)| t[i + 6..].split_whitespace().next()?.parse::<usize>().ok())
    });
    if let Some(n) = n {
        let agents: Vec<Value> = (0..n)
            .map(|i| json!({"name": format!("worker-{i}"), "objective": format!("Benchmark task {i}: publish a finding, consult peers, report."), "criteria": "complete_task called"}))
            .collect();
        return ChatResponse {
            tool_calls: vec![call(0, "spawn_agents", json!({"agents": agents}))],
            ..Default::default()
        };
    }
    let text = if last_user.is_some_and(|t| t.contains("[mail")) {
        "Results received from workers."
    } else {
        "Scripted orchestrator (benchmark driver). Send `bench N` to spawn N workers."
    };
    ChatResponse {
        text: text.into(),
        ..Default::default()
    }
}

fn subagent(msgs: &[Message]) -> ChatResponse {
    let me: u64 = system_field(msgs, "AGENT_ID:")
        .and_then(|s| s.parse().ok())
        .unwrap_or(0);
    let turn = msgs
        .iter()
        .filter(|m| matches!(m, Message::Assistant { .. }))
        .count();
    let calls = match turn {
        0 => vec![
            call(
                0,
                "memory_publish",
                json!({"kind": "finding", "title": format!("finding from agent {me}"), "content": format!("Agent {me} derived intermediate result r{me} = {} for its benchmark task.", me * 7 % 13), "tags": ["bench"]}),
            ),
            call(
                1,
                "memory_search",
                json!({"query": "intermediate result benchmark", "limit": 5}),
            ),
            call(2, "list_agents", json!({"limit": 4})),
        ],
        1 => {
            let peer = msgs.iter().rev().find_map(|m| match m {
                Message::Tool { name, text, .. } if name == "list_agents" => {
                    serde_json::from_str::<Value>(text).ok()
                }
                _ => None,
            });
            let peer = peer
                .and_then(|v| v["items"].as_array().cloned())
                .and_then(|items| {
                    items
                        .iter()
                        .filter_map(|a| a["id"].as_u64())
                        .find(|&id| id != me && id != 0)
                });
            let mut c = vec![call(
                0,
                "report_progress",
                json!({"progress": 0.5, "note": "published finding"}),
            )];
            if let Some(p) = peer {
                c.push(call(1, "send_message", json!({"to": p.to_string(), "text": format!("agent {me}: found anything relevant?")})));
            }
            c
        }
        _ => vec![call(
            0,
            "complete_task",
            json!({"summary": format!("agent {me} done"), "result": {"value": me * 7 % 13}}),
        )],
    };
    ChatResponse {
        tool_calls: calls,
        ..Default::default()
    }
}

#[async_trait]
impl Provider for Scripted {
    async fn chat(
        &self,
        req: &ChatRequest<'_>,
        on_delta: DeltaSink<'_>,
    ) -> Result<ChatResponse, ModelError> {
        if !self.latency.is_zero() {
            tokio::time::sleep(self.latency).await;
        }
        let role = system_field(req.messages, "ROLE:");
        let mut r = if role.as_deref() == Some("orchestrator") {
            orchestrator(req.messages)
        } else {
            subagent(req.messages)
        };
        if !r.text.is_empty() {
            on_delta(Delta::Text(&r.text));
        }
        r.usage = Usage {
            input_tokens: req.messages.iter().map(|m| m.est_tokens() as u64).sum(),
            output_tokens: 16 + r.text.len() as u64 / 4,
            cost_usd: 0.0,
        };
        Ok(r)
    }
}
