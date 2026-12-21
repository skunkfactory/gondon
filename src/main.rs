// Gondon CLI: `serve` runs the orchestrator + web GUI; `bench` measures framework overhead with the scripted model;
// `gate` is a PIN-gated proxy for exposing a running instance publicly.

mod agent;
mod api;
mod bench;
mod config;
mod events;
mod gate;
mod goals;
mod irc;
mod mcp;
#[cfg(test)]
mod mcp_e2e;
#[cfg(test)]
mod mcp_tests;
mod memory;
mod model;
mod prompts;
mod runtime;
#[cfg(windows)]
mod sandbox_win;
mod scheduler;
mod store;
#[cfg(test)]
mod tests;
mod tools;
mod util;

use config::Config;
use std::path::PathBuf;

fn arg(args: &[String], name: &str) -> Option<String> {
    args.iter()
        .position(|a| a == name)
        .and_then(|i| args.get(i + 1))
        .cloned()
}

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| "gondon=info".into()),
        )
        .init();
    let args: Vec<String> = std::env::args().collect();
    match args.get(1).map(String::as_str) {
        Some("serve") | None => serve(&args).await,
        Some("bench") => bench::run(&args).await,
        Some("gate") => gate::run(&args).await,
        Some("example-config") => {
            print!("{}", include_str!("../gondon.example.toml"));
            Ok(())
        }
        Some(other) => {
            anyhow::bail!("unknown command {other}; use serve | bench | gate | example-config")
        }
    }
}

async fn serve(args: &[String]) -> anyhow::Result<()> {
    let path = arg(args, "--config")
        .map(PathBuf::from)
        .unwrap_or_else(|| "gondon.toml".into());
    // A missing config must not silently fall back to the scripted benchmark model: it looks like a broken LLM.
    anyhow::ensure!(
        path.exists(),
        "{} not found. Create one (`gondon example-config > gondon.toml`) or pass --config <path>",
        path.display()
    );
    let cfg = Config::load(&path)?;
    let bind = arg(args, "--bind").unwrap_or_else(|| cfg.bind.clone());
    let rt = runtime::Runtime::open(cfg, None).await?;
    rt.start();
    api::start_stats(rt.clone());
    let listener = bind_with_retry(&bind).await?;
    tracing::info!("Gondon listening on http://{bind}");
    let store = rt.store.clone();
    axum::serve(listener, api::router(rt))
        .with_graceful_shutdown(async {
            let _ = tokio::signal::ctrl_c().await;
        })
        .await?;
    store.flush();
    Ok(())
}

/// Binds, retrying briefly while the port is still held: after a restart on Windows the predecessor
/// process may still be exiting.
async fn bind_with_retry(addr: &str) -> std::io::Result<tokio::net::TcpListener> {
    let mut tries = 0;
    loop {
        match tokio::net::TcpListener::bind(addr).await {
            Err(e) if e.kind() == std::io::ErrorKind::AddrInUse && tries < 40 => {
                tries += 1;
                tokio::time::sleep(std::time::Duration::from_millis(250)).await;
            }
            r => return r,
        }
    }
}
