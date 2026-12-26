// Shell execution: workspace-confined cwd, scrubbed env, OS sandbox when available, timeout/cancel kill the process tree.

use super::{FnTool, ToolCtx, ToolOut, tool};
use crate::agent::perm;
use parking_lot::Mutex;
use serde_json::{Value, json};
use std::path::Path;
use std::process::Stdio;
use std::sync::Arc;
use std::time::{Duration, Instant};
use tokio::io::{AsyncRead, AsyncReadExt};
use tokio::process::Command;

pub fn tools() -> Vec<FnTool> {
    let mut t = tool(
        "shell",
        "Run a shell command in the workspace: `sh -c` on macOS/Linux; on Windows Git-for-Windows `sh` if installed, else PowerShell (the `shell` field of the result says which). Returns exit code, stdout, stderr, duration. When sandboxed (the `sandbox` field), writes outside the workspace are blocked; on macOS/Linux network is also blocked by default. Use the workspace (or $TMPDIR/%TEMP%) for scratch files.",
        json!({"type":"object","properties":{"command":{"type":"string"},"cwd":{"type":"string","description":"workspace-relative"},"timeout_s":{"type":"integer"}},"required":["command"]}),
        perm::SHELL,
        false,
        |c, a| Box::pin(shell(c, a)),
    );
    // The handler enforces the configured timeout and kills the process group itself.
    t.timeout = Duration::from_secs(3700);
    vec![t]
}

const CAP: usize = 64 * 1024;

/// How long to wait for the last output once the command itself has ended.
const DRAIN: Duration = Duration::from_secs(2);

/// Collects a stream in its own task, so what has arrived can be returned while something still holds
/// the stream open. The task keeps draining to EOF: a background program must not be killed by SIGPIPE.
struct Capture {
    buf: Arc<Mutex<(Vec<u8>, usize)>>,
    task: tokio::task::JoinHandle<()>,
}

fn capture<R: AsyncRead + Unpin + Send + 'static>(mut r: R) -> Capture {
    let buf = Arc::new(Mutex::new((Vec::new(), 0)));
    let shared = buf.clone();
    let task = tokio::spawn(async move {
        let mut chunk = [0u8; 8192];
        while let Ok(n) = r.read(&mut chunk).await {
            if n == 0 {
                break;
            }
            let mut b = shared.lock();
            b.1 += n;
            let room = CAP.saturating_sub(b.0.len());
            b.0.extend_from_slice(&chunk[..n.min(room)]);
        }
    });
    Capture { buf, task }
}

impl Capture {
    /// The first `CAP` bytes, the total size, and whether the stream was still open at `deadline`.
    async fn finish(self, deadline: tokio::time::Instant) -> (Vec<u8>, usize, bool) {
        let open = tokio::time::timeout_at(deadline, self.task).await.is_err();
        let b = self.buf.lock();
        (b.0.clone(), b.1, open)
    }
}

/// Builds the command and names the sandbox applied ("sandbox-exec", "bwrap", "job+low-integrity" or "none")
/// and the shell used. Errors only when a requested sandbox cannot be set up (fail closed).
fn command(
    ws: &Path,
    cwd: &Path,
    cmd: &str,
    sandbox: bool,
    network: bool,
) -> Result<(Command, &'static str, &'static str), String> {
    #[cfg(unix)]
    {
        if sandbox && cfg!(target_os = "macos") && Path::new("/usr/bin/sandbox-exec").exists() {
            let ws = ws.display();
            let net = if network { "" } else { "(deny network*)" };
            let profile = format!(
                "(version 1)(allow default)(deny file-write*)(allow file-write* (subpath \"{ws}\") (subpath \"/private/tmp\") (subpath \"/private/var/folders\") (subpath \"/dev\")){net}"
            );
            let mut c = Command::new("/usr/bin/sandbox-exec");
            c.arg("-p")
                .arg(profile)
                .arg("/bin/sh")
                .arg("-c")
                .arg(cmd)
                .current_dir(cwd);
            return Ok((c, "sandbox-exec", "sh"));
        }
        if sandbox
            && cfg!(target_os = "linux")
            && let Some(bwrap) = which("bwrap")
        {
            let mut c = Command::new(bwrap);
            c.args([
                "--ro-bind",
                "/",
                "/",
                "--dev",
                "/dev",
                "--proc",
                "/proc",
                "--tmpfs",
                "/tmp",
                "--die-with-parent",
            ]);
            c.arg("--bind").arg(ws).arg(ws);
            if !network {
                c.arg("--unshare-net");
            }
            c.arg("--chdir").arg(cwd).args(["/bin/sh", "-c", cmd]);
            return Ok((c, "bwrap", "sh"));
        }
        let _ = (ws, network);
        let mut c = Command::new("/bin/sh");
        c.arg("-c").arg(cmd).current_dir(cwd);
        Ok((c, "none", "sh"))
    }
    #[cfg(windows)]
    {
        let _ = network; // not filterable without admin rights; see sandbox_win
        let (exe, args, shell): (std::path::PathBuf, Vec<&str>, _) = match which("sh.exe") {
            Some(sh) => (sh, vec!["-c", cmd], "sh"),
            None => {
                let ps = which("powershell.exe").unwrap_or_else(|| {
                    Path::new(
                        &std::env::var_os("SystemRoot").unwrap_or_else(|| "C:\\Windows".into()),
                    )
                    .join("System32\\WindowsPowerShell\\v1.0\\powershell.exe")
                });
                (
                    ps,
                    vec![
                        "-NoLogo",
                        "-NoProfile",
                        "-NonInteractive",
                        "-ExecutionPolicy",
                        "Bypass",
                        "-Command",
                        cmd,
                    ],
                    "powershell",
                )
            }
        };
        if !sandbox {
            let mut c = Command::new(exe);
            c.args(args).current_dir(cwd);
            return Ok((c, "none", shell));
        }
        static PREPARED: std::sync::OnceLock<Result<(), String>> = std::sync::OnceLock::new();
        PREPARED
            .get_or_init(|| crate::sandbox_win::prepare(ws).map_err(|e| e.to_string()))
            .clone()
            .map_err(|e| {
                format!("sandbox setup failed ({e}); fix it or set tools.shell_sandbox = false")
            })?;
        let me = std::env::current_exe().map_err(|e| format!("sandbox launcher: {e}"))?;
        let mut c = Command::new(me);
        c.arg(crate::sandbox_win::LAUNCHER_ARG)
            .arg(exe)
            .args(args)
            .current_dir(cwd);
        Ok((c, crate::sandbox_win::NAME, shell))
    }
}

/// Writable temp dir for commands: inside the workspace under the Windows sandbox (the only Low-labelled tree).
fn temp_dir(ws: &Path, sandbox: &str) -> std::path::PathBuf {
    if sandbox == "none" || cfg!(unix) {
        return std::env::temp_dir();
    }
    let t = ws.join(".gondon-tmp");
    let _ = std::fs::create_dir_all(&t);
    t
}

fn which(bin: &str) -> Option<std::path::PathBuf> {
    std::env::var_os("PATH").and_then(|p| {
        std::env::split_paths(&p)
            .map(|d| d.join(bin))
            .find(|f| f.is_file())
    })
}

/// Environment passed to commands: only what shells and toolchains need, with HOME pointed at the workspace.
fn scrub_env(c: &mut Command, ws: &Path, tmp: &Path, agent: u32) {
    c.env_clear();
    #[cfg(windows)]
    const KEEP: &[&str] = &[
        "PATH",
        "PATHEXT",
        "SystemRoot",
        "SystemDrive",
        "WINDIR",
        "ComSpec",
        "NUMBER_OF_PROCESSORS",
        "PROCESSOR_ARCHITECTURE",
        "ProgramFiles",
        "ProgramFiles(x86)",
        "ProgramData",
        "CommonProgramFiles",
    ];
    #[cfg(unix)]
    const KEEP: &[&str] = &["PATH"];
    for k in KEEP {
        if let Some(v) = std::env::var_os(k) {
            c.env(k, v);
        }
    }
    if std::env::var_os("PATH").is_none() {
        c.env("PATH", "/usr/local/bin:/usr/bin:/bin");
    }
    c.env("HOME", ws)
        .env("USERPROFILE", ws)
        .env("TERM", "dumb")
        .env("GONDON_AGENT", agent.to_string());
    #[cfg(unix)]
    c.env("TMPDIR", tmp).env("LANG", "C.UTF-8").process_group(0);
    #[cfg(windows)]
    c.env("TEMP", tmp)
        .env("TMP", tmp)
        .creation_flags(0x0000_0200 | 0x0800_0000); // CREATE_NEW_PROCESS_GROUP | CREATE_NO_WINDOW
}

/// Kills the command and everything it started, including descendants that moved to their own process
/// group (`timeout`, `setsid`, job control), which a process-group kill alone misses.
async fn kill_tree(pid: u32) {
    #[cfg(unix)]
    let _ = tokio::task::spawn_blocking(move || {
        let mut sys = sysinfo::System::new();
        sys.refresh_processes_specifics(
            sysinfo::ProcessesToUpdate::All,
            true,
            sysinfo::ProcessRefreshKind::nothing(),
        );
        let mut tree = vec![pid];
        let mut i = 0;
        while i < tree.len() {
            let parent = sysinfo::Pid::from_u32(tree[i]);
            tree.extend(
                sys.processes()
                    .iter()
                    .filter(|(_, p)| p.parent() == Some(parent))
                    .map(|(c, _)| c.as_u32()),
            );
            i += 1;
        }
        // Stop everything first so nothing forks replacements mid-kill, then kill.
        for p in &tree {
            unsafe { libc::kill(*p as i32, libc::SIGSTOP) };
        }
        unsafe { libc::kill(-(pid as i32), libc::SIGKILL) };
        for p in &tree {
            unsafe { libc::kill(*p as i32, libc::SIGKILL) };
        }
    })
    .await;
    #[cfg(windows)]
    let _ = Command::new("taskkill")
        .args(["/T", "/F", "/PID", &pid.to_string()])
        .output()
        .await;
}

async fn shell(c: ToolCtx, a: Value) -> ToolOut {
    let cfg = &c.rt.cfg.tools;
    let ws = c.rt.workspace.clone();
    let cwd = match super::fs::resolve(&ws, a["cwd"].as_str().unwrap_or(".")) {
        Ok(p) => p,
        Err(e) => return ToolOut::err(e),
    };
    let cmd = a["command"].as_str().unwrap_or("");
    let timeout = Duration::from_secs(
        a["timeout_s"]
            .as_u64()
            .unwrap_or(cfg.shell_timeout_s)
            .clamp(1, 3600),
    );
    let (mut command, sandbox, shell_name) =
        match command(&ws, &cwd, cmd, cfg.shell_sandbox, cfg.shell_network) {
            Ok(c) => c,
            Err(e) => return ToolOut::err(e),
        };
    scrub_env(&mut command, &ws, &temp_dir(&ws, sandbox), c.agent.id);
    command
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .kill_on_drop(true);
    let t0 = Instant::now();
    let mut child = match command.spawn() {
        Ok(ch) => ch,
        Err(e) => return ToolOut::err(format!("spawn failed: {e}")),
    };
    let pid = child.id();
    c.rt.set_activity(&c.agent, format!("shell: {}", crate::util::clip(cmd, 80)));
    let out = capture(child.stdout.take().expect("piped"));
    let err = capture(child.stderr.take().expect("piped"));
    let status = tokio::select! {
        s = child.wait() => s.ok(),
        _ = tokio::time::sleep(timeout) => None,
        _ = c.cancel.cancelled() => None,
    };
    if status.is_none() {
        if let Some(pid) = pid {
            kill_tree(pid).await;
        }
        let _ = child.wait().await;
    }
    // A program left running in the background can hold these pipes open for hours; never wait for it.
    let deadline = tokio::time::Instant::now() + DRAIN;
    let (so, so_n, so_open) = out.finish(deadline).await;
    let (se, se_n, se_open) = err.finish(deadline).await;
    let fmt = |b: Vec<u8>, n: usize| {
        let mut s = String::from_utf8_lossy(&b).into_owned();
        if n > b.len() {
            s.push_str(&format!("\n…[{} more bytes]", n - b.len()));
        }
        s
    };
    let mut v = json!({
        "exit_code": status.and_then(|s| s.code()),
        "killed": status.is_none(),
        "reason": if status.is_none() { if c.cancel.is_cancelled() { "cancelled" } else { "timeout" } } else { "" },
        "duration_ms": t0.elapsed().as_millis() as u64,
        "stdout": fmt(so, so_n),
        "stderr": fmt(se, se_n),
        "shell": shell_name,
        "sandbox": sandbox,
    });
    if so_open || se_open {
        v["note"] = json!(
            "A background program started by this command is still running and holds its output open, so later output is not shown. Redirect it (`cmd > log 2>&1 &`), read the log, and stop it when you are done."
        );
    }
    let failed = status.is_none_or(|s| !s.success());
    ToolOut {
        text: v.to_string(),
        is_error: failed,
        finish: None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The agent shell must never inherit provider credentials: `scrub_env` clears the environment
    /// and re-adds only an allow-list, so `EXA_API_KEY` (and anything like it) cannot reach a command.
    #[test]
    fn shell_env_drops_secrets() {
        let mut c = Command::new("true");
        scrub_env(&mut c, Path::new("/tmp"), Path::new("/tmp"), 7);
        let envs: Vec<(String, String)> = c
            .as_std()
            .get_envs()
            .map(|(k, v)| {
                (
                    k.to_string_lossy().into_owned(),
                    v.map(|v| v.to_string_lossy().into_owned())
                        .unwrap_or_default(),
                )
            })
            .collect();
        assert!(!envs.is_empty(), "the allow-list is applied explicitly");
        for secret in ["EXA_API_KEY", "ANTHROPIC_API_KEY", "OPENAI_API_KEY"] {
            assert!(
                !envs.iter().any(|(k, _)| k == secret),
                "{secret} leaked into the agent shell env: {envs:?}"
            );
        }
        // The allow-list is exactly what the shell needs, plus its identity marker.
        for keep in ["PATH", "HOME", "GONDON_AGENT"] {
            assert!(
                envs.iter().any(|(k, _)| k == keep),
                "{keep} missing from the shell env"
            );
        }
        assert!(
            envs.iter().all(|(k, _)| {
                matches!(
                    k.as_str(),
                    "PATH"
                        | "PATHEXT"
                        | "SystemRoot"
                        | "SystemDrive"
                        | "WINDIR"
                        | "ComSpec"
                        | "NUMBER_OF_PROCESSORS"
                        | "PROCESSOR_ARCHITECTURE"
                        | "ProgramFiles"
                        | "ProgramFiles(x86)"
                        | "ProgramData"
                        | "CommonProgramFiles"
                        | "HOME"
                        | "USERPROFILE"
                        | "TERM"
                        | "GONDON_AGENT"
                        | "TMPDIR"
                        | "LANG"
                        | "TEMP"
                        | "TMP"
                )
            }),
            "unexpected variable in the shell env: {envs:?}"
        );
    }
}
