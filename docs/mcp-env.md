# MCP work — build, test & environment baseline

Established by the `baseline-hygiene` workstream against `HEAD = 70d5cc0`.
This file records how to build/run/verify, the state of the tree, and the verdict on the one
pre-existing test failure. Nothing here concerns MCP itself (see `docs/mcp.md`).

## Toolchain

`cargo` on PATH is a rustup proxy and `HOME` is `/workspace`, so rustup cannot find its toolchain
("rustup could not choose a version of cargo to run"). **Every shell must export `RUSTUP_HOME`**:

```sh
export RUSTUP_HOME=/home/ubuntu/.rustup
cargo --version          # cargo 1.100.1 (3acc79c0c 2026-11-05)
rustfmt --version        # rustfmt 1.11.0-stable (20ddd01716 2026-11-25)
```

Crate edition is **2024** (`Cargo.toml`); this matters when reasoning about rustfmt output
(e.g. `let ... else` chains are legal).

## Running the checks

```sh
export RUSTUP_HOME=/home/ubuntu/.rustup; cd /workspace && ./scripts/test
```

`scripts/test` is exactly `cargo fmt --check && cargo test --locked --quiet "$@"`, the same thing
CI runs. It needs the `RUSTUP_HOME` export; prefix it as shown. Individual test:

```sh
export RUSTUP_HOME=/home/ubuntu/.rustup; cd /workspace && cargo test --locked <name>
```

## Baseline state

### `cargo fmt --check` — PASSES

Only two files carry formatting changes, both pre-existing on HEAD:

| file | rustfmt hunks |
|---|---|
| `src/api.rs:247` | `let Ok(rd) = … else { continue };` → block form |
| `src/api.rs:260` | `let Ok(rel) = … else { continue };` → block form |
| `src/api.rs:308` | `let text = if binary {…} else {…};` → block form |
| `src/model/scripted.rs:4-6` | `use super::{…};` import list wrapped across lines |

Verified to be **pure rustfmt output**: taking each file from `HEAD` and running `rustfmt --edition 2024`
on it reproduces the current working-tree copy byte-for-byte (the `src/api.rs` diff shown by
`git diff` is exactly rustfmt's output; `src/model/scripted.rs` matches too). No other file was touched.

### Test suite — 27 pass, 1 fail (pre-existing)

```
tests::timeout_kills_descendants_that_left_the_process_group ... FAILED
test result: FAILED. 27 passed; 1 failed; 0 ignored
```
See "Pre-existing failure" below. Everything else (including `shell_runs_in_workspace_and_timeout_kills`,
which exercises the same timeout path) passes.

### Working tree hygiene

`.gitignore` now also ignores build/run dirs that commands create inside `/workspace`, so `git status`
stays clean:

```
target/
gondon-data/
.cargo/     # created by cargo
.npm/       # npm cache (npm config get cache → /workspace/.npm)
.cache/     # fontconfig cache created when Chromium runs
.config/    # chrome-for-testing profile/crash dir created when Chromium runs
```

`git status --porcelain` after the baseline work shows only ` M .gitignore`, ` M src/api.rs`,
` M src/model/scripted.rs` and untracked `NOTES-ORCHESTRATOR.md`, `docs/` — i.e. no noise from
builds, npm or the browser.

## Pre-existing failure: `tests::timeout_kills_descendants_that_left_the_process_group`

**Verdict: the timeout/kill logic is correct; the test's liveness assertion is unreliable in this
container because PID 1 never reaps orphaned children. It is an environment limitation, not a bug in
`src/tools/shell.rs`. The test was left untouched.**

### What the test does (`src/tests.rs:827-852`)

Runs (via the `shell` tool, `timeout_s: 2`):

```sh
perl -e 'setpgrp(0,0); open(F,">escapee.pid"); print F $$; close F; sleep 300' & wait
```

i.e. perl moves itself into a **new process group** (escaping a process-group kill), writes its PID to
`escapee.pid`, then sleeps. After the agent completes, the test waits 200 ms and asserts the process is
dead using:

```rust
let alive = unsafe { libc::kill(pid, 0) } == 0;
```

### What actually happens

`kill_tree` (`src/tools/shell.rs:208-244`) does the right thing: it walks the sysinfo process tree,
`SIGSTOP`s every member, `SIGKILL`s the original process group, then `SIGKILL`s every pid in the tree —
so the escaped child is reached by PID as well.

Instrumented reproduction of the exact test (sampling `/proc/<pid>/status` while the test ran):

```
escapee=6236 ppid=6235  state_before=State: S (sleeping)
t=+100ms state=S ppid=6235 kill0=ALIVE
t=+200ms state=S ppid=6235 kill0=ALIVE
t=+300ms state=S ppid=6235 kill0=ALIVE
t=+400ms state=Z (zombie) ppid=1 kill0=ALIVE   <- SIGKILL landed, process is a zombie now
t=+500ms state=Z (zombie) ppid=1 kill0=ALIVE
t=+600ms state=Z (zombie) ppid=1 kill0=ALIVE
process 6236 escaped the timeout kill
```

The process **is** killed (transition to `Z` at ~+400 ms, reparented to PPID 1). It is never *reaped*,
so it stays a zombie. `kill(pid, 0)` returns **0** for a zombie — it only reports "no such process"
once the zombie has been reaped — so `alive` is `true` and the assertion fires.

Why it is never reaped: PID 1 in this container is not a real init/reaper:

```
$ ps -o pid,ppid,stat,cmd -p 1
  1  0  Ssl  gondon serve --config /gondon/gondon.toml --bind 0.0.0.0:7777
$ ps -eo stat | grep -c Z     # zombies accumulating in the container
11
```

On a normal host with systemd/`tini` as PID 1, the orphan is reaped within milliseconds and
`kill(pid, 0)` correctly returns `ESRCH`. Here nothing reaps, so the zombie lingers (forever), and the
test fails deterministically.

Control experiments confirming the tool is fine and the environment is the difference:

- `perl -e 'setpgrp(0,0)…'` works correctly here (`setpgrp` succeeds, `pgid` changes) — so it is **not**
  a missing-perl / missing-`setsid` problem. (`/usr/bin/perl` v5.38.2 and `/usr/bin/setsid` both present.)
- Killing the escaped child with the same stop→kill sequence by hand: `kill -0` reports ALIVE while
  `/proc/<pid>/status` says `State: Z (zombie)`, PPID 1. Confirms the assertion, not the kill, is wrong.

### If this is ever worth fixing (out of scope for this workstream, do not do it now)

The correct liveness check for a child we spawned is to wait/reap it, or to treat `Z` (and pid reuse) as
dead — e.g. read `State` from `/proc/<pid>/status` (or use `waitid(WNOWAIT)`) instead of relying on
`kill(pid, 0)`. Alternatively run the test suite under a reaping init (`tini`, `docker --init`). None of
this is a change to production behaviour; the production kill path is verified correct.

## Playwright MCP / Chromium

- `@playwright/mcp@0.0.88` is on the `npx` path; `npx -y @playwright/mcp --version` → `Version 0.0.88`.
  Server `initialize` reports `serverInfo: {name: "Playwright", version: "1.67.0-alpha-2026-12-17"}`,
  negotiated `protocolVersion: 2025-06-18`.
- Browsers live in `/ms-playwright` (`chromium-1259`, `chromium_headless_shell-1259`, `ffmpeg-1013`).
  **`PLAYWRIGHT_BROWSERS_PATH` is unset**, so set it (only if unset) when spawning the server:
  `PLAYWRIGHT_BROWSERS_PATH=/ms-playwright`.

Invocation that works:

```sh
npx -y @playwright/mcp --headless --isolated --browser chromium --no-sandbox \
    --image-responses omit --output-dir /tmp/playwright-mcp
# with PLAYWRIGHT_BROWSERS_PATH=/ms-playwright in the environment
```

Stable facts for any client (schemas must still come from `tools/list`, never hard-code them):

- Transport is newline-delimited JSON-RPC 2.0 over stdio.
- `browser_navigate` returns the URL plus a link to a snapshot **file**, not the tree.
- `browser_snapshot` returns the accessibility tree inline as YAML, e.g. `- button "Click Me" [ref=e2]`.
- `browser_click` args are `{"element": "<human description>", "target": "<ref>"}` — the ref field is
  named **`target`**, not `ref`.
- Running Chromium creates `/workspace/.cache` and `/workspace/.config` (now git-ignored).

### Probe result

`/tmp/pw-probe.mjs` (no deps; raw JSON-RPC) drives a full session. Transcript: **`/tmp/pw-probe.log`**.

Sequence: `initialize` → `notifications/initialized` → `tools/list` (25 tools) → `browser_navigate` to a
`data:text/html,…` page with a button → `browser_snapshot` → `browser_click` → `browser_snapshot`.

```
<<< browser_snapshot #1:
- generic [active] [ref=e1]:
  - button "Click Me" [ref=e2]
  - generic [ref=e3]: INITIAL-TEXT
    -> click target = e2
<<< browser_click: await page.getByRole('button', { name: 'Click Me' }).click();
<<< browser_snapshot #2:
- generic [ref=e1]:
  - button "Click Me" [active] [ref=e2]
  - generic [ref=e3]: CLICKED-OK

=== VERDICT: click changed page text: true
```

So: navigate works, snapshot returns the tree, click by `{element,target}` works, and the second
snapshot shows the text changed from `INITIAL-TEXT` to `CLICKED-OK`. Chromium runs headless in this
container with `--no-sandbox`.

## Files this workstream changed

- `.gitignore` — added `.cargo/`, `.npm/`, `.cache/`, `.config/`.
- `src/api.rs`, `src/model/scripted.rs` — pre-existing `cargo fmt` output only (see table above).
- `docs/mcp-env.md` — this file.

No source, test, config or `README` file was otherwise modified; `src/mcp.rs`, `src/config.rs`,
`src/tools/*`, `src/runtime.rs`, `src/prompts.rs`, `tests/` were not touched.
