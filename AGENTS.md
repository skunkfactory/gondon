# Agent instructions (skunkfactory/gondon)

This is skunkfactory's fork of cappuch/gondon, the Rust multi-agent runtime that runs every
skunkfactory swarm. Read README.md for the architecture before changing anything.

## Rules
- `./scripts/test` (cargo fmt --check + cargo test) must pass before a change is done.
  Run it yourself and keep fixing until it exits 0.
- Add tests for new behaviour (see src/tests.rs and the #[cfg(test)] modules). Never weaken a test.
- Keep upstream style: small focused modules, no new heavy dependencies without need.
- Keep changes mergeable upstream where possible (feature-gated or config-driven, off by default).
- Never git commit or push; the factory ships.
