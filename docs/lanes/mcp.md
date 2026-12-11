# Lane mcp — notes

Owned by the mcp lane (see [PLAN.md](../PLAN.md) §3). Each package agent appends one section:
package id, what was built, evidence paths under `$LEAXER_EVIDENCE_DIR/<package>/`, deviations from
the contracts, the inbox requests it handled or rejected (and why), open items. Requests to other lanes
are not written here: they go to the owning lane's inbox, `$LEAXER_INBOX/<owning lane>.md`.

## M1 — App IPC (`leaxer-ipc`)

**Built.**
- `endpoint`: endpoint names (Linux runtime dir, `<data>/run` otherwise or when `LEAXER_DATA_DIR` is set, Windows pipe name), private directories (0700), token / info / lock / recovery paths.
- `token`: 32 random bytes (hex) in a 0600 file, constant-time compare. `lock`: `<data>/engine.lock` (std file lock) plus `engine.info` naming the holder.
- `messages`: `ClientMsg` / `ServerMsg` / `ApiCall` and `call_engine` (one dispatch for every `EngineApi` method).
- `IpcServer` (`serve`, `serve_with(ServeOptions)`, `handed_over`, `shutdown`): token-checked hello (4 KiB, 5 s), concurrent requests, event stream, handover.
- `IpcEngine` (`connect`, `connect_with_token`): all of `EngineApi`; cancel-safe calls; `subscribe`; reconnects after a handover or a lost connection (re-reading the token, 30 s window).
- `handover::request` (GUI side) and the server side: refuse new runs, wait for jobs, write recovery copies and `handover.json`, tell clients, release the lock.
- `stub::StubEngine`: in-memory engine (documents, edits with revision check, selection, simulated runs with progress and a PNG output, approvals denied when headless). M2 can use it for its scripted sessions.
- Example `crates/leaxer-ipc/examples/ipc_demo.rs` (serve / attach / badtoken / run / watch / takeover as separate processes).
- Contract `mcp-cli.md` §1 extended with the implementation notes and handover mechanics.

**Evidence** (`$LEAXER_EVIDENCE_DIR/M1/`):
- `ipc-transcript.txt`: (1) app engine in one process, `attach` in a second: list, edit with a stale base refused, selection, run with 10 progress events and job_finished, outputs, approval; endpoint/token permissions (0700 dir, 0600 socket and token); wrong token refused (`PermissionDenied`); second engine on the same data dir refused naming the holder. (2) Handover: headless engine with an attached agent session; the app starts, takes over, the session's next calls reach the app engine (an in-flight call at that instant fails with `io`).
- `ipc-handover-running-job.txt`: handover requested while a job runs: a new `run` is denied with the explanation, the handover took about 1.5 s (job finished first), then the app serves.

**Deviations / notes.**
- `IpcServer::serve` keeps its skeleton signature (an app engine); `serve_with(ServeOptions)` adds headless mode and handover. `ApiCall`, `ClientMsg`, `ServerMsg` unchanged. Added `IpcEngine::headless`.
- Windows pipe name hashes domain and user name instead of the SID (no SID API without new unsafe code); the DACL is owner-rights only. The Windows code paths were not compiled or run here (no Windows target installed).
- Clippy `result_large_err` / `large_enum_variant` are allowed crate-wide: they come from `CoreError` and `ApiCall` payloads owned by the core contract.
- `Cargo.lock` changed only by the new dependencies of this crate (`png`, `rand`, `sha2`, `tracing`, `async-channel`, `leaxer-engine`).

**Inbox.** No requests were addressed to the mcp lane.

**Open items.**
- Switching a headless process from its `LocalEngine` to `IpcEngine` once `handed_over()` resolves (so the MCP session continues) is wiring for M3 (`crates/leaxer`) and M2's session object; the primitives are here.
- Named-pipe squatting by another process of the same user cannot be detected on Windows (the token would be sent to it); same-user processes are trusted by the design. Windows paths need a run on Windows.
