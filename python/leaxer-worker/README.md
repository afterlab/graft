# leaxer-worker

The worker process the app launches per Python environment:
`<env>/bin/python -I -X utf8 -m leaxer_worker`. Length-prefixed msgpack frames on stdin (host →
worker) and on a private duplicate of the original stdout (worker → host); fd 1 is pointed at
stderr and fd 0 at the null device before anything else is imported, so stray prints from any library
land in the log and no node can swallow a frame. `_protocol.py` is generated from
`protocol/worker.schema.json`. Contract: `docs/contracts/worker-protocol.md`.

| Module | Job |
|---|---|
| `__main__`, `loop` | stream protection; reader thread + executor, hello/init/ready/execute/cancel/ping/shutdown |
| `io` | framing over the generated protocol dataclasses |
| `plugins` | import by path, manifest-hash refusal, node table |
| `executor`, `context`, `errors` | one node call, the `Context`, exception → `ErrorInfo` |
| `values`, `models` | resident value store and wire translation; model manager bookkeeping |
| `preview`, `noise`, `png`, `logs`, `system` | latent/image previews, CPU noise, PNG writer, log frames, machine facts |
| `fakehost`, `run_node` | a fake host (real worker as a child process) and the `run_node` CLI |

`plugins/leaxer-diag` holds the diagnostic nodes (`leaxer.diag`); `examples/protocol_probe.py` feeds the
worker malformed and out-of-order frames.
