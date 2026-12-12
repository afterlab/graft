# graft-diag

Built-in diagnostic plugin (`graft.diag`). Every node runs on the CPU and needs nothing but the SDK
and numpy (the noise node also needs torch). They exist to exercise the worker: cancel, crash, hang,
stray prints from Python and C, progress and previews, resident values, a fake model load.

Run one with the fake host: `python -m graft_worker.run_node python/graft-worker/plugins/graft-diag Sleep --inputs inputs.json --out out/`.
