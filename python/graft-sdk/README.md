# graft-sdk

Pure-Python SDK for Graft plugins (package `graft`). It has no runtime dependencies: plugins
declare nodes with `@graft.node`, register opaque value classes with `@graft.opaque`, and
`python -m graft build-manifest <plugin dir>` writes the static `graft-plugin.json` the app reads
without starting Python (`python -m graft check <plugin dir>` verifies it). The worker process that runs
nodes is the separate `graft-worker` package. Contract: `docs/contracts/python-sdk.md`.

`examples/sdk_demo.py` walks the opaque registry and the manifest checks on a throwaway plugin.
