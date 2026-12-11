# leaxer-sdk

Pure-Python SDK for Leaxer plugins (package `leaxer`). It has no runtime dependencies: plugins
declare nodes with `@leaxer.node`, register opaque value classes with `@leaxer.opaque`, and
`python -m leaxer build-manifest <plugin dir>` writes the static `leaxer-plugin.json` the app reads
without starting Python (`python -m leaxer check <plugin dir>` verifies it). The worker process that runs
nodes is the separate `leaxer-worker` package. Contract: `docs/contracts/python-sdk.md`.

`examples/sdk_demo.py` walks the opaque registry and the manifest checks on a throwaway plugin.
