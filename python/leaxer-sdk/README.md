# leaxer-sdk

Pure-Python SDK for Leaxer plugins (package `leaxer`). It has no runtime dependencies: plugins
declare nodes with `@leaxer.node`, and `python -m leaxer build-manifest <plugin dir>` writes the
static `leaxer-plugin.json` the app reads without starting Python. The worker process that runs
nodes is the separate `leaxer-worker` package. Contract: `docs/contracts/python-sdk.md`.
