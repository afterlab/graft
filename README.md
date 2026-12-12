# Afterlab Graft

Afterlab Graft is a native desktop app for local generative media: a node-graph workflow tool with a Rust core and
editor (GPUI via gpui-kit) and model execution in app-managed Python workers. Drivable by AI agents
through MCP.

- Requirements: [docs/REQUIREMENTS.md](docs/REQUIREMENTS.md)
- Build plan: [docs/PLAN.md](docs/PLAN.md)
- Contracts: [docs/contracts/](docs/contracts/README.md)
- Writing plugins: [docs/plugins.md](docs/plugins.md) (examples in [examples/plugins/](examples/plugins/)); porting a model:
  [docs/porting-a-model.md](docs/porting-a-model.md)

## Building

```
cargo build --workspace          # Rust toolchain pinned in rust-toolchain.toml
cargo run -p graft              # opens the app window
cargo xtask schema               # regenerate protocol/*.schema.json
uv lock --project python/plugins/graft-core
```

Crates and Python packages are named `graft-*`; packages are published as `afterlab-graft` (repository `afterlab/graft`). Graphs, PNGs, bundles and `LEAXER_*` variables from before the rename still open and work.

Local configuration (model folders, outputs) goes in the gitignored `.graft-dev/config.toml` or the
`GRAFT_MODEL_DIRS` / `GRAFT_DATA_DIR` / `GRAFT_OUTPUT_DIR` environment variables.
