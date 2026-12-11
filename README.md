# Leaxer

A native desktop app for local generative media: a node-graph workflow tool with a Rust core and
editor (GPUI via gpui-kit) and model execution in app-managed Python workers. Drivable by AI agents
through MCP.

- Requirements: [docs/REQUIREMENTS.md](docs/REQUIREMENTS.md)
- Build plan: [docs/PLAN.md](docs/PLAN.md)
- Contracts: [docs/contracts/](docs/contracts/README.md)

## Building

```
cargo build --workspace          # Rust toolchain pinned in rust-toolchain.toml
cargo run -p leaxer              # opens the app window
cargo xtask schema               # regenerate protocol/*.schema.json
uv lock --project python/plugins/leaxer-core
```

Local configuration (model folders, outputs) goes in the gitignored `.leaxer-dev/config.toml` or the
`LEAXER_MODEL_DIRS` / `LEAXER_DATA_DIR` / `LEAXER_OUTPUT_DIR` environment variables.
