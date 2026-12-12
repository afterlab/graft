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

### Building for Windows from Linux

`graft.exe` cross-compiles for `x86_64-pc-windows-msvc` with [cargo-xwin](https://github.com/rust-cross/cargo-xwin)
(it downloads the Microsoft CRT and Windows SDK on first use; set `XWIN_ACCEPT_LICENSE=1` once you have accepted
their licence). The C runtime is linked statically (`.cargo/config.toml`), so the exe needs no redistributable.

Release builds embed GPUI's Direct3D 11 shaders as DXBC objects. On Windows the `gpui-pre-d3d11` build script
compiles them with `fxc.exe`; elsewhere it copies them from `GPUI_SHADERS_DIR`, which must hold the 16 files
`<module>_vs.cso` and `<module>_ps.cso` for the modules `quad`, `opaque_quad`, `shadow`, `path_tile`,
`underline`, `monochrome_sprite`, `subpixel_sprite` and `polychrome_sprite`. vkd3d's `vkd3d-compiler` (2.1 or
newer) produces them from the crate's `src/shaders.hlsl` with the same entry points and profiles fxc uses:

```
HLSL=$(ls -d ~/.cargo/registry/src/*/gpui-pre-d3d11-<version>/src/shaders.hlsl)
mkdir -p shaders
for m in quad opaque_quad shadow path_tile underline monochrome_sprite subpixel_sprite polychrome_sprite; do
  vkd3d-compiler -x hlsl -b dxbc-tpf -p vs_4_1 -e "${m}_vertex"   -o "shaders/${m}_vs.cso" "$HLSL"
  vkd3d-compiler -x hlsl -b dxbc-tpf -p ps_4_1 -e "${m}_fragment" -o "shaders/${m}_ps.cso" "$HLSL"
done
GPUI_SHADERS_DIR=$PWD/shaders cargo xwin build --release --target x86_64-pc-windows-msvc -p graft
```

For a build you hand out, keep local paths out of panic messages, e.g.
`RUSTFLAGS="-C target-feature=+crt-static --remap-path-prefix=$HOME=/build"` (`RUSTFLAGS` replaces the rustflags in
`.cargo/config.toml`, so the static runtime flag is repeated), plus `CFLAGS="/clang:-ffile-prefix-map=$HOME=/build"` for
bundled C code (cargo-xwin appends it to its clang-cl flags).

Each object starts with `DXBC` and carries the container checksum; `vkd3d-compiler -x dxbc-tpf -b d3d-asm <file>`
reads it back and rejects a bad checksum. Recompile the shaders whenever the `gpui-pre-d3d11` version in
`Cargo.lock` changes. Without `GPUI_SHADERS_DIR`, debug builds (`cargo xwin check`) use empty placeholders: they
compile and link, but the window cannot draw. Under Wine (11.x) the command line works for a quick check
(`wine graft.exe --version`, or a headless `graft run` of a graph made only of built-in Rust nodes), but the window
does not open: Wine's DirectWrite lacks font-set calls GPUI's Windows text system needs. Check the window on Windows.
