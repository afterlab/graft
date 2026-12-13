# Building

Graft is a Cargo workspace (the app, engine and CLI in Rust) plus Python packages under `python/` (the node
SDK, the worker and the built-in node packs). The Rust toolchain is pinned in `rust-toolchain.toml`; rustup
installs it on the first build.

## Linux

```sh
cargo build --release -p graft
```

`target/release/graft` is the app and the command line in one binary. It looks for the built-in node packs
(`python/plugins`) and the Python runtime projects (`python/`) in the checkout it was built from, so run it
from there or keep the checkout in place. For development:

```sh
cargo build --workspace
cargo run -p graft
```

Python is not built here: Graft builds its Python environments itself, with uv, when it first needs them
([Getting started](getting-started.md#first-run)).

## Development checks

```sh
cargo xtask schema
cargo xtask check-graph examples/sdxl-basic.graft
cargo xtask check-manifest python/plugins/graft-core-nodes/graft-plugin.json
cargo xtask check-tokens
uv lock --check --offline --project python/plugins/graft-core-nodes
```

- `schema` regenerates `protocol/*.schema.json` and the worker's protocol module from the Rust types; commit
  the result with the change that caused it.
- `check-graph` parses workflows with the engine's document types; `check-manifest` does the same for plugin
  manifests.
- `check-tokens` checks that no colour or size is written outside the design-token crate (`graft-tokens`).
- The plugin manifests (`graft-plugin.json`) are generated from the Python declarations and committed;
  `graft plugin reload` rebuilds the ones whose code changed ([Plugins](plugins.md#the-manifest)).

## Windows

`graft.exe` is cross-compiled from Linux for `x86_64-pc-windows-msvc` with
[cargo-xwin](https://github.com/rust-cross/cargo-xwin). It downloads the Microsoft CRT and Windows SDK on first
use; set `XWIN_ACCEPT_LICENSE=1` once you have accepted their licence. The C runtime is linked statically
(`.cargo/config.toml`), so the exe needs no redistributable.

Release builds embed GPUI's Direct3D 11 shaders as DXBC objects. On Windows the `gpui-pre-d3d11` build script
compiles them with `fxc.exe`; elsewhere it copies them from `GPUI_SHADERS_DIR`. vkd3d's `vkd3d-compiler`
(2.1 or newer) produces them from the crate's `src/shaders.hlsl` with the same entry points and profiles fxc
uses. From the checkout:

```sh
rustup target add x86_64-pc-windows-msvc
cargo install --locked cargo-xwin
cargo fetch
HLSL=$(ls -d ~/.cargo/registry/src/*/gpui-pre-d3d11-$(awk '/^name = "gpui-pre-d3d11"/ {getline; gsub(/[^0-9.]/, ""); print}' Cargo.lock)/src/shaders.hlsl)
mkdir -p shaders
for m in quad opaque_quad shadow path_tile underline monochrome_sprite subpixel_sprite polychrome_sprite; do
  vkd3d-compiler -x hlsl -b dxbc-tpf -p vs_4_1 -e "${m}_vertex"   -o "shaders/${m}_vs.cso" "$HLSL"
  vkd3d-compiler -x hlsl -b dxbc-tpf -p ps_4_1 -e "${m}_fragment" -o "shaders/${m}_ps.cso" "$HLSL"
done
GPUI_SHADERS_DIR=$PWD/shaders cargo xwin build --release --target x86_64-pc-windows-msvc -p graft
```

The exe is `target/x86_64-pc-windows-msvc/release/graft.exe`. Like the Linux binary it needs the `python/`
folder of the checkout next to it (`python/` beside `graft.exe`); on Windows the data folder is
`%LOCALAPPDATA%\graft\data` and the config file `%APPDATA%\graft\config\config.toml`.

Notes:

- Recompile the shaders whenever the `gpui-pre-d3d11` version in `Cargo.lock` changes. Without
  `GPUI_SHADERS_DIR`, debug builds (`cargo xwin check`) use empty placeholders: they compile and link, but the
  window cannot draw.
- For a build you hand out, keep local paths out of panic messages:
  `RUSTFLAGS="-C target-feature=+crt-static --remap-path-prefix=$HOME=/build"` (`RUSTFLAGS` replaces the
  rustflags in `.cargo/config.toml`, so the static runtime flag is repeated), plus
  `CFLAGS="/clang:-ffile-prefix-map=$HOME=/build"` for bundled C code.
- Under Wine the command line works for a quick check (`wine graft.exe --version`), but the window does not
  open: Wine's DirectWrite lacks calls GPUI's Windows text system needs. Check the window on Windows.
