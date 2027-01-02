# Building

Graft is a Cargo workspace (the app, engine and CLI in Rust) plus Python packages under `python/` (the node
SDK, the worker and the built-in node packs). The Rust toolchain is pinned in `rust-toolchain.toml`; rustup
installs it on the first build.

## Linux

```sh
cargo build --release -p graft
```

`target/release/graft` is the app and the command line in one binary. It looks for the built-in node packs
(`python/plugins`) and the Python runtime projects (`python/`) beside itself first, as an installed copy has
them ([Packages](#packages)), then in the checkout it was built from, so a source build runs from anywhere as
long as the checkout stays in place. For development:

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

## What runs on a push

GitHub Actions runs the tests on Linux and Windows for every push to a branch and every pull request:

| Workflow | What it does |
|---|---|
| `release.yml` | every Rust test on both systems; on a tag, `t/*` and a pull request also the packages ([Releases](#releases)) |
| `checks.yml` | the Python tests, `graft check` on every pack, the generated files and the freeze check |
| `caches.yml` | on `main` only: builds the dependencies, which every branch then reads |

- **Flags.** The tests are built without debug information and with Graft's own crates unoptimised (`.github/actions/rust`). To get
  the same build, set `CARGO_PROFILE_DEV_DEBUG=0` and `CARGO_PROFILE_DEV_OPT_LEVEL=0`, and ask for the whole workspace:
  `cargo test --workspace --tests`. With `-p` Cargo chooses other features for some dependencies and builds them once more.
- **Python in shares.** `python tools/run_python_tests.py` runs every test. CI gives each job a share (`--shard 1/2`) and runs four
  processes at a time (`--processes 4`); a job after them fails when a test file was run by none of them. A new test file needs no entry
  anywhere. One that takes more than ten seconds belongs in the table `SECONDS` of that tool, so that the shares stay even.
- **Caches.** A branch reads the cache of `main` and writes one of its own only while `main` has none. The first run after a change of
  `Cargo.lock` builds what changed.
- **Only guides and pictures changed.** Then the tests are skipped and the links are checked (`tools/ci_changes.py`). The changes since
  the last commit that passed count, not those of the last push. The contracts, `docs/nodes.md` and the changelog are read by tests and
  are not skipped; tags, `main` and `t/*` always run everything.

## When the freeze check fails

Since 0.1.0 a plugin, a workflow, a script or an agent made for one 0.1.x works with every later one
([the promise](contracts/README.md#compatibility-in-01x)). Three checks run on every push: `python tools/freeze.py check` (names, types
and defaults, against the [snapshots](../python/graft-worker/tests/compat/snapshots/README.md)), `test_compat.py` (plugins built with
earlier releases) and `alpha_workflows.rs` (workflows of the alphas). The report names what broke, whom it breaks and what to do:

```
BROKEN graft.core/Sampler@1 input steps: the default changed from 28 to 30
    breaks: workflows saved by an earlier 0.1 release
    instead: put it back, or raise the node to its next major version with a migration that keeps what old workflows mean: add_input writes the old default
```

Adding is always fine. For anything else:

| You want to | Do this |
|---|---|
| rename a node, an input, an output or a choice | keep the old name as an alias (`was`, `choices_were`; `aliases` in a Rust node) and raise the minor version |
| change a default, a type or a limit, or drop an input or a choice | raise the major version and add a migration that writes what the old one meant ([versioning](contracts/plugin-manifest.md#5-versioning-aliases-and-migrations)) |
| retire a node | set `deprecated`; it goes on running and search no longer offers it |
| rename or replace a function of the SDK or the toolkit | add the new one; the old one calls it and `graft.deprecated(old, new)` says so once |
| change a provisional name (a module's `PROVISIONAL`) | do it, say it in the changelog, and run `python tools/freeze.py update`: the check says what changed and fails only on `main` and on a tag |
| promise a provisional name | move it from `PROVISIONAL` to `__all__`; the other way round is a break |
| add an argument | give it a default that does what the function did before, and put it last or behind a `*` |
| rename a subcommand or a flag | keep the old spelling as an alias in clap |
| change an MCP tool | add an optional argument, or a new tool |
| change what `--json` or an MCP tool answers | add a field, an event or an output; what is there stays, also whether it can be missing |
| change an architecture, a model rule or a declared download | add another beside it; parent, latent and what a rule recognises stay |
| rename a key of `[tool.graft]` | read both; say in `python -m graft check` which one is better |
| change a workflow or manifest field | add an optional field next to it; the old one is still read and written |

When the report only says `new:`, nothing is wrong. Run `python tools/freeze.py update` and commit the snapshots once the names are final:
from the next release on they are part of the promise, but for what is in `provisional.json`. Never edit or delete an entry to make the check pass.

Without a Python that has PyTorch, `python tools/freeze.py check app` covers everything but the SDK, the toolkit and the project file.

## Windows

On Windows, with Rust and the Visual Studio C++ build tools (MSVC and the Windows SDK) installed,
`cargo build --release -p graft` builds `graft.exe` natively; the release workflow does exactly that. From Linux,
`graft.exe` is cross-compiled for `x86_64-pc-windows-msvc` with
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

## Packages

An installed copy is the program with these beside it (`packaging/stage.sh <program> <folder>` copies them from
the checkout, tracked files only):

```
graft (graft.exe)
python/graft-sdk, python/graft-worker   the Python SDK and the worker every environment installs
python/plugins/*                        the built-in node packs
examples/                               the example workflows (File > Open starts there on a fresh start)
LICENSE, assets/fonts/LICENSE-*         licences
graft.files                             the list of all these files with their hashes (packaging/filelist.py)
```

An update replaces this folder on Windows, and by `graft.files` Graft knows what in it is the user's and has to move out first
(`crates/graft-core/src/program_folder`). A copy whose list is missing or incomplete does not update itself.

[Velopack](https://velopack.io) turns that folder into the release packages. The package id is `graft-app`, not
`graft`: Windows installs into `%LOCALAPPDATA%\graft-app` and removes that whole folder on uninstall, so it must
never be the data folder (`%LOCALAPPDATA%\graft\data`); the uninstall hook takes the user's files out of it first. With the `vpk` tool (`dotnet tool install -g vpk`, the
same version as the `velopack` crate in `Cargo.toml`) and `squashfs-tools` on Linux:

```sh
cargo build --release -p graft
packaging/stage.sh target/release/graft dist/graft
packaging/appdir.sh dist/graft dist/graft.AppDir 0.1.0
packaging/notes.sh 0.1.0 > dist/notes.md
vpk pack --packId graft-app --packTitle Graft --packVersion 0.1.0 --runtime linux-x64 \
  --packDir dist/graft.AppDir --mainExe graft --icon assets/icon.png --releaseNotes dist/notes.md -o Releases
```

`packaging/appdir.sh` puts the staged folder in an AppDir with Graft's desktop entry (`assets/graft.desktop`,
`Icon=graft`), the icon in every hicolor size from 16 to 512 pixels and the `application/x-graft` file type
(`assets/graft-mime.xml` as `usr/share/mime/packages/graft.xml`); vpk packs a folder whose name ends in
`.AppDir` as it is. On Windows, pack `dist/graft` with `--runtime win-x64 --mainExe graft.exe --icon assets/icon.ico
--splashImage assets/brand/graft-setup-splash.png --splashProgressColor "#dafb27"` to make
`graft-app-win-Setup.exe`, a portable zip and the full package; on Linux the command above makes
`graft-app.AppImage` and the full package. The icons and the splash come from `assets/brand` (its README says how
to regenerate them). `releases.<channel>.json` is the update feed the app reads. The app's own side (the start-up hook, Help >
Check for Updates, the restart) is in `crates/graft/src/install.rs` and `crates/graft-ui/src/updates/`.

## Releases

`.github/workflows/release.yml` builds, packs and publishes. On pull requests, on pushes to `t/*` branches and when started by hand it builds both
platforms and packs them, keeping the packages as workflow artifacts for a week; other branches run the tests only. A push that changes only
guides and pictures skips the long tests (`tools/ci_changes.py`). `.github/workflows/caches.yml` runs on main and keeps the compiled dependencies that every
branch starts from. On a tag
`v<version>` it also downloads the newest earlier release (so the packages include a delta), and a last job
creates the GitHub Release with every package of both platforms and the version's CHANGELOG section as its notes.
Versions with `-beta` or `-rc` are published as pre-releases, which only copies of a pre-release version are offered; every other
version is a normal release.

To release:

1. Set `version` in the root `Cargo.toml` (`graft --version` prints it) and run `cargo build` so `Cargo.lock`
   follows.
2. In `CHANGELOG.md`, move the Unreleased entries into a new `## [<version>] - <date>` section and update the
   compare links at the bottom.
3. Run `python tools/freeze.py update` and commit what it adds to the snapshots: what is not in them is not kept by later releases.
4. Commit, then tag and push: `git tag v<version> && git push origin v<version>`. The workflow refuses a tag that
   does not match the version in `Cargo.toml`.

### Signing

The packages are not code-signed yet. The workflow signs `graft.exe` and `Setup.exe` with Azure Trusted Signing
once these repository secrets are set, and skips signing while they are not: `AZURE_TENANT_ID`,
`AZURE_CLIENT_ID`, `AZURE_CLIENT_SECRET` (an app registration with the Trusted Signing Certificate Profile
Signer role), `AZURE_SIGNING_ENDPOINT` (for example `https://weu.codesigning.azure.net`),
`AZURE_SIGNING_ACCOUNT` and `AZURE_SIGNING_PROFILE`.
