# leaxer-core-nodes

The built-in node pack, an ordinary plugin on the public SDK (no privileged path). Node catalog:
`docs/contracts/node-catalog.md`. Model configs and tokenizers are vendored under
`src/leaxer_core/configs/` (with their licences) so nothing is fetched at runtime and no gated
repository is needed. Sampling follows k-diffusion (MIT) and the original papers; no code is copied
from GPL projects.

`leaxer-plugin.json` is generated: `uv run --project ../../leaxer-sdk python -m leaxer build-manifest .`
