# Vendored assets

Everything here is embedded into the binary by `graft-ui` (`src/assets.rs`). Files are unmodified
upstream copies; each licence travels with its files.

| Path | Upstream | Version | Licence |
|---|---|---|---|
| `fonts/Inter-Regular.ttf`, `Inter-Medium.ttf`, `Inter-SemiBold.ttf` | https://rsms.me/inter/ (static faces from the v4.1 release archive) | 4.1 | SIL OFL 1.1, `fonts/LICENSE-Inter.txt` |
| `fonts/GeistMono-Variable.ttf` | https://github.com/vercel/geist-font | 1.x | SIL OFL 1.1, `fonts/LICENSE-GeistMono.txt` |
| `icons/*.svg` (regular weight, a subset) | https://github.com/phosphor-icons/core | 2.0.8 | MIT, `icons/LICENSE.txt` |

| `graft.desktop` | desktop entry for the application id `graft` (install next to `icon.png` as the `graft` icon) | n/a | project licence |
| `graft-mime.xml` | shared-mime-info type `application/x-graft` for `*.graft` workflow files (install under `mime/packages`) | n/a | project licence |
| `icons/graft-icon.svg`, `icon.png` | the project's own brand files (white glyph for the dark UI; 512 px application icon) | n/a | project licence |

Adding an icon: copy the SVG into `icons/` and add one line to the `icons!` list in
`crates/graft-ui/src/icons.rs`. The typed `Icon` enum is the only way the UI names an icon.
