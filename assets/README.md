# Vendored assets

Everything here is embedded into the binary by `graft-ui` (`src/assets.rs`). Files are unmodified
upstream copies; each licence travels with its files.

| Path | Upstream | Version | Licence |
|---|---|---|---|
| `fonts/Inter-Regular.ttf`, `Inter-Medium.ttf`, `Inter-MediumItalic.ttf`, `Inter-SemiBold.ttf` | https://rsms.me/inter/ (static faces from the v4.1 release archive) | 4.1 | SIL OFL 1.1, `fonts/LICENSE-Inter.txt` |
| `fonts/GeistMono-Variable.ttf` | https://github.com/vercel/geist-font | 1.x | SIL OFL 1.1, `fonts/LICENSE-GeistMono.txt` |
| `icons/*.svg` (regular weight, a subset) | https://github.com/phosphor-icons/core | 2.0.8 | MIT, `icons/LICENSE.txt` |
| `icons/busy.svg` (the spinner of gpui-kit's controls: a faint ring and a bright arc) | the project's own | n/a | project licence |

| `graft.desktop` | desktop entry for the application id `graft` (the AppImage's entry, `packaging/appdir.sh`; its `Icon=graft` is `brand/linux/hicolor`) | n/a | project licence |
| `graft-mime.xml` | shared-mime-info type `application/x-graft` for `*.graft` workflow files (install under `mime/packages`; the AppImage carries it under `usr/share/mime/packages`, `packaging/appdir.sh`) | n/a | project licence |
| `icons/graft-icon.svg`, `icon.png`, `icon.ico`, `banner.svg`, `brand/` | the project's own brand files: the white UI glyph, the application icons (512 px PNG; 16 to 256 px ICO), the README banner, and the marks, lockups and icon sources with their usage rules (`brand/README.md`) | n/a | project licence |
| the name in `banner.svg`, as outlines | BBH Bartle Regular, https://github.com/google/fonts/tree/main/ofl/bbhbartle (the font file is not in this repository) | n/a | SIL OFL 1.1 |

Adding an icon: copy the SVG into `icons/` and add one line to the `icons!` list in
`crates/graft-ui/src/icons.rs`. The typed `Icon` enum is the only way the UI names an icon. Icons that gpui-kit's
own controls draw are served from the same set: one line per icon in `KIT_ICONS` (`crates/graft-ui/src/assets.rs`).
