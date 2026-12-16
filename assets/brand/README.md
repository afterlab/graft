# Graft brand

The Graft symbol is **Current**: three identical teardrop curves turned 120 degrees apart, in the **Volt** palette
(lime gradients, one per curve; the exact stops are in `graft-volt.json`). The product name is always written
Graft. Everything here is project-licensed.

## Usage

- **The colour mark on dark surfaces.** `graft-mark.svg` and `graft-lockup-on-dark.svg` (mark and white
  wordmark) are for dark backgrounds only.
- **The black mark on light surfaces.** `graft-mark-black.svg` and `graft-lockup-on-light.svg` are for white
  or light backgrounds. Never put the colour mark on white.
- **The white glyph in the UI.** The app draws `../icons/graft-icon.svg` tinted with the theme's text colour
  (`Icon::Brand`: title bar, About, start and setup screens, empty canvas). It is made from
  `graft-mark-white.svg` by `tools/brand/make_ui_glyph`, which thins each curve by 12 units of the 512 grid
  (gaps 24 units wider) so the three curves stay apart at 16 px. The app uses this one glyph at every size;
  `graft-mark-white.svg` is for artwork outside the app.
- Do not recolour, outline, rotate or stretch the mark, add effects to the flat marks, or set the wordmark in
  another typeface; only the README banner sets the name in BBH Bartle. Keep clear space of at least a quarter of the mark's width around it.

## Files

| File | What it is |
|---|---|
| `graft-mark.svg`, `graft-mark-black.svg`, `graft-mark-white.svg` | the mark: Volt colour, black, white (transparent) |
| `graft-wordmark-white.svg`, `graft-wordmark-black.svg` | the wordmark, outlined |
| `graft-lockup-on-dark.svg`, `graft-lockup-on-light.svg` | mark and wordmark side by side |
| `graft-volt.json` | the three gradients (sRGB stops) |
| `graft-glass.svg` | the app icon artwork: the mark on a dark glass tile |
| `graft-tile-1024.png` | the icon source: the glass tile at 922 px on a transparent 1024 square |
| `graft-setup-splash.svg`, `.png` | the Windows Setup.exe splash (vpk pack `--splashImage`) |
| `linux/hicolor/<size>/apps/graft.png` | the Linux icon theme sizes, 16 to 512 px, for `Icon=graft` |

The application icons are generated, never edited by hand:

```sh
tools/brand/render_artwork                   # graft-glass.svg -> graft-tile-1024.png, the splash PNG, then both below
python3 tools/brand/generate_app_icons       # graft-tile-1024.png -> assets/icon.ico, assets/icon.png, linux/hicolor
python3 tools/brand/make_ui_glyph            # graft-mark-white.svg -> assets/icons/graft-icon.svg
```

`render_artwork` needs `rsvg-convert` and ImageMagick 7; the other two only Python 3. Both Python tools take
`--check`, which CI runs: it fails when a generated file is not what its source gives.

Where they are used: `assets/icon.ico` is graft.exe's icon resource (`crates/graft/build.rs`, also the window
and taskbar icon on Windows) and the Setup.exe and shortcut icon (`vpk pack --icon`); `assets/icon.png` and
`linux/hicolor` go into the AppImage with the desktop entry `assets/graft.desktop` (`packaging/appdir.sh`);
`assets/banner.svg` heads the README.
