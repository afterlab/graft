#!/usr/bin/env bash
# Linux: wraps a staged Graft folder (packaging/stage.sh) in an AppDir for vpk pack. vpk takes a packDir whose
# name ends in .AppDir as it is and only adds its updater (UpdateNix) and version file to usr/bin, so the
# AppImage carries Graft's own desktop entry (assets/graft.desktop: Icon=graft, and StartupWMClass=graft, the
# window's application id) and every hicolor icon size from 16 to 512 pixels (assets/brand/linux/hicolor),
# not the one 512-pixel icon named after the package id that vpk would write, and the shared-mime-info type the
# entry's MimeType=application/x-graft names (assets/graft-mime.xml, under usr/share/mime/packages, where desktop
# integration tools look for it). AppRun is the one vpk writes.
#
# usage: packaging/appdir.sh <staged folder> <output folder ending in .AppDir> <version>
set -euo pipefail

staged=$1
out=$2
version=$3
root=$(cd "$(dirname "$0")/.." && pwd)

case "$out" in
  *.AppDir) ;;
  *) echo "the output folder must end in .AppDir (vpk builds its own AppDir otherwise): $out" >&2; exit 2 ;;
esac
[ -x "$staged/graft" ] || { echo "no staged program at $staged/graft" >&2; exit 1; }

rm -rf "$out"
mkdir -p "$out/usr/bin" "$out/usr/share/icons"
cp -a "$staged/." "$out/usr/bin/"
cp -r "$root/assets/brand/linux/hicolor" "$out/usr/share/icons/"
install -Dm644 "$root/assets/graft-mime.xml" "$out/usr/share/mime/packages/graft.xml"
cp "$root/assets/icon.png" "$out/graft.png"
cp "$root/assets/icon.png" "$out/.DirIcon"
sed "/^\[Desktop Entry\]$/a X-AppImage-Version=$version" "$root/assets/graft.desktop" > "$out/graft.desktop"

cat > "$out/AppRun" <<'EOF'
#!/bin/sh
if [ ! -z "$APPIMAGE" ] && [ ! -z "$APPDIR" ]; then
    MD5=$(echo -n "file://$APPIMAGE" | md5sum | cut -d' ' -f1)
    cp "$APPDIR/graft.png" "$HOME/.cache/thumbnails/normal/$MD5.png" >/dev/null 2>&1
    cp "$APPDIR/graft.png" "$HOME/.cache/thumbnails/large/$MD5.png" >/dev/null 2>&1
    xdg-icon-resource forceupdate >/dev/null 2>&1
fi
HERE="$(dirname "$(readlink -f "${0}")")"
export PATH="${HERE}"/usr/bin/:"${PATH}"
EXEC=$(grep -e '^Exec=.*' "${HERE}"/*.desktop | head -n 1 | cut -d "=" -f 2 | cut -d " " -f 1 | sed 's/\\s/ /g')
exec "${EXEC}" "$@"
EOF
chmod +x "$out/AppRun"
echo "AppDir $out: $(find "$out/usr/share/icons" -name graft.png | wc -l) icon sizes, desktop entry graft.desktop, mime type usr/share/mime/packages/graft.xml"
