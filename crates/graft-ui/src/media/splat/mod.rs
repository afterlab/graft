//! The Gaussian splat viewer (3DGS PLY and SPZ files, routed by mime `model/x-gaussian-splat` or, for a dropped or opened file,
//! by a header that is a splat's): the file is read on a media worker and drawn by a CPU splat renderer (gpui has no 3-D
//! pipeline) to a picture per camera move. In the Outputs dock it orbits, pans and zooms, turns about a chosen up axis and saves
//! as PLY or SPZ; in a node body it shows a still from the front.

mod load;
mod raster;
mod view;

use std::path::Path;

pub use view::SplatViewer;

/// The mime of a splat file, PLY or SPZ alike (the format is told by the header).
pub const MIME: &str = "model/x-gaussian-splat";

/// The splat mime for a file whose extension is a splat's and whose header is one (`.ply` and `.spz`), else none: a mesh or
/// point-cloud PLY is no splat.
pub fn mime_of(path: &Path) -> Option<&'static str> {
    let ext = path.extension().and_then(|e| e.to_str()).unwrap_or("").to_ascii_lowercase();
    (matches!(ext.as_str(), "ply" | "spz") && load::sniff(path).is_some()).then_some(MIME)
}

#[cfg(test)]
mod tests {
    use super::{MIME, load};
    use crate::media::kind::{MediaKind, MediaSource, kind_for, mime_for_extension};
    use crate::viewer::{item::mime_for, route};
    use std::path::Path;

    /// Every mime Graft routed before goes where it went (the media host's kind and the Outputs viewer's kind alike), and only
    /// the splat mime goes to the splat viewer.
    #[test]
    fn only_splats_go_to_the_splat_viewer() {
        use MediaKind as K;
        use route::MediaKind as R;
        let before = [
            ("image/png", K::Image, R::Image),
            ("image/jpeg", K::Image, R::Image),
            ("image/webp", K::Image, R::Image),
            ("image/gif", K::Image, R::Image),
            ("image/bmp", K::Image, R::Image),
            ("image/tiff", K::Image, R::Image),
            ("image/*", K::Image, R::Image),
            ("video/mp4", K::Video, R::Video),
            ("video/webm", K::Video, R::Video),
            ("video/quicktime", K::Video, R::Video),
            ("video/x-matroska", K::Video, R::Video),
            ("video/x-msvideo", K::Video, R::Video),
            ("audio/wav", K::Audio, R::Audio),
            ("audio/flac", K::Audio, R::Audio),
            ("audio/mpeg", K::Audio, R::Audio),
            ("audio/ogg", K::Audio, R::Audio),
            ("audio/opus", K::Audio, R::Audio),
            ("audio/mp4", K::Audio, R::Audio),
            ("model/gltf-binary", K::Mesh, R::Mesh),
            ("model/gltf+json", K::Mesh, R::Mesh),
            ("model/obj", K::Mesh, R::Mesh),
            ("model/*", K::Unknown, R::Other),
            ("model/ply", K::Unknown, R::Other),
            ("model/stl", K::Unknown, R::Other),
            ("text/plain", K::Text, R::Text),
            ("text/markdown", K::Text, R::Text),
            ("text/csv", K::Text, R::Text),
            ("text/vnd.abc", K::Text, R::Text),
            ("application/json", K::Json, R::Json),
            ("application/vnd.graft.value+json", K::Value, R::Value),
            ("application/octet-stream", K::Unknown, R::Other),
            ("image/vnd.adobe.photoshop", K::Image, R::Image),
        ];
        for (mime, kind, route) in before {
            assert_eq!(kind_for(mime, &serde_json::Value::Null), kind, "{mime}");
            assert_eq!(route::MediaKind::for_mime(mime), route, "{mime}");
        }
        assert_eq!(kind_for(MIME, &serde_json::Value::Null), K::Splat);
        assert_eq!(route::MediaKind::for_mime(MIME), R::Splat);
        assert_eq!(route::Group::of(R::Splat), route::Group::Mesh, "splats are listed under 3D");
    }

    /// A dropped or opened `.ply` is a splat when its header is one, a mesh or point-cloud PLY stays a plain file, and an
    /// SPZ is a splat by its content too; the extension alone (as loaders read it) changes nothing.
    #[test]
    fn a_dropped_file_is_a_splat_by_its_header() {
        let dir = std::env::temp_dir().join(format!("graft-splat-route-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let splat = dir.join("scan.ply");
        std::fs::write(&splat, load::tests::SCENE).unwrap();
        let spz = dir.join("scan.spz");
        load::write_spz(&load::tests::scene(), &spz).unwrap();
        let mesh = dir.join("bunny.ply");
        std::fs::write(&mesh, "ply\nformat binary_little_endian 1.0\nelement vertex 0\nproperty float x\nproperty float y\nproperty float z\nend_header\n").unwrap();
        let fake = dir.join("fake.spz");
        std::fs::write(&fake, b"not gzip").unwrap();
        for (path, splat) in [(&splat, true), (&spz, true), (&mesh, false), (&fake, false)] {
            let want = if splat { MIME } else { "application/octet-stream" };
            assert_eq!(MediaSource::from_path(path.clone()).mime, want, "{}", path.display());
            assert_eq!(mime_for(path), want, "{}", path.display());
        }
        for name in ["a.ply", "a.spz", "a.glb"] {
            assert_ne!(mime_for_extension(Path::new(name)), MIME);
        }
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
