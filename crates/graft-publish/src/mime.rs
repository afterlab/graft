//! Content types by file extension (uploads) and file extensions by content type (downloaded answers).

use std::path::Path;

const TABLE: &[(&str, &str)] = &[
    ("png", "image/png"),
    ("jpg", "image/jpeg"),
    ("jpeg", "image/jpeg"),
    ("webp", "image/webp"),
    ("gif", "image/gif"),
    ("avif", "image/avif"),
    ("mp4", "video/mp4"),
    ("webm", "video/webm"),
    ("mov", "video/quicktime"),
    ("mkv", "video/x-matroska"),
    ("wav", "audio/wav"),
    ("flac", "audio/flac"),
    ("mp3", "audio/mpeg"),
    ("ogg", "audio/ogg"),
    ("txt", "text/plain; charset=utf-8"),
    ("json", "application/json"),
    ("html", "text/html; charset=utf-8"),
    ("xml", "application/xml"),
    ("pdf", "application/pdf"),
    ("zip", "application/zip"),
    ("graft", "application/json"),
];

/// The content type of a file, by its extension (`application/octet-stream` when unknown).
pub fn of_path(path: &Path) -> &'static str {
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or_default()
        .to_ascii_lowercase();
    TABLE
        .iter()
        .find(|(e, _)| *e == ext)
        .map_or("application/octet-stream", |(_, m)| m)
}

/// The extension a downloaded answer gets, by its content type.
pub fn extension(content_type: &str) -> &'static str {
    let base = content_type
        .split(';')
        .next()
        .unwrap_or_default()
        .trim()
        .to_ascii_lowercase();
    match base.as_str() {
        "text/plain" => "txt",
        "text/html" => "html",
        "image/jpeg" => "jpg",
        b if b.ends_with("+json") => "json",
        b => TABLE
            .iter()
            .find(|(_, m)| m.split(';').next() == Some(b))
            .map_or("bin", |(e, _)| e),
    }
}

/// Text answers (shown on the `text` output).
pub fn is_text(content_type: &str) -> bool {
    let base = content_type
        .split(';')
        .next()
        .unwrap_or_default()
        .trim()
        .to_ascii_lowercase();
    base.starts_with("text/")
        || base.ends_with("json")
        || base.ends_with("+json")
        || base.ends_with("xml")
        || base == "application/javascript"
        || base == "application/x-www-form-urlencoded"
}
