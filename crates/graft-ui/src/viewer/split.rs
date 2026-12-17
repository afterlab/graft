//! Where the divider between the viewer and the thumbnails sits: a fraction of the panel's height, kept in a
//! small file of the interface's data folder so it survives a restart. No file means the default.

use std::path::Path;

/// The viewer's share of the panel's height until the person moves the divider.
pub const DEFAULT: f32 = 0.55;
/// The least either side keeps, as a fraction of the panel.
pub const MIN: f32 = 0.2;
const FILE: &str = "outputs-split";

/// The saved fraction, when there is a sensible one.
pub fn load(dir: &Path) -> Option<f32> {
    let value: f32 = std::fs::read_to_string(dir.join(FILE)).ok()?.trim().parse().ok()?;
    (MIN..=1.0 - MIN).contains(&value).then_some(value)
}

/// Remember `fraction`; `None` forgets it (the default applies again).
pub fn save(dir: &Path, fraction: Option<f32>) {
    let result = match fraction {
        Some(f) => std::fs::create_dir_all(dir).and_then(|()| std::fs::write(dir.join(FILE), format!("{f:.4}"))),
        None => std::fs::remove_file(dir.join(FILE)).or_else(|e| if e.kind() == std::io::ErrorKind::NotFound { Ok(()) } else { Err(e) }),
    };
    if let Err(e) = result {
        tracing::warn!("outputs divider: {e}");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_divider_is_remembered_and_forgotten() {
        let dir = std::env::temp_dir().join(format!("graft-outputs-split-{}", std::process::id()));
        assert_eq!(load(&dir), None);
        save(&dir, Some(0.4));
        assert_eq!(load(&dir), Some(0.4));
        save(&dir, None);
        assert_eq!(load(&dir), None);
        save(&dir, None);
        std::fs::write(dir.join(FILE), "0.01").unwrap();
        assert_eq!(load(&dir), None, "a divider that leaves no room is not kept");
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
