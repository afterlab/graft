//! Folders people type, paste or pick: the outputs folder, the download folder and a save node's own folder.

use std::path::{Path, PathBuf};

/// The folder a text names: without the spaces and quotes around it (Explorer's "Copy as path" adds quotes),
/// `~` as the home folder, no slash at the end. `None` for an empty text.
pub fn typed(text: &str) -> Option<PathBuf> {
    let text = text.trim();
    let bare = ['"', '\'']
        .iter()
        .find_map(|q| text.strip_prefix(*q)?.strip_suffix(*q))
        .unwrap_or(text)
        .trim();
    if bare.is_empty() {
        return None;
    }
    let path = Path::new(bare);
    let path = match (path.strip_prefix("~"), std::env::home_dir()) {
        (Ok(rest), Some(home)) => home.join(rest),
        _ => path.to_path_buf(),
    };
    // Collected again: one kind of slash on Windows, none at the end.
    Some(path.components().collect())
}

/// Where a save node writes: `base` for an empty text, a relative folder inside `base`, else the folder itself.
pub fn resolve(base: &Path, text: &str) -> Result<PathBuf, String> {
    if cfg!(not(windows)) && is_windows_path(text) {
        return Err(format!(
            "{} is a folder of a Windows computer; choose one on this computer",
            text.trim()
        ));
    }
    Ok(typed(text).map_or_else(|| base.to_path_buf(), |p| base.join(p)))
}

/// `C:\renders`, `"D:/out"` or `\\server\share`.
fn is_windows_path(text: &str) -> bool {
    let text = text.trim_start_matches([' ', '"', '\'']);
    let b = text.as_bytes();
    text.starts_with("\\\\")
        || (b.len() > 2
            && b[0].is_ascii_alphabetic()
            && b[1] == b':'
            && matches!(b[2], b'\\' | b'/'))
}

/// Whether two paths name the same folder (Windows does not tell upper and lower case apart).
pub fn same(a: &Path, b: &Path) -> bool {
    let lower = |p: &Path| p.to_string_lossy().replace('/', "\\").to_lowercase();
    a == b
        || (cfg!(windows) && lower(a) == lower(b))
        || matches!((a.canonicalize(), b.canonicalize()), (Ok(a), Ok(b)) if a == b)
}

/// Makes the folder when it is missing and tries a write in it; the error names the folder and the reason.
pub fn ready(dir: &Path) -> Result<(), String> {
    std::fs::create_dir_all(dir).map_err(|e| format!("Cannot open {}: {e}", dir.display()))?;
    let probe = dir.join(format!(".graft-write-test-{}", std::process::id()));
    std::fs::write(&probe, b"").map_err(|e| format!("Cannot write to {}: {e}", dir.display()))?;
    let _ = crate::fs_util::remove_file(&probe);
    Ok(())
}

/// Why Graft cannot keep its files in `dir`, and what to do about it: `error` is what a write there returned.
pub fn cannot_write(dir: &Path, error: &std::io::Error) -> String {
    use std::io::ErrorKind as Kind;
    let dir = dir.display();
    match error.kind() {
        Kind::StorageFull | Kind::QuotaExceeded => format!(
            "No space is left on the drive that holds {dir}. Free some space, then start Graft again."
        ),
        Kind::ReadOnlyFilesystem | Kind::PermissionDenied => format!(
            "Graft cannot write to its data folder {dir} ({error}). Make the folder writable, or set GRAFT_DATA_DIR to a folder you can write to, then start Graft again."
        ),
        _ => format!("Graft cannot use its data folder {dir}: {error}"),
    }
}

/// A folder typed into a setting: a full path that can be written to.
pub fn accept(text: &str) -> Result<PathBuf, String> {
    let dir = typed(text).ok_or("Type or choose a folder first")?;
    if !dir.is_absolute() {
        return Err(format!("{} is not a full path", dir.display()));
    }
    ready(&dir)?;
    Ok(dir)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp(name: &str) -> PathBuf {
        std::env::temp_dir().join(format!("graft-folder-{name}-{}", std::process::id()))
    }

    #[test]
    fn quotes_spaces_and_the_last_slash_are_not_part_of_a_folder() {
        let dir = temp("forms").join("My Models");
        let text = dir.display().to_string();
        for form in [
            text.clone(),
            format!("\"{text}\""),
            format!("  '{text}' "),
            format!("{text}/"),
        ] {
            assert_eq!(accept(&form).unwrap(), dir, "{form}");
        }
        assert!(dir.is_dir(), "a missing folder is made");
        assert_eq!(std::fs::read_dir(&dir).unwrap().count(), 0);
        std::fs::remove_dir_all(temp("forms")).unwrap();
    }

    #[test]
    fn a_folder_that_cannot_be_used_says_so() {
        assert!(accept("  ").is_err());
        assert!(accept("renders").unwrap_err().contains("not a full path"));
        let file = temp("file");
        std::fs::write(&file, b"x").unwrap();
        let err = accept(&file.join("in").display().to_string()).unwrap_err();
        assert!(err.contains(&file.display().to_string()), "{err}");
        std::fs::remove_file(&file).unwrap();
    }

    #[test]
    fn a_data_folder_that_cannot_be_written_says_what_to_do() {
        use std::io::{Error, ErrorKind};
        let say = |kind| cannot_write(Path::new("/data/graft"), &Error::from(kind));
        let full = say(ErrorKind::StorageFull);
        assert!(full.contains("No space") && full.contains("Free some space"));
        for kind in [ErrorKind::ReadOnlyFilesystem, ErrorKind::PermissionDenied] {
            assert!(say(kind).contains("GRAFT_DATA_DIR"), "{}", say(kind));
        }
        assert!(say(ErrorKind::NotFound).contains("/data/graft"));
    }

    #[test]
    fn a_save_folder_is_the_default_inside_it_or_its_own() {
        let base = temp("base");
        assert_eq!(resolve(&base, " ").unwrap(), base);
        assert_eq!(
            resolve(&base, "shots/day 1").unwrap(),
            base.join("shots").join("day 1")
        );
        let own = temp("own");
        assert_eq!(resolve(&base, &own.display().to_string()).unwrap(), own);
    }

    #[cfg(not(windows))]
    #[test]
    fn a_windows_folder_is_refused_elsewhere() {
        for text in ["C:\\renders", "\"D:/out\"", "\\\\server\\share"] {
            assert!(resolve(Path::new("/base"), text).is_err(), "{text}");
        }
    }

    #[cfg(windows)]
    #[test]
    fn windows_forms_of_one_folder_are_the_same() {
        let dir = temp("Case");
        let text = dir.display().to_string();
        assert_eq!(accept(&text.replace('\\', "/")).unwrap(), dir);
        assert!(same(&dir, Path::new(&text.to_uppercase())));
        assert!(same(
            &dir,
            Path::new(&text.to_lowercase().replace('\\', "/"))
        ));
        std::fs::remove_dir_all(&dir).unwrap();
        // No such drive (a letter that is not in use).
        let gone = (b'D'..=b'Z')
            .map(|l| format!("{}:\\", l as char))
            .find(|d| !Path::new(d).exists())
            .unwrap();
        assert!(accept(&format!("{gone}models")).is_err());
    }
}
