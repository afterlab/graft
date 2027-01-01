//! Tests and examples run on the computer of a person, whose folders are not theirs to write to. Whoever asks for a folder
//! of the person (documents, settings, data, the trash) asks here first: in a test there is another one in its place, so
//! that no test has to remember it.

use std::{
    path::{Path, PathBuf},
    sync::OnceLock,
    time::{SystemTime, UNIX_EPOCH},
};

/// A folder in place of the person's own, when this process is a test or an example that Cargo built; none in Graft
/// itself. The same for the whole process, and not made here. `GRAFT_TEST_HOME` names one that stays, for an example that
/// is started again with its settings.
pub fn home() -> Option<&'static Path> {
    static HOME: OnceLock<Option<PathBuf>> = OnceLock::new();
    let home = HOME.get_or_init(|| {
        let exe = std::env::current_exe().ok()?;
        built_for_a_test(&exe).then(|| {
            let named = std::env::var_os("GRAFT_TEST_HOME").map(PathBuf::from);
            if let Some(named) = named.filter(|p| p.is_absolute()) {
                return named;
            }
            let now = SystemTime::now().duration_since(UNIX_EPOCH);
            let now = now.map_or(0, |d| d.as_nanos());
            std::env::temp_dir().join(format!("graft-test-home-{}-{now}", std::process::id()))
        })
    });
    home.as_deref()
}

/// Cargo puts a hash behind the name of a test (`graft_core-1f39a5e50968cc4a`), and examples in a folder of their own.
fn built_for_a_test(exe: &Path) -> bool {
    let name = exe.file_stem().unwrap_or_default().to_string_lossy();
    let hash = name.rsplit_once('-').map_or("", |(_, hash)| hash);
    let example = exe.parent().and_then(Path::file_name) == Some("examples".as_ref());
    example || (hash.len() == 16 && hash.bytes().all(|b| b.is_ascii_hexdigit()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_test_has_a_home_of_its_own() {
        let own = home().expect("this is a test");
        assert!(own.starts_with(std::env::temp_dir()));
        assert_eq!(home(), Some(own));
    }

    #[test]
    fn graft_itself_has_none() {
        for (exe, test) in [
            ("/opt/graft/graft", false),
            ("/srv/graft/target/debug/graft", false),
            ("/srv/Graft-0.1.6.AppImage", false),
            ("target/debug/deps/graft_core-1f39a5e50968cc4a", true),
            (
                "target/debug/build/graft-mcp/1f39a5e50968cc4a/out/assets-1f39a5e50968cc4a.exe",
                true,
            ),
            ("target/debug/examples/dev_app", true),
        ] {
            assert_eq!(built_for_a_test(Path::new(exe)), test, "{exe}");
        }
    }
}
