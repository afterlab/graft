//! Where a program is installed: the folders of PATH, then the ones its installers use. An app started from a menu
//! often has a shorter PATH than the user's terminal. Only names are looked at; nothing is run and no file is opened.

use super::Agent;
use std::{
    env,
    path::{Path, PathBuf},
};

pub(super) fn program(agent: Agent) -> Option<PathBuf> {
    let path = env::var_os("PATH").unwrap_or_default();
    let home = env::var_os(if cfg!(windows) { "USERPROFILE" } else { "HOME" });
    let mut folders: Vec<PathBuf> = env::split_paths(&path).collect();
    folders.extend(usual(home.as_deref().map(Path::new)));
    within(agent, &folders)
}

/// The folders the vendors' installers, npm and Homebrew put it into.
fn usual(home: Option<&Path>) -> Vec<PathBuf> {
    let at_home = |p: &str| home.map(|h| h.join(p));
    let of = |var: &str, p: &str| env::var_os(var).map(|v| Path::new(&v).join(p));
    let all = match cfg!(windows) {
        true => vec![
            at_home(".local/bin"),
            of("LOCALAPPDATA", "Programs/OpenAI/Codex/bin"),
            of("APPDATA", "npm"),
        ],
        false => vec![
            at_home(".local/bin"),
            at_home(".npm-global/bin"),
            Some("/usr/local/bin".into()),
            Some("/opt/homebrew/bin".into()),
        ],
    };
    all.into_iter().flatten().collect()
}

fn within(agent: Agent, folders: &[PathBuf]) -> Option<PathBuf> {
    let name = agent.id();
    // npm makes a .cmd for Windows.
    let names = match cfg!(windows) {
        true => vec![format!("{name}.exe"), format!("{name}.cmd")],
        false => vec![name.to_owned()],
    };
    let of = |folder: &PathBuf| names.iter().map(|n| folder.join(n)).collect::<Vec<_>>();
    let absolute = folders.iter().filter(|f| f.is_absolute());
    absolute.flat_map(of).find(|p| runs(p))
}

#[cfg(unix)]
fn runs(path: &Path) -> bool {
    use std::os::unix::fs::PermissionsExt;
    std::fs::metadata(path).is_ok_and(|m| m.is_file() && m.permissions().mode() & 0o111 != 0)
}

#[cfg(not(unix))]
fn runs(path: &Path) -> bool {
    path.is_file()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_first_folder_that_has_it_wins() {
        let dir = env::temp_dir().join(format!("graft-find-{}", std::process::id()));
        let folders = ["a", "b", "c"].map(|f| dir.join(f));
        for folder in &folders {
            std::fs::create_dir_all(folder).unwrap();
        }
        assert_eq!(within(Agent::Codex, &folders), None);
        let file = match cfg!(windows) {
            true => "codex.cmd",
            false => "codex",
        };
        for folder in &folders[1..] {
            std::fs::write(folder.join(file), "").unwrap();
            #[cfg(unix)]
            {
                use std::os::unix::fs::PermissionsExt;
                let all = std::fs::Permissions::from_mode(0o755);
                std::fs::set_permissions(folder.join(file), all).unwrap();
            }
        }
        assert_eq!(within(Agent::Codex, &folders), Some(folders[1].join(file)));
        assert_eq!(within(Agent::Claude, &folders), None);
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
