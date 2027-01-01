//! Which files in a program folder Graft shipped: the list packaging/filelist.py makes, with the content of each.

use sha2::{Digest, Sha256};
use std::{
    collections::{HashMap, HashSet},
    io,
    path::{Path, PathBuf},
};

/// The list, beside the program.
pub const FILE_LIST: &str = "graft.files";
/// The versions from before there was a list (0.1.0-alpha.1 to alpha.7).
const ALPHAS: &str = include_str!("alphas.files");
/// Files of the program whose content the list cannot give: signing changes the program, Velopack writes its
/// version file, and the Linux copy of the Python side has a stamp.
const BY_NAME: [&str; 6] = [
    "graft",
    "graft.exe",
    FILE_LIST,
    "sq.version",
    ".bundle",
    ".graft-copy",
];

type Files = HashMap<String, Vec<String>>;

pub(super) struct Known {
    files: Files,
    dirs: HashSet<String>,
}

/// What is the user's in a program folder, as paths in it.
#[derive(Debug, Default, PartialEq)]
pub(super) struct Found {
    /// Files and whole folders Graft never had there.
    pub own: Vec<PathBuf>,
    /// Graft's files with another content: the user edited them.
    pub edited: Vec<PathBuf>,
}

impl Known {
    /// By the list in `program`; none when it is missing or incomplete.
    pub fn of(program: &Path) -> Option<Self> {
        let own = parse(&std::fs::read_to_string(program.join(FILE_LIST)).ok()?)?;
        Some(Self::new([own, alphas()]))
    }

    /// For a version that has no list.
    pub fn of_alphas() -> Self {
        Self::new([alphas()])
    }

    fn new(lists: impl IntoIterator<Item = Files>) -> Self {
        let mut files = Files::new();
        for (path, hashes) in lists.into_iter().flatten() {
            files.entry(path).or_default().extend(hashes);
        }
        let mut dirs = HashSet::from([String::new()]);
        for path in files.keys() {
            let mut path = path.as_str();
            while let Some((dir, _)) = path.rsplit_once('/') {
                dirs.insert(dir.to_owned());
                path = dir;
            }
        }
        Self { files, dirs }
    }

    /// The user's files in `program`. A folder Graft does not know is one entry: nobody looks into it, however
    /// large it is. Nothing is left out in doubt: what cannot be read is an error.
    pub fn scan(&self, program: &Path) -> io::Result<Found> {
        let mut found = Found::default();
        let mut shipped = Vec::new();
        self.walk(program, "", &mut found.own, &mut shipped)?;
        for rel in shipped {
            if !self.is_shipped(program, &rel)? {
                found.edited.push(rel.into());
            }
        }
        found.own.sort();
        found.edited.sort();
        Ok(found)
    }

    fn walk(
        &self,
        program: &Path,
        dir: &str,
        own: &mut Vec<PathBuf>,
        shipped: &mut Vec<String>,
    ) -> io::Result<()> {
        for entry in std::fs::read_dir(program.join(dir))? {
            let entry = entry?;
            let name = entry.file_name();
            let kind = entry.file_type()?;
            let rel = match name.to_str() {
                Some(name) if dir.is_empty() => name.to_owned(),
                Some(name) => format!("{dir}/{name}"),
                None => {
                    own.push(Path::new(dir).join(name));
                    continue;
                }
            };
            if kind.is_dir() && self.dirs.contains(&rel) {
                self.walk(program, &rel, own, shipped)?;
            } else if kind.is_dir() && name == CACHE {
                for entry in std::fs::read_dir(entry.path())? {
                    let name = entry?.file_name();
                    if !is_bytecode(&name.to_string_lossy()) {
                        own.push(Path::new(&rel).join(name));
                    }
                }
            } else if kind.is_file() && self.files.contains_key(&rel) {
                shipped.push(rel);
            } else if !(kind.is_file() && BY_NAME.contains(&rel.as_str())) {
                own.push(rel.into());
            }
        }
        Ok(())
    }

    fn is_shipped(&self, program: &Path, rel: &str) -> io::Result<bool> {
        let hash = content(&program.join(rel))?;
        Ok(self.files.get(rel).is_some_and(|h| h.contains(&hash)))
    }

    /// Deletes from `program` what Graft shipped and what Python cached, then `program` itself. Only a file this
    /// list knows and the folders that are empty go; true when nothing is left.
    pub fn clean(&self, program: &Path) -> bool {
        self.clean_dir(program, "");
        !program.exists()
    }

    fn clean_dir(&self, program: &Path, dir: &str) {
        let here = program.join(dir);
        for entry in std::fs::read_dir(&here).into_iter().flatten().flatten() {
            let (Ok(kind), Ok(name)) = (entry.file_type(), entry.file_name().into_string()) else {
                continue;
            };
            let rel = match dir {
                "" => name.clone(),
                _ => format!("{dir}/{name}"),
            };
            if kind.is_dir() && (self.dirs.contains(&rel) || name == CACHE) {
                self.clean_dir(program, &rel);
            } else if kind.is_file()
                && (BY_NAME.contains(&rel.as_str())
                    || here.ends_with(CACHE) && is_bytecode(&name)
                    || self.files.contains_key(&rel)
                        && self.is_shipped(program, &rel).is_ok_and(|yes| yes))
            {
                let _ = graft_types::fs_util::remove_file(&entry.path());
            }
        }
        // Fails, as it should, while anything is in it.
        let _ = std::fs::remove_dir(here);
    }

    /// The files Graft ships under `dir`, as paths in it.
    pub fn under<'a>(&'a self, dir: &str) -> impl Iterator<Item = &'a str> {
        let prefix = match dir {
            "" => String::new(),
            _ => format!("{dir}/"),
        };
        self.files
            .keys()
            .filter_map(move |f| f.strip_prefix(prefix.as_str()))
    }
}

/// Where Python keeps what it compiled.
const CACHE: &str = "__pycache__";

/// `x.cpython-312.pyc`, also while Python writes it (`….pyc.2231`).
fn is_bytecode(name: &str) -> bool {
    name.ends_with(".pyc") || name.contains(".pyc.")
}

/// The first 16 digits of the SHA-256 of a file without its carriage returns, as packaging/filelist.py has it.
pub(super) fn content(path: &Path) -> io::Result<String> {
    let mut bytes = graft_types::fs_util::retry_busy(|| std::fs::read(path))?;
    bytes.retain(|b| *b != b'\r');
    let mut hex = graft_types::fs_util::hex(&Sha256::digest(&bytes));
    hex.truncate(16);
    Ok(hex)
}

fn alphas() -> Files {
    parse(ALPHAS).unwrap_or_default()
}

fn parse(text: &str) -> Option<Files> {
    let mut lines = text.lines();
    let count: usize = lines.next()?.strip_prefix("graft files ")?.parse().ok()?;
    let mut files = Files::new();
    for line in lines {
        let (mut hashes, mut path) = (Vec::new(), line);
        while let Some((hash, rest)) = path.split_once(' ')
            && hash.len() == 16
            && hash.bytes().all(|b| b.is_ascii_hexdigit())
        {
            hashes.push(hash.to_owned());
            path = rest;
        }
        if hashes.is_empty() || path.is_empty() {
            return None;
        }
        files.insert(path.to_owned(), hashes);
    }
    // A list that was cut short would call Graft's own files the user's.
    (count > 0 && files.len() == count).then_some(files)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_alphas_have_a_list() {
        let files = alphas();
        assert!(files.len() > 1500);
        assert!(files["examples/README.md"].len() > 1);
    }

    #[test]
    fn a_list_that_was_cut_short_is_no_list() {
        assert!(parse("graft files 1\n0123456789abcdef a b.txt\n").is_some());
        assert!(parse("graft files 2\n0123456789abcdef a b.txt\n").is_none());
        assert!(parse("graft files 0\n").is_none());
        assert!(parse("").is_none());
    }
}
