//! Which files and folders a workflow may read. One that came from elsewhere reads only inside its own folder, and what
//! its user chose for it. Whether a path is inside is told from its text first: one that is not is never looked at on the
//! disk, so a path on a server is not contacted either. Links on the way are followed one by one under the same rule.

use crate::{fs_util, named_files};
use std::{
    collections::BTreeSet,
    ffi::OsString,
    path::{Component, Path, PathBuf},
};

/// The most links a path may lead through.
const LINKS: usize = 40;
/// The most entries of a folder that are looked at for links that lead out of it.
const ENTRIES: usize = 200_000;

/// What is said of a file that a workflow may not read, after its name.
pub const OUTSIDE: &str = "lies outside the folder of this workflow, which came from elsewhere. Locate it to let the workflow read it";
/// The same of a file inside that names one outside (a material its maps, a scene its pictures).
pub const NAMES_OUTSIDE: &str = "names a file outside the folder of this workflow, which came from elsewhere. Locate it to let the workflow read both";

/// What a workflow that came from elsewhere may read.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Reach {
    /// The folders and files, each as it was named and as it is called with its links followed.
    places: BTreeSet<PathBuf>,
}

impl Reach {
    /// `folder`: the one the workflow's file lies in (none for a workflow without a file). `chosen`: files and folders its
    /// user chose for it.
    pub fn new(folder: Option<&Path>, chosen: impl IntoIterator<Item = PathBuf>) -> Self {
        let mut places = BTreeSet::new();
        if let Some(folder) = folder.filter(|f| f.is_absolute()) {
            places.insert(plain(folder));
            places.extend(fs_util::canonicalize(folder));
        }
        Self { places }.with(chosen)
    }

    /// The same, with more files and folders chosen.
    pub fn with(mut self, chosen: impl IntoIterator<Item = PathBuf>) -> Self {
        let chosen = chosen.into_iter().filter(|p| p.is_absolute());
        self.places.extend(chosen.map(|p| plain(&p)));
        self
    }

    /// Whether the text at this input names a file or folder that may not be read. `folder`: where relative ones are.
    pub fn refuses(
        &self,
        spec: &crate::NodeSpec,
        port: &crate::PortName,
        text: &str,
        folder: Option<&Path>,
    ) -> bool {
        let whole = reads_path(spec, port);
        if !whole && !(names_font(spec, port) && font_path(text)) {
            return false;
        }
        let Some(path) = crate::folder::typed(text) else {
            return false;
        };
        let path = match folder {
            Some(folder) => folder.join(path),
            None => path,
        };
        match whole {
            true => !self.allows_folder(&path),
            false => !self.allows(&path),
        }
    }

    /// Whether the text of the path alone puts it inside. The disk is not asked.
    pub fn names(&self, path: &Path) -> bool {
        path.is_absolute() && {
            let path = plain(path);
            self.places.iter().any(|place| within(place, &path))
        }
    }

    /// Whether the workflow may read this file, its links followed, and the files it names itself. One that is not there is
    /// inside when its path is.
    pub fn allows(&self, path: &Path) -> bool {
        self.followed(path).is_some() && self.named_outside(path).is_empty()
    }

    /// Whether the file lies inside, its links followed, whatever it names itself.
    pub fn holds(&self, path: &Path) -> bool {
        self.followed(path).is_some()
    }

    /// Why [`Self::allows`] says no, after the name of the file.
    pub fn why_not(&self, path: &Path) -> &'static str {
        match self.followed(path) {
            Some(_) => NAMES_OUTSIDE,
            None => OUTSIDE,
        }
    }

    /// Whether its user chose this very file: it is read with all it names.
    pub fn chose(&self, path: &Path) -> bool {
        self.places.contains(&plain(path))
    }

    /// The files named in the file at `path` (a material, a glTF, GLB, OBJ or MTL file) that the workflow may not read, and
    /// those named in them. None of them is looked at.
    pub fn named_outside(&self, path: &Path) -> Vec<PathBuf> {
        let (mut open, mut seen) = (vec![path.to_path_buf()], BTreeSet::new());
        let mut out = Vec::new();
        while let Some(file) = open.pop() {
            if self.chose(&file) || !seen.insert(file.clone()) {
                continue;
            }
            for named in named_files::named_in(&file).iter() {
                match self.followed(named) {
                    Some(_) => open.push(named.clone()),
                    None => out.push(named.clone()),
                }
            }
        }
        out.sort();
        out.dedup();
        out
    }

    /// [`Self::allows`] for a folder a node reads: nothing in it is a link that leads out.
    pub fn allows_folder(&self, folder: &Path) -> bool {
        let Some(start) = self.followed(folder) else {
            return false;
        };
        let (mut open, mut seen, mut count) = (vec![start], BTreeSet::new(), 0);
        while let Some(dir) = open.pop() {
            if !seen.insert(dir.clone()) {
                continue;
            }
            for entry in std::fs::read_dir(&dir).into_iter().flatten().flatten() {
                count += 1;
                let Ok(kind) = entry.file_type() else {
                    return false;
                };
                if count > ENTRIES {
                    return false;
                }
                if kind.is_symlink() {
                    match self.followed(&entry.path()) {
                        Some(to) => open.extend(to.is_dir().then_some(to)),
                        None => return false,
                    }
                } else if kind.is_dir() {
                    open.push(entry.path());
                }
            }
        }
        true
    }

    /// The path with its links followed; none when it, or a link on the way, leads out.
    fn followed(&self, path: &Path) -> Option<PathBuf> {
        let mut path = path.is_absolute().then(|| path.to_path_buf())?;
        // The places themselves are followed already, and what is above them is not looked at.
        for _ in 0..LINKS {
            let flat = plain(&path);
            let place = self.places.iter().filter(|place| within(place, &flat));
            let place = place.max_by_key(|place| place.components().count())?;
            // A `..` is taken back only after the links before it, as the system does.
            let rest = match path.components().any(|c| c == Component::ParentDir) {
                true => parts_after(place, &path)?,
                false => flat
                    .components()
                    .skip(place.components().count())
                    .map(part)
                    .collect(),
            };
            match self.step(place, rest)? {
                Step::Done(real) => return Some(real),
                Step::Link(next) => path = next,
            }
        }
        None
    }

    /// Goes from `place` along `rest` until the end or the first link.
    fn step(&self, place: &Path, rest: Vec<OsString>) -> Option<Step> {
        let mut at = place.to_path_buf();
        for (i, name) in rest.iter().enumerate() {
            if name == ".." {
                at.pop();
                if !self.names(&at) {
                    return None;
                }
                continue;
            }
            at.push(name);
            let Ok(about) = std::fs::symlink_metadata(&at) else {
                // Nothing there: the rest is only text.
                at.extend(&rest[i + 1..]);
                let at = plain(&at);
                return self.names(&at).then_some(Step::Done(at));
            };
            if about.file_type().is_symlink() {
                let to = fs_util::simplify(&std::fs::read_link(&at).ok()?);
                at.pop();
                let mut next = at.join(to);
                // What a link to a place beside leads to is judged before anything there is looked at.
                if !self.names(&next) {
                    return None;
                }
                next.extend(&rest[i + 1..]);
                return Some(Step::Link(next));
            }
        }
        Some(Step::Done(at))
    }
}

enum Step {
    Done(PathBuf),
    Link(PathBuf),
}

fn part(c: Component<'_>) -> OsString {
    c.as_os_str().to_owned()
}

/// The parts of `path` after `place`, its `..` kept; none when they go above it before they come back.
fn parts_after(place: &Path, path: &Path) -> Option<Vec<OsString>> {
    let depth = place.components().count();
    let parts: Vec<Component<'_>> = path
        .components()
        .filter(|c| *c != Component::CurDir)
        .collect();
    let head: PathBuf = parts.iter().take(depth).collect();
    (within(place, &head) && !head.components().any(|c| c == Component::ParentDir))
        .then(|| parts[depth..].iter().map(|c| part(*c)).collect())
}

/// `path` without `.` and `..`, from its text alone.
fn plain(path: &Path) -> PathBuf {
    let mut out = PathBuf::new();
    for part in path.components() {
        match part {
            Component::CurDir => {}
            Component::ParentDir => drop(out.pop()),
            part => out.push(part),
        }
    }
    out
}

/// Whether `path` is `place` or lies in it (Windows does not tell upper and lower case apart).
fn within(place: &Path, path: &Path) -> bool {
    if !cfg!(windows) {
        return path.starts_with(place);
    }
    let lower = |p: &Path| -> Vec<String> {
        (fs_util::simplify(p).components())
            .map(|c| c.as_os_str().to_string_lossy().to_lowercase())
            .collect()
    };
    lower(path).starts_with(&lower(place))
}

/// Whether an input takes the path of a file or folder that the node reads, as a text. A `File` input is told by its type.
pub fn reads_path(spec: &crate::NodeSpec, port: &crate::PortName) -> bool {
    let Some(port) = spec.input_port(port).filter(|_| !spec.output_node) else {
        return false;
    };
    let text = matches!(port.ty.concrete(), Some(crate::Type::String));
    let name = port.name.base();
    text && (matches!(port.widget, Some(crate::WidgetHint::Folder {}))
        || matches!(name, "folder" | "directory" | "dir")
        || ["_folder", "_dir", "_directory", "_path"]
            .iter()
            .any(|end| name.ends_with(end)))
}

/// Whether an input takes the name of a font, or the path of one.
pub fn names_font(spec: &crate::NodeSpec, port: &crate::PortName) -> bool {
    spec.input_port(port).is_some_and(|p| {
        matches!(p.ty.concrete(), Some(crate::Type::String)) && p.name.base() == "font"
    })
}

/// A text of a [`names_font`] input that is a path and no name.
pub fn font_path(text: &str) -> bool {
    text.contains(['/', '\\'])
        || text.starts_with('~')
        || crate::FileRef::is_absolute_anywhere(text)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;

    struct Dir(PathBuf);

    impl Dir {
        fn new(name: &str) -> Self {
            let dir =
                std::env::temp_dir().join(format!("graft-reach-{name}-{}", std::process::id()));
            let _ = fs::remove_dir_all(&dir);
            for inside in ["flows/inputs", "flows-too", "private"] {
                fs::create_dir_all(dir.join(inside)).unwrap();
            }
            for file in ["flows/inputs/a.png", "flows-too/b.png", "private/key.txt"] {
                fs::write(dir.join(file), "x").unwrap();
            }
            Self(fs_util::canonicalize(&dir).unwrap())
        }

        fn at(&self, path: &str) -> PathBuf {
            self.0.join(path)
        }
    }

    impl Drop for Dir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    #[test]
    fn only_the_folder_and_what_was_chosen_is_inside() {
        let dir = Dir::new("text");
        let reach = Reach::new(Some(&dir.at("flows")), [dir.at("private/key.txt")]);
        for inside in [
            "flows/inputs/a.png",
            "flows/inputs",
            "flows/not-there.png",
            "flows/inputs/../inputs/a.png",
            "private/key.txt",
        ] {
            assert!(reach.allows(&dir.at(inside)), "{inside}");
        }
        for outside in [
            "flows-too/b.png",
            "flows/../flows-too/b.png",
            "flows/../private/other.txt",
            "private",
            "private/other.txt",
        ] {
            assert!(!reach.allows(&dir.at(outside)), "{outside}");
        }
        for path in ["//server/share/a.png", "a.png", "../a.png", ""] {
            assert!(!reach.allows(Path::new(path)), "{path}");
        }
        assert!(!Reach::new(None, []).allows(&dir.at("flows/inputs/a.png")));
    }

    #[cfg(unix)]
    #[test]
    fn links_are_followed_before_it_is_decided() {
        use std::os::unix::fs::symlink;
        let dir = Dir::new("links");
        let reach = Reach::new(Some(&dir.at("flows")), []);
        symlink(dir.at("private"), dir.at("flows/out")).unwrap();
        symlink("../private/key.txt", dir.at("flows/up.txt")).unwrap();
        symlink("inputs/a.png", dir.at("flows/in.png")).unwrap();
        symlink("in.png", dir.at("flows/twice.png")).unwrap();
        symlink("round.png", dir.at("flows/round.png")).unwrap();
        for inside in ["flows/in.png", "flows/twice.png"] {
            assert!(reach.allows(&dir.at(inside)), "{inside}");
        }
        for outside in [
            "flows/out/key.txt",
            "flows/out",
            "flows/up.txt",
            "flows/round.png",
            "flows/out/../../private/key.txt",
        ] {
            assert!(!reach.allows(&dir.at(outside)), "{outside}");
        }
        // A folder is read whole: one link out of it is enough.
        assert!(reach.allows_folder(&dir.at("flows/inputs")));
        assert!(!reach.allows_folder(&dir.at("flows")));
        // The folder itself may be reached by a link.
        symlink(dir.at("flows"), dir.at("short")).unwrap();
        let reach = Reach::new(Some(&dir.at("short")), []);
        for path in ["short/inputs/a.png", "flows/inputs/a.png"] {
            assert!(reach.allows(&dir.at(path)), "{path}");
        }
    }
}
