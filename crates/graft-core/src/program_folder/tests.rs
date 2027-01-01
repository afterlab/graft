use super::*;
use crate::config::{Config, portable_root_of};
use std::fs;

/// An installed Graft as Velopack lays it out: `Update.exe` and `current` with a small program.
struct Install {
    root: PathBuf,
    place: Place,
}

const FOX: &str = "a fox";
const EXAMPLE: &str = r#"{"image": "input/fox.jpg"}"#;

pub(super) fn put(path: &Path, text: &str) {
    fs::create_dir_all(path.parent().unwrap()).unwrap();
    fs::write(path, text).unwrap();
}

pub(super) fn read(path: impl AsRef<Path>) -> String {
    fs::read_to_string(path.as_ref()).unwrap_or_else(|e| panic!("{}: {e}", path.as_ref().display()))
}

/// The files of a version, with the list of them unless it is an alpha.
fn program(dir: &Path, listed: bool) {
    let shipped = [
        ("examples/a.graft", EXAMPLE),
        ("examples/input/fox.jpg", FOX),
        ("python/graft-worker/w.py", "worker\r\n"),
        ("python/plugins/p/p.py", "pack"),
    ];
    let mut list = format!("graft files {}\n", shipped.len());
    for (path, text) in shipped {
        put(&dir.join(path), text);
        let hash = known::content(&dir.join(path)).unwrap();
        list += &format!("{hash} {path}\n");
    }
    for name in ["graft.exe", "sq.version"] {
        put(&dir.join(name), "any");
    }
    if listed {
        put(&dir.join(FILE_LIST), &list);
    }
    put(
        &dir.join("python/plugins/p/__pycache__/p.cpython-312.pyc"),
        "",
    );
}

impl Install {
    fn new(name: &str) -> Self {
        let base =
            std::env::temp_dir().join(format!("graft-program-{name}-{}", std::process::id()));
        let _ = fs::remove_dir_all(&base);
        let root = base.join("Graft");
        program(&root.join("current"), true);
        put(&root.join("Update.exe"), "");
        Self {
            place: Place::at(&root),
            root,
        }
    }

    fn current(&self, rel: &str) -> PathBuf {
        self.root.join("current").join(rel)
    }

    fn kept(&self, rel: &str) -> PathBuf {
        self.root.join(KEPT).join(rel)
    }

    /// The config file in the user's profile, and layers that read it.
    fn layers(&self) -> Layers {
        let file = self.root.with_file_name("config").join("config.toml");
        if !file.exists() {
            let data = self.root.with_file_name("data");
            put(&file, &format!("data_dir = {data:?}\n"));
        }
        Layers {
            user_file: Some(file),
            ..Default::default()
        }
    }

    fn start(&self) {
        self.place.at_start(|| self.layers());
    }

    /// What Update.exe does up to the hook: the old program is in a folder of the updater, the new one in its place.
    fn replace(&self) -> PathBuf {
        let old = self.root.join("packages/VelopackTemp/tmp_0123456789abcdef");
        fs::create_dir_all(old.parent().unwrap()).unwrap();
        fs::rename(self.root.join("current"), &old).unwrap();
        program(&self.root.join("current"), true);
        old
    }

    /// The hook, and then the updater deletes the old program.
    fn update(&self) {
        let old = self.replace();
        self.place
            .while_updating(&[self.root.join("packages/VelopackTemp")]);
        let _ = fs::remove_dir_all(old);
    }

    /// Only what Graft shipped is in the program's folder.
    fn clean(&self) -> bool {
        let known = Known::of(&self.place.program).unwrap();
        known.scan(&self.place.program).unwrap() == known::Found::default()
    }
}

impl Drop for Install {
    fn drop(&mut self) {
        if !std::thread::panicking() {
            let _ = fs::remove_dir_all(self.root.parent().unwrap());
        }
    }
}

#[test]
fn before_an_update_what_is_the_users_moves_out_and_graft_stays_whole() {
    let t = Install::new("moves");
    put(&t.current("notes.txt"), "notes");
    put(&t.current("workflows/deep/x.graft"), "x");
    put(&t.current("models/sdxl.safetensors"), "weights");
    put(&t.current("examples/mine.graft"), EXAMPLE);
    put(&t.current("python/plugins/mine/graft-plugin.json"), "{}");
    put(&t.current("examples/a.graft"), "edited");
    t.place.make_room().unwrap();
    for (file, text) in [
        ("notes.txt", "notes"),
        ("workflows/deep/x.graft", "x"),
        ("models/sdxl.safetensors", "weights"),
        ("examples/mine.graft", EXAMPLE),
        ("python/plugins/mine/graft-plugin.json", "{}"),
        ("examples/a.graft", "edited"),
        // The workflow saved beside the examples finds its picture.
        ("examples/input/fox.jpg", FOX),
    ] {
        assert_eq!(read(t.kept(file)), text, "{file}");
    }
    assert!(
        !t.kept("python/plugins/p").exists(),
        "Python's cache is not the user's"
    );
    // When the update fails the old version goes on: nothing it needs is gone.
    for file in [
        "examples/a.graft",
        "examples/input/fox.jpg",
        "python/graft-worker/w.py",
        "graft.exe",
    ] {
        assert!(t.current(file).is_file(), "{file}");
    }
    assert!(!t.current("workflows").exists() && !t.current("notes.txt").exists());
    // Again, as when that update failed and the user asks for it once more.
    t.place.make_room().unwrap();
    assert!(!t.kept("examples/a (2).graft").exists());
    t.update();
    assert!(!t.kept("examples/a (2).graft").exists());
    assert_eq!(read(t.kept("examples/a.graft")), "edited");
    assert!(t.clean());
}

#[test]
fn nothing_is_ever_written_over() {
    let t = Install::new("collide");
    put(&t.kept("workflows/x.graft"), "from before");
    put(&t.kept("models"), "a file");
    put(&t.current("workflows/x.graft"), "new");
    put(&t.current("workflows/y.graft"), "y");
    put(&t.current("models/m.safetensors"), "m");
    t.place.make_room().unwrap();
    assert_eq!(read(t.kept("workflows/x.graft")), "from before");
    assert_eq!(read(t.kept("workflows/x (2).graft")), "new");
    assert_eq!(read(t.kept("workflows/y.graft")), "y");
    assert_eq!(read(t.kept("models")), "a file");
    assert_eq!(read(t.kept("models (2)/m.safetensors")), "m");
}

#[test]
fn when_something_cannot_move_nothing_does_and_there_is_no_update() {
    let t = Install::new("blocked");
    put(&t.current("a.txt"), "a");
    put(&t.current("examples/mine.graft"), "mine");
    // Where the folder `examples` would have to be made.
    put(&t.kept("examples"), "in the way");
    let why = t.place.make_room().unwrap_err();
    assert!(why.contains("mine.graft"), "{why}");
    assert_eq!(read(t.current("a.txt")), "a");
    assert_eq!(read(t.current("examples/mine.graft")), "mine");
    assert!(!t.kept("a.txt").exists());
    // The app says it at the next start, once.
    t.start();
    assert_eq!(t.place.take_notice(), Some(why));
    assert_eq!(t.place.take_notice(), None);
}

#[cfg(windows)]
#[test]
fn a_file_another_program_has_open_is_named() {
    use std::os::windows::fs::OpenOptionsExt;
    let t = Install::new("open");
    put(&t.current("a.txt"), "a");
    let weights = t.current("models/deep/m.safetensors");
    put(&weights, "m");
    let open = fs::OpenOptions::new()
        .read(true)
        .share_mode(1)
        .open(&weights)
        .unwrap();
    let why = t.place.make_room().unwrap_err();
    assert!(why.contains("m.safetensors"), "{why}");
    assert_eq!(read(t.current("a.txt")), "a");
    drop(open);
    t.place.make_room().unwrap();
    assert_eq!(read(t.kept("models/deep/m.safetensors")), "m");
    assert!(t.clean());
}

#[test]
fn without_its_list_graft_touches_nothing_and_does_not_update() {
    let t = Install::new("no-list");
    put(&t.current("a.txt"), "a");
    for list in [
        None,
        Some("graft files 9\n0123456789abcdef python/graft-worker/w.py\n"),
    ] {
        match list {
            None => fs::remove_file(t.current(FILE_LIST)).unwrap(),
            Some(text) => put(&t.current(FILE_LIST), text),
        }
        assert_eq!(t.place.make_room(), Err(NO_LIST.to_owned()));
        assert_eq!(read(t.current("a.txt")), "a");
        assert!(!t.root.join(KEPT).exists());
    }
}

#[test]
fn a_move_that_was_cut_off_goes_on_at_the_next_start() {
    let t = Install::new("cut-off");
    let layers = t.layers();
    let config = layers.user_file.clone().unwrap();
    let out = t.current("out");
    put(
        &config,
        &format!("{}outputs_dir = {out:?}\n", read(&config)),
    );
    let step = |name: &str| Step {
        was: t.current(name),
        from: t.current(name),
        to: t.kept(name),
        stays: false,
    };
    // One of two was moved when the power went.
    put(&t.kept("out/1.png"), "1");
    put(&t.current("b.txt"), "b");
    let record = Record {
        todo: vec![step("out"), step("b.txt")],
        ..Default::default()
    };
    fs::create_dir_all(&t.place.state).unwrap();
    record.write(&t.place.state).unwrap();
    t.start();
    assert_eq!(read(t.kept("b.txt")), "b");
    assert!(!t.current("b.txt").exists());
    let (config, _) = Config::load_from(&layers).unwrap();
    assert_eq!(config.outputs_dir, t.kept("out"));
    let said = t.place.take_notice().unwrap();
    assert!(said.contains("out, b.txt") && said.contains(KEPT), "{said}");
    assert_eq!(t.place.take_notice(), None);
    assert!(!t.place.state.join(RECORD).exists());
}

#[test]
fn the_new_versions_hook_saves_what_is_in_the_old_folder() {
    let t = Install::new("hook");
    // An alpha: no list. Its own files are known by the ones that came with every alpha.
    fs::remove_dir_all(t.root.join("current")).unwrap();
    put(&t.current("graft.exe"), "");
    let licence = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../LICENSE");
    fs::copy(licence, t.current("LICENSE")).unwrap();
    put(&t.current("workflows/x.graft"), "x");
    put(&t.current("pictures/p.png"), "p");
    put(&t.current("examples/mine.graft"), "mine");
    t.update();
    assert_eq!(read(t.kept("workflows/x.graft")), "x");
    assert_eq!(read(t.kept("pictures/p.png")), "p");
    assert_eq!(read(t.kept("examples/mine.graft")), "mine");
    assert!(
        !t.kept("LICENSE").exists(),
        "Graft's own file is not the user's"
    );
    assert!(
        !t.place.state.join(PREVIOUS).exists(),
        "nothing of the old version is left"
    );
    assert!(t.clean());
    // A second update, from this version on.
    put(&t.current("later.txt"), "later");
    t.update();
    assert_eq!(read(t.kept("later.txt")), "later");
    assert_eq!(read(t.kept("workflows/x.graft")), "x");
}

#[test]
fn a_hook_that_was_cut_off_goes_on_at_the_next_start() {
    let t = Install::new("hook-cut-off");
    put(&t.current("notes.txt"), "notes");
    let old = t.replace();
    // It got as far as the first rename.
    fs::rename(old, t.place.state.join(PREVIOUS)).unwrap();
    t.start();
    assert_eq!(read(t.kept("notes.txt")), "notes");
    assert!(!t.place.state.join(PREVIOUS).exists());
}

#[test]
fn portable_mode_of_an_alpha_goes_on_after_the_update() {
    let t = Install::new("portable-hook");
    put(&t.current(PORTABLE_MARKER), "");
    let out = t.current("data/outputs");
    put(
        &t.current("config.toml"),
        &format!("# mine\noutputs_dir = {out:?} # here\n"),
    );
    put(&t.current("data/seeds"), "7");
    put(&t.current("data/e/abc/graft-env.json"), "{}");
    put(&t.current("workflows/x.graft"), "x");
    put(&t.current("notes.txt"), "notes");
    t.update();
    assert_eq!(
        portable_root_of(&t.current("graft.exe")).as_ref(),
        Some(&t.root)
    );
    assert_eq!(read(t.root.join("data/seeds")), "7");
    assert_eq!(read(t.root.join("workflows/x.graft")), "x");
    assert_eq!(read(t.kept("notes.txt")), "notes");
    let config = t.root.join("config.toml");
    let layers = Layers {
        user_file: Some(config.clone()),
        env: [("GRAFT_DATA_DIR".to_owned(), t.root.join("data").into())].into(),
        ..Default::default()
    };
    t.place.at_start(|| layers.clone());
    let text = read(config);
    assert!(text.starts_with("# mine\n") && text.ends_with(" # here\n"));
    let config: toml::Value = text.parse().unwrap();
    let out = config["outputs_dir"].as_str().unwrap();
    assert_eq!(Path::new(out), t.root.join("data/outputs"));
    // Built at another path: to be set up again.
    assert!(!t.root.join("data/e/abc/graft-env.json").exists());
}

/// 0.1.0 unpacked by hand over an alpha: portable mode is still in the program's folder at a normal start.
#[test]
fn portable_data_leaves_the_program_folder_at_the_start() {
    let t = Install::new("portable-start");
    put(&t.current(PORTABLE_MARKER), "");
    put(&t.current("data/seeds"), "7");
    let exe = t.current("graft.exe");
    assert_eq!(portable_root_of(&exe), Some(t.root.join("current")));
    // Never two sets of data in one: all of it stays, and there are no updates.
    put(&t.root.join("data/other"), "o");
    t.start();
    assert_eq!(read(t.current("data/seeds")), "7");
    assert_eq!(t.place.make_room(), Err(PORTABLE_STUCK.to_owned()));
    fs::remove_dir_all(t.root.join("data")).unwrap();
    t.start();
    assert_eq!(read(t.root.join("data/seeds")), "7");
    assert_eq!(portable_root_of(&exe).as_ref(), Some(&t.root));
    // A copy without an updater keeps it beside the program.
    let plain = Install::new("portable-plain");
    fs::remove_file(plain.root.join("Update.exe")).unwrap();
    put(&plain.current(PORTABLE_MARKER), "");
    plain.start();
    assert!(plain.current(PORTABLE_MARKER).is_file());
}

#[test]
fn settings_lists_and_links_follow() {
    let t = Install::new("settings");
    let layers = t.layers();
    let config = layers.user_file.clone().unwrap();
    put(&t.current("workflows/x.graft"), "x");
    put(&t.current("plugin/graft-plugin.json"), "{}");
    put(&t.current("pictures.png"), "p");
    put(&t.current("models/a/m.safetensors"), "m");
    let own = t.root.join("current");
    let text = format!(
        "{}# my folders\noutputs_dir = {own:?}\nplugin_dirs = [{:?}, \"/elsewhere\"]\n\n[[models.roots]]\npath = {:?} # big\nlayout = \"comfy\"\n",
        read(&config),
        t.current("plugin"),
        t.current("models/a"),
    );
    put(&config, &text);
    let data = t.root.with_file_name("data");
    let quoted = |p: &Path| serde_json::to_string(p).unwrap();
    let tabs = data.join("ui/tabs.json");
    let written = |x: &Path| format!("{{ \"z\": 1.50, \"a\": [{}, \"workflows\"] }}", quoted(x));
    put(&tabs, &written(&t.current("workflows/x.graft")));
    let recovery = data.join("recovery/a.recovery.json");
    put(&recovery, &written(&t.current("workflows/x.graft")));
    let hour_ago = std::time::SystemTime::now() - std::time::Duration::from_secs(3600);
    let file = fs::File::options().write(true).open(&recovery).unwrap();
    file.set_modified(hour_ago).unwrap();
    drop(file);
    fs::create_dir_all(data.join("plugins")).unwrap();
    let link = data.join("plugins/plugin");
    crate::local::link_dir(&t.current("plugin"), &link).unwrap();
    t.place.make_room().unwrap();
    t.start();
    // The time of a recovery file says whether the workflow was saved after it.
    let age = recovery.metadata().unwrap().modified().unwrap().elapsed();
    assert!(age.unwrap().as_secs() > 3000);
    assert_eq!(read(recovery), written(&t.kept("workflows/x.graft")));
    // Every other byte is as it was.
    assert_eq!(read(tabs), written(&t.kept("workflows/x.graft")));
    let expected = text
        .replace(
            &format!("{:?}", t.current("plugin")),
            &format!("{:?}", t.kept("plugin")),
        )
        .replace(
            &format!("{:?}", t.current("models/a")),
            &format!("{:?}", t.kept("models/a")),
        )
        .replace(&format!("{own:?}"), &format!("{:?}", t.root.join(KEPT)));
    let parsed = |text: &str| text.parse::<toml::Value>().unwrap();
    assert_eq!(parsed(&read(&config)), parsed(&expected));
    assert!(read(&config).contains("# my folders") && read(&config).contains("# big"));
    assert_eq!(read(link.join("graft-plugin.json")), "{}");
    assert!(link.symlink_metadata().unwrap().file_type().is_symlink());
}

#[cfg(windows)]
#[test]
fn a_windows_path_is_found_however_it_is_written() {
    let step = Step {
        was: r"C:\Graft\current\Out".into(),
        from: PathBuf::new(),
        to: r"C:\Graft\My files\Out".into(),
        stays: false,
    };
    let map = settings::Map::new(&[step]);
    let of = |text: &str| map.of(text);
    assert_eq!(
        of(r"c:\graft\CURRENT\out\A.png").unwrap(),
        r"C:\Graft\My files\Out\A.png"
    );
    assert_eq!(
        of("C:/Graft/current/Out/a").unwrap(),
        "C:/Graft/My files/Out/a"
    );
    assert_eq!(
        of(r"\\?\C:\Graft\current\Out").unwrap(),
        r"C:\Graft\My files\Out"
    );
    assert_eq!(of(r"C:\Graft\current\Outer"), None);
}

#[test]
fn setup_over_an_installed_graft_and_the_uninstaller_leave_the_users_files() {
    let t = Install::new("setup");
    put(&t.current("workflows/x.graft"), "x");
    put(&t.kept("before.txt"), "before");
    put(&t.root.join(PORTABLE_MARKER), "");
    put(&t.root.join("data/seeds"), "7");
    // Setup renames the install folder, installs, runs the hook, and deletes the old folder.
    let setup = |t: &Install| {
        let old = t.root.with_extension("AbCdEfGh01234567");
        fs::rename(&t.root, &old).unwrap();
        program(&t.root.join("current"), true);
        put(&t.root.join("Update.exe"), "");
        assert_eq!(replaced_by_setup(&t.root), std::slice::from_ref(&old));
        t.place.take_out(&old);
        fs::remove_dir_all(old).unwrap();
        t.start();
    };
    let all_there = |t: &Install| {
        assert_eq!(read(t.kept("workflows/x.graft")), "x");
        assert_eq!(read(t.kept("before.txt")), "before");
        assert_eq!(read(t.root.join("data/seeds")), "7");
        assert!(t.root.join(PORTABLE_MARKER).is_file());
        assert!(t.clean() && !outside(&t.root).unwrap().exists());
    };
    setup(&t);
    all_there(&t);
    setup(&t);
    all_there(&t);
    // The uninstaller, and Graft installed again some day.
    t.place.take_out(&t.root);
    fs::remove_dir_all(&t.root).unwrap();
    assert_eq!(
        read(outside(&t.root).unwrap().join("My files/before.txt")),
        "before"
    );
    program(&t.root.join("current"), true);
    put(&t.root.join("Update.exe"), "");
    t.start();
    all_there(&t);
    // Nothing of the user's: nothing is left behind.
    let empty = Install::new("setup-empty");
    empty.place.take_out(&empty.root);
    assert!(!outside(&empty.root).unwrap().exists());
}

#[test]
fn on_linux_the_folder_of_the_old_version_keeps_nothing_back() {
    let t = Install::new("linux");
    let share = t.root.join("share");
    let old = share.join("graft-app/0.1.0-alpha.7");
    program(&old, true);
    put(&old.join(".bundle"), "");
    put(&old.join("examples/mine.graft"), EXAMPLE);
    put(
        &share.join("graft/My files/examples/mine.graft"),
        "from before",
    );
    assert!(leave_version(&old, &share));
    assert!(!old.exists());
    let kept = share.join("graft/My files/examples");
    assert_eq!(read(kept.join("mine.graft")), "from before");
    assert_eq!(read(kept.join("mine (2).graft")), EXAMPLE);
    assert_eq!(read(kept.join("input/fox.jpg")), FOX);
    let place = Place::of_versions(&share);
    place.at_start(|| t.layers());
    assert!(place.take_notice().unwrap().contains("mine (2).graft"));
}
