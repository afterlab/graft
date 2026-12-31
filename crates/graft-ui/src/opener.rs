//! Opens a result with the system's default app: a double click on a thumbnail, on the large preview, on a node's result
//! and on a result in the Queue all end here, and so do the menu item and the shortcut. A file that is gone, or that
//! no app opens, is said with a way to its folder; a preview that Graft deletes later is said with Save.

use gpui_kit::*;
use graft_tokens as tk;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use crate::bridge::Severity;
use crate::file_dialog::{self, Purpose};
use crate::snack::{self, Action};
use crate::viewer::item;

/// The same file again within this time is the end of a run of quick clicks, not a new wish.
const AGAIN: Duration = Duration::from_millis(800);

/// Why the system did not open a file.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Refused {
    /// No app on this computer opens this kind of file.
    NoApp,
    /// There is nothing that opens files for other programs (no xdg-open).
    #[cfg_attr(not(target_os = "linux"), allow(dead_code))]
    NoOpener,
}

#[derive(Default)]
struct Opened {
    /// The folder of the temporary files: what lies in it goes away.
    temp: Option<PathBuf>,
    /// Temporary files opened in another app: they stay while Graft runs.
    held: Vec<PathBuf>,
    last: Option<(PathBuf, Instant)>,
    /// Told whenever `held` grows.
    hold: Option<Hold>,
}

/// Tells the engine which temporary files must stay.
pub type Hold = std::rc::Rc<dyn Fn(&[PathBuf])>;

impl Global for Opened {}

/// Which folder holds the temporary files (none without an engine), and whom to tell about those that must stay.
pub fn install(temp: Option<PathBuf>, hold: Option<Hold>, cx: &mut App) {
    let opened = cx.default_global::<Opened>();
    (opened.temp, opened.hold) = (temp, hold);
}

/// Whether a click is the second of a double click at one place: no drag, no keys held, and not the third or fourth of a
/// row.
pub fn double(e: &ClickEvent) -> bool {
    let ClickEvent::Mouse(e) = e else {
        return false;
    };
    e.up.click_count == 2 && !e.up.modifiers.modified() && still(e.down.position, e.up.position)
}

/// Whether the pointer stayed where it was pressed.
pub fn still(down: Point<Pixels>, up: Point<Pixels>) -> bool {
    let d = up - down;
    f32::from(d.x).hypot(f32::from(d.y)) < tk::size(tk::Size::DragThreshold)
}

/// `picture` opens `path` on a double click (no path: a picture without a file of its own does nothing).
pub fn opens(picture: Stateful<Div>, path: Option<PathBuf>) -> Stateful<Div> {
    let Some(path) = path else { return picture };
    picture.on_click(move |e, _, cx| {
        if double(e) {
            cx.stop_propagation();
            open(&path, cx);
        }
    })
}

fn name_of(path: &Path) -> String {
    path.file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_default()
}

fn show_in_folder(path: PathBuf) -> Action {
    Action::new("Show in Folder", move |_, cx| reveal(&path, cx))
}

/// The file manager at `path`, or at the nearest folder that is still there.
fn reveal(path: &Path, cx: &App) {
    // Plain form: Explorer does not understand the `\\?\` form.
    match graft_types::fs_util::canonicalize(path) {
        Ok(path) => cx.reveal_path(&path),
        Err(_) => {
            if let Some(dir) = path.ancestors().find(|p| p.is_dir()) {
                cx.open_with_system(dir);
            }
        }
    }
}

/// Opens `path` with the system's app for it; a saved material opens its folder.
pub fn open(path: &Path, cx: &mut App) {
    let target = match path.parent() {
        Some(folder) if crate::media::material::load::is_material(path) => folder,
        _ => path,
    };
    // An absolute path, so a file name is never read as an option; the plain form, as the Windows shell opens no
    // path of the `\\?\` form.
    let Ok(target) = graft_types::fs_util::canonicalize(target) else {
        let text = format!("{} is no longer there.", name_of(path));
        return snack::show(
            Severity::Warn,
            text,
            vec![show_in_folder(path.to_path_buf())],
            cx,
        );
    };
    let opened = cx.default_global::<Opened>();
    if opened
        .last
        .as_ref()
        .is_some_and(|(p, at)| *p == target && at.elapsed() < AGAIN)
    {
        return;
    }
    opened.last = Some((target.clone(), Instant::now()));
    let temp = opened
        .temp
        .as_ref()
        .and_then(|t| graft_types::fs_util::canonicalize(t).ok());
    let temporary = temp.is_some_and(|t| target.starts_with(t));
    if temporary {
        if !opened.held.contains(&target) {
            opened.held.push(target.clone());
        }
        let (held, hold) = (opened.held.clone(), opened.hold.clone());
        if let Some(hold) = hold {
            hold(&held);
        }
        let source = path.to_path_buf();
        let save = Action::new("Save…", move |_, cx| save_copy(&source, cx));
        let text = format!(
            "{} is a temporary preview: it is deleted when Graft closes.",
            name_of(path)
        );
        snack::show(Severity::Info, text, vec![save], cx);
    }
    let answer = launch(target, cx);
    let path = path.to_path_buf();
    cx.spawn(async move |cx| {
        let Some(why) = answer.await else { return };
        cx.update(|cx| {
            let text = match (why, path.extension()) {
                (Refused::NoOpener, _) => {
                    "This system has no xdg-open, so Graft cannot open files in other apps."
                        .to_owned()
                }
                (_, Some(ext)) => format!(
                    "No app on this computer opens .{} files.",
                    ext.to_string_lossy().to_lowercase()
                ),
                (_, None) => format!("No app on this computer opens {}.", name_of(&path)),
            };
            snack::show(Severity::Warn, text, vec![show_in_folder(path)], cx);
        });
    })
    .detach();
}

/// Asks where to keep a file and copies it there, with what belongs to it (the maps of a material, an OBJ's parts).
pub fn save_copy(source: &Path, cx: &mut App) {
    let dir = std::env::var_os(if cfg!(windows) { "USERPROFILE" } else { "HOME" })
        .map(PathBuf::from)
        .unwrap_or_default();
    let chosen = file_dialog::save_file(Purpose::SaveCopy, &dir, &name_of(source), cx);
    let source = source.to_path_buf();
    cx.spawn(async move |cx| {
        let Some(mut to) = chosen.await else { return };
        if to.extension().is_none()
            && let Some(ext) = source.extension()
        {
            to.set_extension(ext);
        }
        let folder = to.clone();
        let done = cx
            .background_executor()
            .spawn(async move { copy_with_parts(&source, &to).map(|()| name_of(&to)) })
            .await;
        cx.update(|cx| match done {
            Ok(name) => snack::show(
                Severity::Info,
                format!("Saved {name}."),
                vec![show_in_folder(folder)],
                cx,
            ),
            Err(e) => snack::show(Severity::Error, format!("Not saved: {e}"), Vec::new(), cx),
        });
    })
    .detach();
}

fn copy_with_parts(from: &Path, to: &Path) -> std::io::Result<()> {
    if from != to {
        std::fs::copy(from, to)?;
    }
    let dir = to.parent().unwrap_or(Path::new(""));
    for part in item::output_files(from).into_iter().filter(|p| p.is_file()) {
        let beside = dir.join(part.file_name().unwrap_or_default());
        if beside != part {
            std::fs::copy(&part, beside)?;
        }
    }
    Ok(())
}

/// Hands `path` to the system; the answer is why it was refused, if it was.
#[cfg(not(test))]
fn launch(path: PathBuf, cx: &App) -> Task<Option<Refused>> {
    #[cfg(any(target_os = "linux", windows))]
    {
        let (tell, answer) = async_channel::bounded(1);
        // A thread of its own: xdg-open can stay for as long as the app it started.
        std::thread::spawn(move || {
            native::open(&path, &|why| {
                let _ = tell.try_send(why);
            });
        });
        cx.background_executor()
            .spawn(async move { answer.recv().await.ok().flatten() })
    }
    #[cfg(not(any(target_os = "linux", windows)))]
    {
        cx.open_with_system(&path);
        Task::ready(None)
    }
}

/// Whether xdg-open hands files to this desktop's own opener, which says itself when no app opens one. Elsewhere it ends
/// with a web browser, which offers to download the file.
#[cfg(target_os = "linux")]
fn has_opener(desktop: &str) -> bool {
    const OWN: [&str; 9] = [
        "GNOME",
        "KDE",
        "XFCE",
        "MATE",
        "LXDE",
        "LXQT",
        "CINNAMON",
        "DEEPIN",
        "ENLIGHTENMENT",
    ];
    let desktop = desktop.to_uppercase();
    OWN.iter().any(|name| desktop.contains(name))
}

#[cfg(all(target_os = "linux", not(test)))]
mod native {
    use super::{Refused, has_opener};
    use std::path::Path;
    use std::process::{Command, Stdio};
    use std::time::{Duration, Instant};

    /// A refusal comes within this time; what ends later is the app itself, closed by the person.
    const ANSWERS: Duration = Duration::from_secs(10);

    /// What xdg-mime answers; none when it cannot say.
    fn mime(query: &str, of: &std::ffi::OsStr) -> Option<String> {
        let out = Command::new("xdg-mime")
            .args(["query", query])
            .arg(of)
            .stdin(Stdio::null())
            .output()
            .ok()?;
        let text = String::from_utf8_lossy(&out.stdout).trim().to_owned();
        out.status.success().then_some(text)
    }

    /// No app is set for this kind of file, and the desktop would not say so.
    fn no_app(path: &Path) -> bool {
        if has_opener(&std::env::var("XDG_CURRENT_DESKTOP").unwrap_or_default()) {
            return false;
        }
        let kind = mime("filetype", path.as_os_str()).filter(|kind| !kind.is_empty());
        let app = kind.and_then(|kind| {
            let kind = kind.split(';').next().unwrap_or_default().to_owned();
            mime("default", kind.as_ref())
        });
        app.is_some_and(|app| app.is_empty())
    }

    pub fn open(path: &Path, tell: &dyn Fn(Option<Refused>)) {
        if no_app(path) {
            return tell(Some(Refused::NoApp));
        }
        let started = Command::new("xdg-open")
            .arg(path)
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn();
        let mut child = match started {
            Ok(child) => child,
            Err(e) => {
                tracing::warn!("xdg-open did not start: {e}");
                return tell(Some(Refused::NoOpener));
            }
        };
        let began = Instant::now();
        while began.elapsed() < ANSWERS {
            match child.try_wait() {
                // Its own codes: 2 no such file, 3 no app for it, 4 the app did not start.
                Ok(Some(status)) => {
                    return tell(matches!(status.code(), Some(2..=4)).then_some(Refused::NoApp));
                }
                Ok(None) => std::thread::sleep(Duration::from_millis(50)),
                Err(_) => break,
            }
        }
        tell(None);
        let _ = child.wait();
    }
}

#[cfg(all(windows, not(test)))]
mod native {
    use super::Refused;
    use std::path::Path;
    use windows::Win32::UI::{Shell::ShellExecuteW, WindowsAndMessaging::SW_SHOWDEFAULT};
    use windows::core::{HSTRING, w};

    pub fn open(path: &Path, tell: &dyn Fn(Option<Refused>)) {
        // SAFETY: the strings live until the call returns, and no window owns what is opened.
        let done = unsafe {
            ShellExecuteW(
                None,
                w!("open"),
                &HSTRING::from(path.as_os_str()),
                None,
                None,
                SW_SHOWDEFAULT,
            )
        };
        // Above 32 is success, whatever it is.
        tell((done.0 as isize <= 32).then_some(Refused::NoApp));
    }
}

#[cfg(test)]
thread_local! {
    static LAUNCHED: std::cell::RefCell<Vec<PathBuf>> = const { std::cell::RefCell::new(Vec::new()) };
    static ANSWER: std::cell::Cell<Option<Refused>> = const { std::cell::Cell::new(None) };
}

#[cfg(test)]
fn launch(path: PathBuf, _: &App) -> Task<Option<Refused>> {
    LAUNCHED.with(|l| l.borrow_mut().push(path));
    Task::ready(ANSWER.with(std::cell::Cell::get))
}

/// The next open of the same file is a new wish, however soon it comes, for the tests.
#[cfg(test)]
pub fn forget(cx: &mut App) {
    cx.default_global::<Opened>().last = None;
}

/// What was handed to the system since the last look, for the tests.
#[cfg(test)]
pub fn launched() -> Vec<PathBuf> {
    LAUNCHED.with(|l| std::mem::take(&mut *l.borrow_mut()))
}

#[cfg(test)]
mod tests {
    // By name: gpui's own `test` attribute comes with a glob import.
    use super::{ANSWER, Hold, Refused, copy_with_parts, double, install, launched, open, snack};
    use gpui_kit::{
        ClickEvent, Modifiers, MouseClickEvent, MouseDownEvent, MouseUpEvent, TestAppContext,
        point, px,
    };
    use std::path::PathBuf;

    fn dir(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("graft-opener-{name}-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        graft_types::fs_util::canonicalize(&dir).unwrap()
    }

    fn start(cx: &mut TestAppContext) {
        launched();
        ANSWER.with(|a| a.set(None));
        cx.update(gpui_kit::init);
    }

    #[gpui_kit::test]
    fn a_result_opens_once_and_what_is_gone_is_said(cx: &mut TestAppContext) {
        start(cx);
        let dir = dir("open");
        let file = dir.join("a b.png");
        std::fs::write(&file, b"x").unwrap();
        cx.update(|cx| {
            open(&file, cx);
            open(&file, cx);
        });
        assert_eq!(launched(), [file.clone()], "quick clicks open it once");
        cx.run_until_parked();
        assert_eq!(cx.update(|cx| snack::shown(cx)), None, "nothing to say");
        cx.update(|cx| open(&dir.join("gone.png"), cx));
        assert!(launched().is_empty());
        let (text, buttons) = cx.update(|cx| snack::shown(cx)).unwrap();
        assert!(text.contains("gone.png is no longer there"), "{text}");
        assert_eq!(buttons, ["Show in Folder"]);
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn desktops_with_an_opener_of_their_own() {
        for own in ["GNOME", "ubuntu:GNOME", "KDE", "X-Cinnamon", "LXQt"] {
            assert!(super::has_opener(own), "{own}");
        }
        for other in ["", "Hyprland", "sway:wlroots", "niri"] {
            assert!(!super::has_opener(other), "{other}");
        }
    }

    #[gpui_kit::test]
    fn a_kind_no_app_opens_is_said(cx: &mut TestAppContext) {
        start(cx);
        ANSWER.with(|a| a.set(Some(Refused::NoApp)));
        let dir = dir("noapp");
        let file = dir.join("scan.SPZ");
        std::fs::write(&file, b"x").unwrap();
        cx.update(|cx| open(&file, cx));
        cx.run_until_parked();
        let (text, buttons) = cx.update(|cx| snack::shown(cx)).unwrap();
        assert_eq!(
            (text.as_str(), buttons.len()),
            ("No app on this computer opens .spz files.", 1)
        );
        ANSWER.with(|a| a.set(Some(Refused::NoOpener)));
        let other = dir.join("other.png");
        std::fs::write(&other, b"x").unwrap();
        cx.update(|cx| open(&other, cx));
        cx.run_until_parked();
        assert!(
            cx.update(|cx| snack::shown(cx))
                .unwrap()
                .0
                .contains("no xdg-open")
        );
        ANSWER.with(|a| a.set(None));
        std::fs::remove_dir_all(dir).unwrap();
    }

    /// A preview opens too, is said to be temporary, and is on the list of files the clean-up leaves alone.
    #[gpui_kit::test]
    fn a_temporary_preview_opens_and_is_held(cx: &mut TestAppContext) {
        start(cx);
        let dir = dir("temp");
        let (temp, saved) = (dir.join("tmp/session-1/job"), dir.join("saved.png"));
        std::fs::create_dir_all(&temp).unwrap();
        let file = temp.join("preview.png");
        std::fs::write(&file, b"x").unwrap();
        std::fs::write(&saved, b"x").unwrap();
        let told = std::rc::Rc::new(std::cell::RefCell::new(Vec::new()));
        let hold: Hold = {
            let told = told.clone();
            std::rc::Rc::new(move |files: &[PathBuf]| *told.borrow_mut() = files.to_vec())
        };
        cx.update(|cx| {
            install(Some(dir.join("tmp")), Some(hold), cx);
            open(&saved, cx);
            assert_eq!(snack::shown(cx), None);
            open(&file, cx);
            let (text, buttons) = snack::shown(cx).unwrap();
            assert!(text.contains("temporary"), "{text}");
            assert_eq!(buttons, ["Save…"]);
        });
        assert_eq!(*told.borrow(), [file.clone()]);
        assert_eq!(launched(), [saved, file]);
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[gpui_kit::test]
    fn a_material_opens_its_folder(cx: &mut TestAppContext) {
        start(cx);
        let dir = dir("material");
        let json =
            crate::media::material::load::tests::material(&dir.join("brick_00001"), "opengl", &[]);
        cx.update(|cx| open(&json, cx));
        assert_eq!(launched(), [dir.join("brick_00001")]);
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn a_copy_takes_the_parts_along() {
        let dir = dir("copy");
        let to = dir.join("kept");
        std::fs::create_dir_all(&to).unwrap();
        for name in ["cup.obj", "cup.mtl", "cup_base_color.png"] {
            std::fs::write(dir.join(name), name).unwrap();
        }
        copy_with_parts(&dir.join("cup.obj"), &to.join("mug.obj")).unwrap();
        let mut names: Vec<_> = std::fs::read_dir(&to)
            .unwrap()
            .map(|f| f.unwrap().file_name().into_string().unwrap())
            .collect();
        names.sort();
        assert_eq!(names, ["cup.mtl", "cup_base_color.png", "mug.obj"]);
        std::fs::remove_dir_all(dir).unwrap();
    }

    /// Only the second press of a run counts, in one place and with no key held.
    #[test]
    fn a_double_click_is_two_presses_in_one_place() {
        let click = |count: usize, to: f32, keys: Modifiers| {
            ClickEvent::Mouse(MouseClickEvent {
                down: MouseDownEvent {
                    click_count: count,
                    position: point(px(10.0), px(10.0)),
                    ..Default::default()
                },
                up: MouseUpEvent {
                    click_count: count,
                    position: point(px(to), px(10.0)),
                    modifiers: keys,
                    ..Default::default()
                },
            })
        };
        let none = Modifiers::default();
        assert!(double(&click(2, 10.0, none)));
        for e in [
            click(1, 10.0, none),
            click(3, 10.0, none),
            click(4, 10.0, none),
            click(2, 60.0, none),
            click(2, 10.0, Modifiers::control()),
        ] {
            assert!(!double(&e), "{e:?}");
        }
        assert!(
            !double(&ClickEvent::default()),
            "Enter on a focused picture"
        );
    }
}
