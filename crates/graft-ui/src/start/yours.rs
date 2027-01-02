//! The user's own templates as the window knows them: read off the UI thread, followed on disk, and what can be done to
//! one. The Start page and the Templates panel show the same list.

use gpui_kit::*;
use graft_core::EngineApi as _;
use graft_core::templates::own::{self, NotSaved, Own, OwnList};
use graft_core::trash_bin::{self, Bin};
use graft_graph::GraphDoc;
use graft_types::docfile;
use image::imageops;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use super::templates::needs_of;
use crate::actions::{OpenRecent, OpenTemplate};
use crate::bridge::{EngineBridge, Severity};
use crate::canvas::CanvasView;
use crate::dialog::form::{Field, Form, Problem};
use crate::dialog::{Ask, confirm};
use crate::file_dialog::{Purpose, open_files};
use crate::popup::Item;
use crate::snack;
use crate::viewer::item;
use crate::workflows::Watch;

/// A burst of changes on disk is read once.
const SETTLE: Duration = Duration::from_millis(150);
/// The longest side of the picture kept beside a template: a card on a screen with two pixels a point.
const SIDE: u32 = 720;

pub(crate) struct Yours {
    bridge: Entity<EngineBridge>,
    canvas: Option<WeakEntity<CanvasView>>,
    /// Where they are; none without an engine.
    dir: Option<PathBuf>,
    list: Arc<OwnList>,
    bin: Bin,
    watch: Option<Watch>,
    /// A picture changed in its place: the list is another one though it reads the same.
    redrawn: bool,
    /// The newest read: an older one that ends later is dropped.
    reads: u64,
}

struct The(Entity<Yours>);

impl Global for The {}

/// Those of the window's engine.
pub(crate) fn of(bridge: &Entity<EngineBridge>, cx: &mut App) -> Entity<Yours> {
    if let Some(The(yours)) = cx.try_global::<The>()
        && yours.read(cx).bridge == *bridge
    {
        return yours.clone();
    }
    let yours = cx.new(|cx| Yours::new(bridge.clone(), cx));
    cx.set_global(The(yours.clone()));
    yours
}

/// A picture of its own for a template: small, and a PNG whatever it was.
pub(super) struct Small {
    pub png: Vec<u8>,
    pub image: Arc<RenderImage>,
}

pub(super) fn small(path: &Path) -> Result<Small, String> {
    let whole = item::decode_rgba(path)?;
    let (w, h) = whole.dimensions();
    let scale = (SIDE as f32 / w.max(h).max(1) as f32).min(1.0);
    let side = |length: u32| ((length as f32 * scale) as u32).max(1);
    let small = imageops::thumbnail(&whole, side(w), side(h));
    let mut png = std::io::Cursor::new(Vec::new());
    small
        .write_to(&mut png, image::ImageFormat::Png)
        .map_err(|e| e.to_string())?;
    let image = item::render_image(&small);
    Ok(Small {
        png: png.into_inner(),
        image,
    })
}

/// What the preview tab knows a template by. It counts as another one once its file changed.
pub(crate) fn key(own: &Own) -> String {
    let at = own.saved.duration_since(UNIX_EPOCH).unwrap_or_default();
    format!("{}@{}", own.name(), at.as_millis())
}

/// The lower-case text a search looks in: the name, the description, the tags, the models and their files.
pub(crate) fn words(own: &Own) -> String {
    let needs = needs_of(&own.models).join(" ");
    let (tags, files) = (own.tags.join(" "), own.files.join(" "));
    let text = format!("{} {} {tags} {needs} {files}", own.title, own.description);
    text.to_lowercase()
}

impl Yours {
    fn new(bridge: Entity<EngineBridge>, cx: &mut Context<Self>) -> Self {
        let dir = bridge.read(cx).engine().and_then(|e| e.templates_folder());
        // No test fills the trash of the person who runs it.
        let bin = match dir.as_deref().and_then(Path::parent) {
            Some(data) if cfg!(test) => Bin::Folder(data.join("test-trash")),
            _ => Bin::System,
        };
        let mut yours = Self {
            bridge,
            canvas: None,
            dir,
            list: Arc::default(),
            bin,
            watch: None,
            redrawn: false,
            reads: 0,
        };
        yours.reload(cx);
        yours
    }

    #[cfg(test)]
    pub(super) fn know(&mut self, list: OwnList, cx: &mut Context<Self>) {
        self.list = Arc::new(list);
        cx.notify();
    }

    pub fn attach(&mut self, canvas: &Entity<CanvasView>) {
        self.canvas = Some(canvas.downgrade());
    }

    pub fn list(&self) -> &Arc<OwnList> {
        &self.list
    }

    pub fn is_empty(&self) -> bool {
        self.list.templates.is_empty() && self.list.broken.is_empty()
    }

    pub fn dir(&self) -> Option<&Path> {
        self.dir.as_deref()
    }

    pub fn holds(&self, path: &Path) -> bool {
        self.dir.as_deref().is_some_and(|dir| own::is_in(dir, path))
    }

    /// Reads the folder again. It is made when it is not there, so that a file can be put into it.
    pub fn reload(&mut self, cx: &mut Context<Self>) {
        let Some(dir) = self.dir.clone() else {
            return;
        };
        self.follow(&dir, cx);
        self.reads += 1;
        let read = self.reads;
        let found = cx.background_executor().spawn(async move { own::list(&dir) });
        cx.spawn(async move |this, cx| {
            let found = found.await;
            this.update(cx, |this, cx| {
                if this.reads == read && (*this.list != found || std::mem::take(&mut this.redrawn)) {
                    this.list = Arc::new(found);
                    cx.notify();
                }
            })
            .ok();
        })
        .detach();
    }

    fn follow(&mut self, dir: &Path, cx: &mut Context<Self>) {
        // The tests read by hand: the watcher's own thread would make them depend on time.
        if cfg!(test) || (self.watch.is_some() && dir.is_dir()) {
            return;
        }
        if let Err(e) = std::fs::create_dir_all(dir) {
            tracing::warn!("no folder for templates: {e}");
            return;
        }
        let (tx, changes) = async_channel::bounded(1);
        let changed = move || {
            tx.try_send(()).ok();
        };
        self.watch = Watch::of_folder(dir, changed);
        cx.spawn(async move |this, cx| {
            while changes.recv().await.is_ok() {
                cx.background_executor().timer(SETTLE).await;
                let _ = changes.try_recv();
                if this.update(cx, |this, cx| this.reload(cx)).is_err() {
                    break;
                }
            }
        })
        .detach();
    }

    /// A new document from one, its open model slots filled as for any template.
    pub fn new_document(&self, own: &Own, cx: &App) -> Result<GraphDoc, String> {
        let mut graph = own
            .new_document()
            .map_err(|e| format!("Could not open the template “{}”: {e}", own.title))?;
        if let Some(engine) = self.bridge.read(cx).engine() {
            let models = engine.models().list(&graft_registry::ModelQuery::default());
            graft_registry::fill_open_slots(&mut graph, &models);
        }
        Ok(graph)
    }

    /// Saves a template off the UI thread; the picture is a PNG.
    pub fn save(
        &self,
        name: String,
        graph: GraphDoc,
        picture: Option<Vec<u8>>,
        replace: bool,
        cx: &App,
    ) -> Task<Result<PathBuf, NotSaved>> {
        let (Some(dir), bin) = (self.dir.clone(), self.bin.clone()) else {
            return Task::ready(Err(NotSaved::Failed("Graft's engine does not run".into())));
        };
        cx.background_executor().spawn(async move {
            own::save(&dir, &name, &graph, picture.as_deref(), replace, &bin)
        })
    }

    fn find(&self, path: &Path) -> Option<Own> {
        self.list.templates.iter().find(|t| t.path == path).cloned()
    }

    /// Another name, and what it says of itself.
    fn describe(&mut self, old: &Own, name: &str, about: &str, cx: &mut Context<Self>) -> Result<(), Problem> {
        let at_name = |why: String| Problem::at("name", why);
        let mut path = old.path.clone();
        if name != old.title {
            if let Some(why) = own::name_problem(name) {
                return Err(at_name(why));
            }
            let dir = self.dir.as_deref().unwrap_or(Path::new(""));
            if own::taken(dir, name).is_some_and(|there| there != path) {
                return Err(at_name(format!("You have a template called “{name}” already.")));
            }
            let canvas = self.canvas.as_ref().and_then(WeakEntity::upgrade);
            let canvas = canvas.ok_or_else(|| Problem::of("The window is closing."))?;
            let to = docfile::renamed(&path, name);
            canvas
                .update(cx, |c, cx| c.move_files(&path, &to, cx))
                .map_err(at_name)?;
            path = docfile::canonical(to);
        }
        let done = own::describe(&path, about).map_err(Problem::of);
        if done.is_ok()
            && let Some(canvas) = self.canvas.as_ref().and_then(WeakEntity::upgrade)
        {
            canvas.update(cx, |c, cx| c.template_described(&path, about, cx));
        }
        self.reload(cx);
        done
    }
}

fn say(severity: Severity, text: String, cx: &mut App) {
    snack::show(severity, text, Vec::new(), cx);
}

/// Opens one as a new workflow in the window.
pub(crate) fn open(yours: &Entity<Yours>, own: &Own, preview: bool, window: &mut Window, cx: &mut App) {
    match yours.read(cx).new_document(own, cx) {
        Ok(graph) => {
            let (graph, name) = (Arc::new(graph), key(own));
            let action = OpenTemplate { graph, name, preview };
            window.dispatch_action(Box::new(action), cx);
        }
        Err(e) => say(Severity::Error, e, cx),
    }
}

/// The right-click menu of one; `open` is what a double click on it does.
pub(crate) fn menu(yours: &Entity<Yours>, own: &Own, open: impl Fn(&mut Window, &mut App) + 'static) -> Vec<Item> {
    let item = |label: &str, run: fn(&Entity<Yours>, &Own, &mut Window, &mut App)| {
        let (yours, own) = (yours.clone(), own.clone());
        Item::new(label.to_owned(), move |window, cx| run(&yours, &own, window, cx))
    };
    let mut items = vec![
        Item::new("Open", open),
        item("Edit Template", |_, own, window, cx| {
            let path = own.path.clone();
            window.dispatch_action(Box::new(OpenRecent { path }), cx)
        }),
        Item::separator(),
        item("Rename and Description…", details).keys("F2"),
        item("Change Picture…", |yours, own, window, cx| {
            choose_picture(yours, &own.path, window, cx)
        }),
    ];
    if own.picture.is_some() {
        items.push(item("Remove Picture", |yours, own, _, cx| {
            set_picture(yours, own.path.clone(), None, cx)
        }));
    }
    items.push(Item::separator());
    items.extend(file_items(yours, &own.path, &own.title));
    items
}

/// What can be done to a file there, a template or not.
pub(crate) fn file_items(yours: &Entity<Yours>, path: &Path, title: &str) -> Vec<Item> {
    let (shown, yours, path, title) = (path.to_path_buf(), yours.clone(), path.to_path_buf(), title.to_owned());
    vec![
        Item::new("Show in Folder", move |_, cx| cx.reveal_path(&shown)),
        Item::new("Move to Trash", move |window, cx| {
            ask_trash(&yours, &path, &title, window, cx)
        })
        .keys("Del"),
    ]
}

/// Rename and Description.
pub(crate) fn details(yours: &Entity<Yours>, own: &Own, window: &mut Window, cx: &mut App) {
    let (yours, own) = (yours.clone(), own.clone());
    Form::new("Rename and Description")
        .field(Field::new("name", "Name").value(own.title.clone()))
        .field(
            Field::new("about", "Description")
                .hint("What it is for (optional)")
                .value(own.description.clone()),
        )
        .open(window, cx, move |values, _, cx| {
            let (name, about) = (values.text("name").to_owned(), values.text("about").to_owned());
            Task::ready(yours.update(cx, |y, cx| y.describe(&own, &name, &about, cx)))
        });
}

fn choose_picture(yours: &Entity<Yours>, path: &Path, window: &mut Window, cx: &mut App) {
    let chosen = picture_file(cx);
    let (yours, path) = (yours.clone(), path.to_path_buf());
    window
        .spawn(cx, async move |cx| {
            if let Some(picture) = chosen.await {
                cx.update(|_, cx| set_picture(&yours, path, Some(picture), cx)).ok();
            }
        })
        .detach();
}

/// Asks for the file of a picture.
pub(super) fn picture_file(cx: &mut App) -> Task<Option<PathBuf>> {
    let dir = crate::assets_tab::start_dir(cx);
    let chosen = open_files(
        Purpose::OpenMedia(crate::media::MediaKind::Image),
        false,
        &dir,
        cx,
    );
    cx.spawn(async move |_| chosen.await?.into_iter().next())
}

pub(crate) fn set_picture(yours: &Entity<Yours>, path: PathBuf, picture: Option<PathBuf>, cx: &mut App) {
    let bin = yours.read(cx).bin.clone();
    let done = cx.background_executor().spawn(async move {
        let png = match &picture {
            Some(from) => Some(small(from).map_err(|e| format!("Graft cannot read this picture: {e}"))?.png),
            None => None,
        };
        own::set_picture(&path, png.as_deref(), &bin)
            .map_err(|e| format!("Could not change the picture: {e}"))
    });
    let yours = yours.downgrade();
    cx.spawn(async move |cx| {
        let done = done.await;
        cx.update(|cx| {
            if let Err(e) = done {
                say(Severity::Error, e, cx);
            }
            yours
                .update(cx, |y, cx| {
                    y.redrawn = true;
                    y.reload(cx)
                })
                .ok();
        });
    })
    .detach();
}

/// Asks, then moves the file and its picture to the trash, with Undo where the system can bring them back.
pub(crate) fn ask_trash(yours: &Entity<Yours>, path: &Path, title: &str, window: &mut Window, cx: &mut App) {
    let undo = match trash_bin::UNDO {
        true => "Undo brings it back.",
        false => "You can take it out of the trash again.",
    };
    let ask = Ask::new(format!("Move “{title}” to the trash?"), "Move to Trash")
        .text(format!("The template goes, with its picture. Workflows made from it stay. {undo}"));
    let (yours, path, title) = (yours.clone(), path.to_path_buf(), title.to_owned());
    confirm(ask, window, cx, move |_, cx| trash(&yours, path, title, cx));
}

fn trash(yours: &Entity<Yours>, path: PathBuf, title: String, cx: &mut App) {
    let (bin, gone) = (yours.read(cx).bin.clone(), path.clone());
    let done = cx.background_executor().spawn(async move { own::trash(&gone, &bin) });
    let yours = yours.clone();
    cx.spawn(async move |cx| {
        let done = done.await;
        cx.update(|cx| {
            match done {
                Ok(trashed) => {
                    let canvas = yours.read(cx).canvas.as_ref().and_then(WeakEntity::upgrade);
                    if let Some(canvas) = canvas {
                        canvas.update(cx, |c, cx| c.files_trashed(&path, cx));
                    }
                    let back = yours.clone();
                    let undo = snack::Action::new("Undo", move |_, cx| {
                        let bin = back.read(cx).bin.clone();
                        if let Err(e) = own::restore(&trashed, &bin) {
                            say(Severity::Error, format!("Could not bring it back: {e}"), cx);
                        }
                        back.update(cx, |y, cx| y.reload(cx));
                    });
                    let acts = trash_bin::UNDO.then_some(undo).into_iter().collect();
                    snack::show(Severity::Info, format!("Moved “{title}” to the trash."), acts, cx);
                }
                Err(e) => say(Severity::Error, format!("Could not move “{title}” to the trash: {e}"), cx),
            }
            yours.update(cx, |y, cx| y.reload(cx));
        });
    })
    .detach();
}

/// The template was saved: says so, with a way to open it.
pub(super) fn saved(yours: &Entity<Yours>, path: PathBuf, title: &str, cx: &mut App) {
    yours.update(cx, |y, cx| y.reload(cx));
    let own = yours.clone();
    let open_it = snack::Action::new("Open", move |window, cx| {
        let known = own.read(cx).find(&path);
        // Said before the folder was read again.
        let it = known.unwrap_or_else(|| Own {
            title: docfile::stem(&path).unwrap_or_default(),
            path: path.clone(),
            description: String::new(),
            tags: Vec::new(),
            models: Vec::new(),
            files: Vec::new(),
            picture: None,
            saved: SystemTime::now(),
        });
        open(&own, &it, false, window, cx);
    });
    snack::show(Severity::Info, format!("Saved the template “{title}”."), vec![open_it], cx);
}
