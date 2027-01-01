//! Attachments: what the assistant can read, the tiles in the box and in a sent message, one of them large over the
//! window, and what the panel says while files are dragged over it.
//!
//! A picture goes to the model as a file, a text file as text in the message. Everything else is refused with a
//! sentence that says what to do instead: no model and no program behind the Assistant takes sound or video.

use crate::tip::Tooltip;
use gpui_kit::prelude::FluentBuilder as _;
use gpui_kit::*;
use graft_assistant::chats::{Draft, TextFile};
use graft_tokens as tk;
use std::path::{Path, PathBuf};

use super::panel::AssistantPanel;
use super::transcript;
use crate::icons::{Icon, icon};
use crate::theme::{self, StyledExt as _};
use crate::widgets::size_label;

// ---- what can be attached (pure) -----------------------------------------------------------------------------------

/// A file the assistant can read.
#[derive(Clone, Debug, PartialEq)]
pub enum Taken {
    Picture(PathBuf),
    Text(TextFile),
}

/// Why a file is not taken.
#[derive(Clone, Debug, PartialEq)]
pub struct Refused {
    pub says: String,
    /// A workflow: it can be opened instead.
    pub open: Option<PathBuf>,
}

fn ending(path: &Path) -> String {
    let ending = path.extension().unwrap_or_default();
    ending.to_string_lossy().to_lowercase()
}

/// What is known from the name alone: the sentence for a kind nothing here can read.
fn no_by_name(path: &Path) -> Option<&'static str> {
    if graft_types::docfile::is_workflow_file(path) {
        return Some("is a workflow. Open it, and the assistant works on it.");
    }
    Some(match ending(path).as_str() {
        "mp4" | "mov" | "mkv" | "webm" | "avi" | "m4v" | "mpg" | "mpeg" => {
            "is a video, and the assistant cannot watch one. Attach a frame of it."
        }
        "wav" | "mp3" | "flac" | "ogg" | "m4a" | "aac" | "opus" | "aiff" => {
            "is a sound, and the assistant cannot listen to one."
        }
        "glb" | "gltf" | "obj" | "ply" | "stl" | "spz" | "usd" | "usda" | "usdz" | "fbx" => {
            "is a 3D file, which the assistant cannot look at. Attach a picture of it."
        }
        "heic" | "heif" | "avif" | "jxl" | "psd" | "exr" | "ico" | "raw" | "dng" => {
            "is a kind of picture Graft cannot open. Save it as PNG or JPEG."
        }
        "pdf" | "doc" | "docx" | "odt" | "rtf" | "xls" | "xlsx" | "ppt" | "pptx" => {
            "is a document the assistant cannot read. Attach its text as .txt."
        }
        "zip" | "7z" | "rar" | "gz" | "tar" | "xz" => "is an archive. Attach the files in it.",
        "gguf" | "safetensors" | "ckpt" | "pt" | "pth" | "bin" => {
            "is a model file, not something to read."
        }
        _ => return None,
    })
}

/// Reads `path` as an attachment; `room` is how many bytes of text the message still takes.
pub fn take(path: &Path, room: usize) -> Result<Taken, Refused> {
    let name = super::composer::name_of(path);
    let no = |says: &str| Refused {
        says: format!("{name} {says}"),
        open: None,
    };
    if path.is_dir() {
        return Err(no("is a folder. Attach the files in it."));
    }
    if crate::import::is_image_path(path) {
        return Ok(Taken::Picture(path.to_owned()));
    }
    if let Some(says) = no_by_name(path) {
        let open = graft_types::docfile::is_workflow_file(path).then(|| path.to_owned());
        return Err(Refused { open, ..no(says) });
    }
    if room == 0 {
        return Err(no(
            "does not fit: the message holds as much text as it can.",
        ));
    }
    match TextFile::read(path, room) {
        Ok(Some(file)) => Ok(Taken::Text(file)),
        Ok(None) => Err(no(
            "is no picture and no text, so the assistant cannot read it.",
        )),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Err(no("is gone.")),
        Err(e) => Err(no(&format!("could not be opened: {e}"))),
    }
}

/// The files a pasted text is the list of: every line of it is a `file://` address. None for any other text.
pub fn files_of(text: &str) -> Vec<PathBuf> {
    let lines = text.lines().map(str::trim).filter(|l| !l.is_empty());
    let file = |line: &str| {
        let address = url::Url::parse(line).ok()?;
        (address.scheme() == "file").then_some(())?;
        address.to_file_path().ok()
    };
    lines.map(file).collect::<Option<_>>().unwrap_or_default()
}

/// Bytes of text the message still takes.
pub fn room_for_text(files: &[TextFile]) -> usize {
    let used: usize = files.iter().map(|f| f.text.len()).sum();
    TextFile::MOST.saturating_sub(used)
}

/// A file name with at most `most` letters: cut in the middle, so that its number and its ending stay.
pub fn short_name(name: &str, most: usize) -> String {
    let letters: Vec<char> = name.chars().collect();
    if letters.len() <= most {
        return name.to_owned();
    }
    let dot = letters.iter().rposition(|c| *c == '.').filter(|d| *d > 0);
    let ending = dot.map_or(0, |d| letters.len() - d);
    let back = (ending + 4).min(most * 2 / 3);
    let front = most.saturating_sub(back + 1);
    let part = |r: &[char]| r.iter().collect::<String>();
    format!(
        "{}…{}",
        part(&letters[..front]),
        part(&letters[letters.len() - back..])
    )
}

/// What stands under a name, and what a tip says of the file.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Facts {
    pub gone: bool,
    pub size: u64,
    pub pixels: Option<(u32, u32)>,
}

impl Facts {
    pub fn of(path: &Path) -> Self {
        let Ok(there) = std::fs::metadata(path) else {
            return Self {
                gone: true,
                ..Self::default()
            };
        };
        Self {
            gone: false,
            size: there.len(),
            // Reads the head of the file only.
            pixels: image::image_dimensions(path).ok(),
        }
    }

    pub fn line(&self) -> String {
        match (self.gone, self.pixels) {
            (true, _) => "File is gone".into(),
            (_, Some((w, h))) => format!("{w} × {h}"),
            _ => size_label(self.size),
        }
    }

    /// "1024 × 1536 · 2.1 MB".
    pub fn whole(&self) -> String {
        match (self.gone, self.pixels) {
            (false, Some(_)) => format!("{} · {}", self.line(), size_label(self.size)),
            _ => self.line(),
        }
    }

    /// The size of the one picture of a message: its own shape, its longer side `most` or less.
    fn fitted(&self, most: Pixels) -> Option<Size<Pixels>> {
        let (w, h) = self.pixels.filter(|_| !self.gone)?;
        let (w, h) = (w.max(1) as f32, h.max(1) as f32);
        let by = (f32::from(most) / w.max(h)).min(theme::ui_scale().max(1.0));
        // A strip stays high enough to be seen and pressed.
        let least = theme::px_size(tk::Size::ChatAction);
        Some(size(px(w * by).max(least), px(h * by).max(least)))
    }
}

// ---- the tiles -----------------------------------------------------------------------------------------------------

/// One attachment as it is drawn: a picture, or the text of a file.
#[derive(Clone)]
pub(super) struct Piece {
    pub path: PathBuf,
    pub text: Option<SharedString>,
    /// Only the beginning of the text is in the message.
    pub cut: bool,
}

pub(super) fn pieces(draft: &Draft) -> Vec<Piece> {
    let pictures = draft.pictures.iter().map(|p| Piece {
        path: p.clone(),
        text: None,
        cut: false,
    });
    let files = draft.files.iter().map(|f| Piece {
        path: f.path.clone(),
        text: Some(f.text.clone().into()),
        cut: f.is_cut(),
    });
    pictures.chain(files).collect()
}

pub(super) fn pieces_of(pictures: &[PathBuf]) -> Vec<Piece> {
    let piece = |p: &PathBuf| Piece {
        path: p.clone(),
        text: None,
        cut: false,
    };
    pictures.iter().map(piece).collect()
}

/// The picture on a tile: the picture, the first lines of a text, or a sign that the file is gone.
fn face(piece: &Piece, facts: &Facts) -> AnyElement {
    let round = theme::px_radius(tk::Radius::Medium);
    if let Some(text) = &piece.text {
        let lines = text.lines().take(tk::chat::TILE_LINES);
        return div()
            .size_full()
            .p(theme::px_space(tk::Space::Xs))
            .overflow_hidden()
            .type_role(tk::TypeRole::UiSmall)
            .font_family(tk::FONT_MONO)
            .text_color(theme::color(tk::ColorRole::Muted))
            .children(lines.map(|l| {
                let line: String = l.chars().take(tk::chat::TILE_NAME * 2).collect();
                div().w_full().whitespace_nowrap().child(line)
            }))
            .into_any_element();
    }
    if facts.gone {
        return div()
            .size_full()
            .flex()
            .items_center()
            .justify_center()
            .child(icon(
                Icon::Warning,
                tk::Size::IconLarge,
                tk::ColorRole::Error,
            ))
            .into_any_element();
    }
    img(piece.path.clone())
        .size_full()
        .rounded(round)
        .object_fit(ObjectFit::Cover)
        .into_any_element()
}

/// A tile: the picture, its name and its size. The caller adds what a click does.
fn tile(id: ElementId, piece: &Piece, facts: &Facts, marked: bool) -> Stateful<Div> {
    let name = super::composer::name_of(&piece.path);
    let tip: SharedString = format!("{name}\n{}", facts.whole()).into();
    let edge = match marked {
        true => tk::ColorRole::Accent,
        false => tk::ColorRole::Border,
    };
    let line_ink = match facts.gone && piece.text.is_none() {
        true => tk::ColorRole::Error,
        false => tk::ColorRole::Muted,
    };
    // A text file is in the message whatever became of the file.
    let line = match &piece.text {
        Some(text) if piece.cut => format!("First {}", size_label(text.len() as u64)),
        Some(text) if facts.gone => size_label(text.len() as u64),
        _ => facts.line(),
    };
    div()
        .id(id)
        .role(Role::Button)
        .aria_label(format!("{name}, {line}"))
        .relative()
        .w(theme::px_size(tk::Size::ChatPicture))
        .flex_none()
        .cursor_pointer()
        .tooltip(move |window, cx| Tooltip::new(tip.clone()).build(window, cx))
        .child(
            div()
                .w_full()
                .h(theme::px_size(tk::Size::ChatTile))
                .overflow_hidden()
                .rounded(theme::px_radius(tk::Radius::Medium))
                .border_1()
                .border_color(theme::color(edge))
                .bg(theme::color(tk::ColorRole::SurfaceSunken))
                .child(face(piece, facts)),
        )
        .child(
            div()
                .w_full()
                .pt(theme::px_space(tk::Space::Xxs))
                .overflow_hidden()
                .whitespace_nowrap()
                .type_role(tk::TypeRole::UiSmall)
                .child(
                    div()
                        .text_color(theme::color(tk::ColorRole::Foreground))
                        .child(short_name(&name, tk::chat::TILE_NAME)),
                )
                .child(div().text_color(theme::color(line_ink)).child(line)),
        )
}

/// The same in one line, for a low panel: a small picture and the name.
fn low_tile(id: ElementId, piece: &Piece, facts: &Facts, marked: bool) -> Stateful<Div> {
    let name = super::composer::name_of(&piece.path);
    let gone = facts.gone && piece.text.is_none();
    let tip: SharedString = format!("{name}\n{}", facts.whole()).into();
    let edge = match marked {
        true => tk::ColorRole::Accent,
        false => tk::ColorRole::Border,
    };
    let side = theme::px_size(tk::Size::ChatAction);
    let picture = match (gone, &piece.text) {
        (true, _) => {
            icon(Icon::Warning, tk::Size::ChatIcon, tk::ColorRole::Error).into_any_element()
        }
        (_, Some(_)) => {
            icon(Icon::List, tk::Size::ChatIcon, tk::ColorRole::Muted).into_any_element()
        }
        _ => img(piece.path.clone())
            .size(side)
            .rounded(theme::px_radius(tk::Radius::Small))
            .object_fit(ObjectFit::Cover)
            .into_any_element(),
    };
    div()
        .id(id)
        .role(Role::Button)
        .aria_label(format!("{name}, {}", facts.line()))
        .flex_none()
        .flex()
        .items_center()
        .gap(theme::px_space(tk::Space::Xs))
        .px(theme::px_space(tk::Space::Xs))
        .rounded(theme::px_radius(tk::Radius::Medium))
        .border_1()
        .border_color(theme::color(edge))
        .bg(theme::color(tk::ColorRole::SurfaceSunken))
        .cursor_pointer()
        .tooltip(move |window, cx| Tooltip::new(tip.clone()).build(window, cx))
        .child(
            div()
                .size(side)
                .flex()
                .items_center()
                .justify_center()
                .child(picture),
        )
        .child(
            div()
                .type_role(tk::TypeRole::UiSmall)
                .text_color(theme::color(match gone {
                    true => tk::ColorRole::Error,
                    false => tk::ColorRole::Foreground,
                }))
                .child(short_name(&name, tk::chat::TILE_NAME)),
        )
}

/// The × in the corner of a tile, readable over any picture.
fn close(id: impl Into<ElementId>, name: &str) -> Stateful<Div> {
    let dark = tk::color(tk::ColorRole::CanvasBlack);
    div()
        .id(id)
        .role(Role::Button)
        .aria_label(format!("Remove {name}"))
        .size(theme::px_size(tk::Size::ChatTileClose))
        .flex()
        .items_center()
        .justify_center()
        .rounded(theme::px_radius(tk::Radius::Full))
        .bg(theme::hsla(dark.with_alpha(tk::SCROLLBAR_THUMB_OPACITY)))
        .hover(|s| s.bg(theme::color(tk::ColorRole::CanvasBlack)))
        .cursor_pointer()
        .child(icon(
            Icon::Close,
            tk::Size::IconSmall,
            tk::ColorRole::CanvasWhite,
        ))
}

/// The tiles in the box: which one the keyboard is on, and what was not taken.
#[derive(Default)]
pub(super) struct Strip {
    pub focus: Option<FocusHandle>,
    pub at: usize,
    pub refused: Option<Refused>,
}

type Cx<'a> = Context<'a, AssistantPanel>;

impl AssistantPanel {
    pub(super) fn facts_of(&self, path: &Path) -> Facts {
        let mut known = self.facts.borrow_mut();
        known
            .entry(path.to_owned())
            .or_insert_with(|| Facts::of(path))
            .clone()
    }

    /// Attaches what can be read, once each; says what cannot.
    pub(super) fn add_pictures(&mut self, paths: Vec<PathBuf>, cx: &mut Cx) {
        let mut refused = Vec::new();
        for path in paths {
            let here = &self.composer;
            if here.pictures.contains(&path) || here.files.iter().any(|f| f.path == path) {
                continue;
            }
            match take(&path, room_for_text(&here.files)) {
                Ok(Taken::Picture(path)) => {
                    let path = self.kept(path, cx);
                    self.facts.borrow_mut().remove(&path);
                    self.composer.pictures.push(path);
                }
                Ok(Taken::Text(file)) => self.composer.files.push(file),
                Err(no) => refused.push(no),
            }
        }
        let more = refused.len().saturating_sub(1);
        self.composer.strip.refused = refused.into_iter().next().map(|mut first| {
            if more > 0 {
                first.says = format!("{} {more} more not attached.", first.says);
            }
            first
        });
        cx.notify();
    }

    /// A preview of a run is a temporary file: the message gets a copy that stays.
    fn kept(&self, path: PathBuf, cx: &App) -> PathBuf {
        let engine = self.bridge.read(cx).engine();
        let Some(passing) = engine.map(|e| e.config.data_dir.join("tmp")) else {
            return path;
        };
        if !path.starts_with(&passing) {
            return path;
        }
        match self.graph.read(cx).keep_file(&path) {
            Ok(kept) => kept,
            Err(e) => {
                tracing::warn!("{} was not copied: {e}", path.display());
                path
            }
        }
    }

    /// Looks again whether the pictures of the box are there. `false`: one is gone, and the box says so.
    pub(super) fn all_there(&mut self, cx: &mut Cx) -> bool {
        for path in &self.composer.pictures {
            self.facts.borrow_mut().remove(path);
        }
        let gone = (self.composer.pictures.iter()).find(|p| self.facts_of(p).gone);
        let Some(gone) = gone else { return true };
        self.composer.strip.refused = Some(Refused {
            says: format!(
                "{} is gone. Remove it to send.",
                super::composer::name_of(gone)
            ),
            open: None,
        });
        cx.notify();
        false
    }

    fn attached(&self) -> usize {
        self.composer.pictures.len() + self.composer.files.len()
    }

    fn remove_attached(&mut self, at: usize, window: &mut Window, cx: &mut Cx) {
        let pictures = self.composer.pictures.len();
        if at < pictures {
            self.composer.pictures.remove(at);
        } else if at - pictures < self.composer.files.len() {
            self.composer.files.remove(at - pictures);
        }
        self.composer.strip.refused = None;
        self.composer.strip.at = at.min(self.attached().saturating_sub(1));
        if self.attached() == 0 {
            self.focus_box(window, cx);
        }
        cx.notify();
    }

    /// Backspace in an empty box goes to the last tile.
    pub(super) fn to_the_tiles(&mut self, window: &mut Window, cx: &mut Cx) -> bool {
        let focus = self.composer.strip.focus.clone();
        let (Some(focus), true) = (focus, self.attached() > 0) else {
            return false;
        };
        self.composer.strip.at = self.attached() - 1;
        window.focus(&focus, cx);
        cx.notify();
        true
    }

    fn strip_key(&mut self, event: &KeyDownEvent, window: &mut Window, cx: &mut Cx) {
        let (n, at) = (self.attached(), self.composer.strip.at);
        let to = match event.keystroke.key.as_str() {
            "left" => at.saturating_sub(1),
            "right" if at + 1 >= n => return self.focus_box(window, cx),
            "right" => at + 1,
            "home" => 0,
            "end" => n.saturating_sub(1),
            "delete" | "backspace" => {
                cx.stop_propagation();
                return self.remove_attached(at, window, cx);
            }
            "enter" | "space" => {
                cx.stop_propagation();
                let all = pieces(&self.draft(cx));
                return self.look_at(all, at, window, cx);
            }
            "escape" => {
                cx.stop_propagation();
                return self.focus_box(window, cx);
            }
            _ => return,
        };
        cx.stop_propagation();
        self.composer.strip.at = to;
        cx.notify();
    }

    /// The attachments of the message in the box.
    pub(super) fn strip(&mut self, window: &mut Window, cx: &mut Cx) -> Option<Stateful<Div>> {
        let all = pieces(&self.draft(cx));
        if all.is_empty() {
            return None;
        }
        let focus = self.composer.strip.focus.get_or_insert_with(|| {
            let handle = cx.focus_handle();
            handle.tab_index(0).tab_stop(true)
        });
        let focus = focus.clone();
        let focused = focus.is_focused(window);
        // Docked at the bottom the box would take the whole panel.
        let low = self.height.get() < theme::scaled(tk::chat::LOW_PANEL);
        let tiles: Vec<_> = (all.iter().enumerate())
            .map(|(i, piece)| {
                let facts = self.facts_of(&piece.path);
                let marked = focused && i == self.composer.strip.at;
                let name = super::composer::name_of(&piece.path);
                let shown = all.clone();
                let id = ElementId::from(("attachment", i));
                let remove = close(("remove-attachment", i), &name).on_click(cx.listener(
                    move |this, _, window, cx| {
                        cx.stop_propagation();
                        this.remove_attached(i, window, cx);
                        this.focus_box(window, cx);
                    },
                ));
                let corner = theme::px_space(tk::Space::Xs);
                let tile = match low {
                    true => low_tile(id, piece, &facts, marked).child(remove),
                    false => tile(id, piece, &facts, marked)
                        .child(remove.absolute().top(corner).right(corner)),
                };
                tile.on_click(cx.listener(move |this, _, window, cx| {
                    cx.stop_propagation();
                    this.composer.strip.at = i;
                    this.look_at(shown.clone(), i, window, cx);
                }))
            })
            .collect();
        // Several rows scroll before they push the messages away.
        let most = match low {
            true => theme::px_size(tk::Size::ChatAction) + theme::px_space(tk::Space::Xs),
            false => (self.height.get() * tk::chat::TILES_SHARE)
                .min(theme::px_size(tk::Size::ChatListMax))
                .max(theme::px_size(tk::Size::ChatPicture) + theme::px_space(tk::Space::L)),
        };
        Some(
            div()
                .id("assistant-attachments")
                .role(Role::List)
                .aria_label("Attachments")
                .track_focus(&focus)
                .on_key_down(cx.listener(Self::strip_key))
                .w_full()
                .max_h(most)
                // In line with the text under it.
                .pl(theme::px_space(tk::Space::S))
                .overflow_y_scroll()
                .flex()
                .flex_wrap()
                .gap(theme::px_space(tk::Space::S))
                .children(tiles),
        )
    }

    /// The attachments of a message that was sent, or the pictures of a run.
    pub(super) fn shown_pieces(&self, all: Vec<Piece>, of: &str, cx: &mut Cx) -> Div {
        self.captioned_pieces(all, &[], of, cx)
    }

    /// The same, each with words under it (none: an empty text).
    pub(super) fn captioned_pieces(
        &self,
        all: Vec<Piece>,
        captions: &[String],
        of: &str,
        cx: &mut Cx,
    ) -> Div {
        let id = |i: usize| ElementId::Name(format!("piece-{of}-{i}").into());
        let one = (all.len() == 1 && all[0].text.is_none())
            .then(|| self.facts_of(&all[0].path))
            .and_then(|f| f.fitted(theme::px_size(tk::Size::ChatSent)));
        let tiles: Vec<_> = (all.iter().enumerate())
            .map(|(i, piece)| {
                let facts = self.facts_of(&piece.path);
                let name = super::composer::name_of(&piece.path);
                let tile = match one {
                    Some(size) => {
                        let tip: SharedString = format!("{name}\n{}", facts.whole()).into();
                        div()
                            .id(id(i))
                            .role(Role::Button)
                            .aria_label(name)
                            .w(size.width)
                            .h(size.height)
                            .max_w_full()
                            .overflow_hidden()
                            .rounded(theme::px_radius(tk::Radius::Medium))
                            .border_1()
                            .border_color(theme::color(tk::ColorRole::Border))
                            .cursor_pointer()
                            .tooltip(move |w, cx| Tooltip::new(tip.clone()).build(w, cx))
                            .child(face(piece, &facts))
                    }
                    None => tile(id(i), piece, &facts, false),
                };
                let shown = all.clone();
                let tile = tile
                    .tab_index(1)
                    .focus_visible(|s| s.opacity(tk::DIM_OPACITY))
                    .on_click(cx.listener(move |this, _, window, cx| {
                        this.look_at(shown.clone(), i, window, cx)
                    }));
                let tile = crate::assets_tab::from::offer(tile, vec![piece.path.clone()])
                    .debug_selector(move || format!("chat-piece-{i}"));
                let Some(words) = captions.get(i).filter(|c| !c.is_empty()) else {
                    return tile.into_any_element();
                };
                div()
                    .flex()
                    .flex_col()
                    .max_w_full()
                    .when(one.is_none(), |d| {
                        d.w(theme::px_size(tk::Size::ChatPicture)).flex_none()
                    })
                    .gap(theme::px_space(tk::Space::Xxs))
                    .child(tile)
                    .child(
                        div()
                            .w_full()
                            .line_clamp(2)
                            .type_role(tk::TypeRole::UiSmall)
                            .child(words.clone()),
                    )
                    .into_any_element()
            })
            .collect();
        div()
            .flex()
            .flex_wrap()
            .gap(theme::px_space(tk::Space::S))
            .children(tiles)
    }

    /// What was not taken, over the box.
    pub(super) fn refusal(&self, cx: &mut Cx) -> Option<Div> {
        let no = self.composer.strip.refused.as_ref()?;
        let open = no.open.clone().map(|path| {
            transcript::words("assistant-open-dropped", "Open it").on_click(cx.listener(
                move |this, _, window, cx| {
                    this.composer.strip.refused = None;
                    let path = path.clone();
                    window.dispatch_action(Box::new(crate::actions::OpenRecent { path }), cx);
                    cx.notify();
                },
            ))
        });
        Some(
            super::composer::note(Icon::Info, no.says.clone(), true)
                .children(open)
                .child(
                    transcript::press("assistant-refused-close", Icon::Close, "Dismiss").on_click(
                        cx.listener(|this, _, _, cx| {
                            this.composer.strip.refused = None;
                            cx.notify();
                        }),
                    ),
                ),
        )
    }
}

// ---- one of them large ---------------------------------------------------------------------------------------------

/// The large view: the attachments of one message, and which one is shown.
pub(super) struct Look {
    all: Vec<Piece>,
    pub at: usize,
    focus: FocusHandle,
    /// Where the keyboard goes back to.
    back: Option<FocusHandle>,
}

impl AssistantPanel {
    pub(super) fn look_at(&mut self, all: Vec<Piece>, at: usize, window: &mut Window, cx: &mut Cx) {
        if at >= all.len() {
            return;
        }
        let focus = cx.focus_handle();
        let back = window.focused(cx);
        window.focus(&focus, cx);
        self.look = Some(Look {
            all,
            at,
            focus,
            back,
        });
        cx.notify();
    }

    pub(super) fn close_look(&mut self, window: &mut Window, cx: &mut Cx) {
        let Some(look) = self.look.take() else { return };
        match look.back {
            Some(back) => window.focus(&back, cx),
            None => self.focus_box(window, cx),
        }
        cx.notify();
    }

    fn step_look(&mut self, by: isize, cx: &mut Cx) {
        if let Some(look) = &mut self.look {
            look.at = look
                .at
                .saturating_add_signed(by)
                .min(look.all.len().saturating_sub(1));
            cx.notify();
        }
    }

    /// Opens the shown file with the system's app for it.
    fn open_looked(&mut self, cx: &mut Cx) {
        let path = self.look.as_ref().map(|l| l.all[l.at].path.clone());
        // Absolute, so that a name is never read as an option by the opener.
        if let Some(Ok(path)) = path.map(|p| graft_types::fs_util::canonicalize(&p)) {
            cx.open_with_system(&path);
        }
    }

    /// The large view, over the whole window.
    pub(super) fn look_view(&self, window: &Window, cx: &mut Cx) -> Option<AnyElement> {
        let look = self.look.as_ref()?;
        let piece = look.all.get(look.at)?;
        let facts = self.facts_of(&piece.path);
        let name = super::composer::name_of(&piece.path);
        let whole = window.viewport_size();
        let margin = whole.height.min(whole.width) * tk::chat::LOOK_MARGIN;
        let many = look.all.len() > 1;
        let shown = match &piece.text {
            Some(text) => div()
                .id("look-text")
                .size_full()
                .max_w(theme::px_size(tk::Size::ChatColumn))
                .overflow_y_scroll()
                .p(theme::px_space(tk::Space::L))
                .rounded(theme::px_radius(tk::Radius::Medium))
                .bg(theme::color(tk::ColorRole::SurfaceSunken))
                .type_role(tk::TypeRole::Value)
                .text_color(theme::color(tk::ColorRole::Foreground))
                .child(text.clone())
                .into_any_element(),
            None if facts.gone => div()
                .flex()
                .items_center()
                .gap(theme::px_space(tk::Space::S))
                .child(icon(
                    Icon::Warning,
                    tk::Size::IconLarge,
                    tk::ColorRole::Error,
                ))
                .child("This file is gone")
                .into_any_element(),
            // As large as it fits, never larger than it is.
            None => img(piece.path.clone())
                .size_full()
                .object_fit(ObjectFit::ScaleDown)
                .into_any_element(),
        };
        let arrow = |id: &'static str, glyph: Icon, label: &'static str, by: isize, on: bool| {
            transcript::press(id, glyph, label)
                .when(!on, |b| b.invisible())
                .on_click(cx.listener(move |this, _, _, cx| {
                    cx.stop_propagation();
                    this.step_look(by, cx)
                }))
        };
        let path = piece.path.clone();
        let dark = tk::color(tk::ColorRole::CanvasBlack).with_alpha(tk::chat::LOOK_SCRIM);
        let layer = div()
            .id("assistant-look")
            .child(crate::tip::modal("assistant-look-mark"))
            .role(Role::Dialog)
            .aria_label(name.clone())
            .track_focus(&look.focus)
            .occlude()
            .w(whole.width)
            .h(whole.height)
            .p(margin)
            .flex()
            .flex_col()
            .gap(theme::px_space(tk::Space::M))
            .bg(theme::hsla(dark))
            .text_color(theme::color(tk::ColorRole::Foreground))
            .type_role(tk::TypeRole::Ui)
            .on_key_down(cx.listener(|this, e: &KeyDownEvent, window, cx| {
                match e.keystroke.key.as_str() {
                    "escape" | "space" => this.close_look(window, cx),
                    "left" | "up" => this.step_look(-1, cx),
                    "right" | "down" => this.step_look(1, cx),
                    _ => {}
                }
                cx.stop_propagation();
            }))
            .on_mouse_down(MouseButton::Left, |_, _, cx| cx.stop_propagation())
            .on_scroll(|_, _, cx| cx.stop_propagation())
            // A click closes it; the second click of a double click opens the file, wherever it lands.
            .on_click(cx.listener(|this, e: &ClickEvent, window, cx| {
                cx.stop_propagation();
                if e.click_count() > 1 {
                    this.open_looked(cx);
                } else {
                    this.close_look(window, cx);
                }
            }))
            .child(
                div()
                    .w_full()
                    .flex()
                    .items_center()
                    .justify_center()
                    .gap(theme::px_space(tk::Space::M))
                    .child(div().min_w_0().truncate().child(name))
                    .child(
                        div()
                            .flex_none()
                            .text_color(theme::color(tk::ColorRole::Muted))
                            .child(facts.whole()),
                    ),
            )
            .child(
                div()
                    .flex_1()
                    .min_h_0()
                    .w_full()
                    .flex()
                    .items_center()
                    .justify_center()
                    .gap(theme::px_space(tk::Space::M))
                    .when(many, |r| {
                        r.child(arrow("look-back", Icon::Back, "Previous", -1, look.at > 0))
                    })
                    .child(
                        div()
                            .id("look-picture")
                            .flex_1()
                            .min_w_0()
                            .h_full()
                            .flex()
                            .items_center()
                            .justify_center()
                            .child(shown),
                    )
                    .when(many, |r| {
                        let more = look.at + 1 < look.all.len();
                        r.child(arrow("look-on", Icon::Forward, "Next", 1, more))
                    }),
            )
            .child(
                div()
                    .w_full()
                    .flex()
                    .justify_center()
                    .gap(theme::px_space(tk::Space::S))
                    .when(!facts.gone, |b| {
                        b.child(
                            transcript::words("look-open", "Open in System App").on_click(
                                cx.listener(|this, _, _, cx| {
                                    cx.stop_propagation();
                                    this.open_looked(cx)
                                }),
                            ),
                        )
                        .child(
                            transcript::words("look-folder", "Show in Folder").on_click(
                                move |_, _, cx| {
                                    cx.stop_propagation();
                                    if let Ok(p) = graft_types::fs_util::canonicalize(&path) {
                                        cx.reveal_path(&p);
                                    }
                                },
                            ),
                        )
                    })
                    .child(
                        transcript::words("look-close", "Close").on_click(cx.listener(
                            |this, _, window, cx| {
                                cx.stop_propagation();
                                this.close_look(window, cx)
                            },
                        )),
                    ),
            );
        let at = point(px(0.0), px(0.0));
        Some(
            deferred(anchored().position(at).child(layer))
                .with_priority(20)
                .into_any_element(),
        )
    }
}

// ---- dragging ------------------------------------------------------------------------------------------------------

/// Files are over the panel: what the target says.
#[derive(Clone, Debug, PartialEq)]
pub(super) struct Dragged {
    paths: Vec<PathBuf>,
    /// None: all can be attached.
    no: Option<String>,
}

impl Dragged {
    pub fn over(paths: &[PathBuf]) -> Self {
        // By the names only: nothing is opened while something is dragged.
        let refused = |p: &PathBuf| no_by_name(p).map(|says| (super::composer::name_of(p), says));
        let no: Vec<_> = paths.iter().filter_map(refused).collect();
        let all = !paths.is_empty() && no.len() == paths.len();
        Self {
            paths: paths.to_vec(),
            no: all.then(|| format!("{} {}", no[0].0, no[0].1)),
        }
    }
}

/// The panel that takes nodes dropped on it from the canvas.
struct Target(WeakEntity<AssistantPanel>);
impl Global for Target {}

pub(super) fn be_target(panel: WeakEntity<AssistantPanel>, cx: &mut App) {
    cx.set_global(Target(panel));
}

/// Nodes were let go: over the panel, which shows its target then, their results are attached. `false`: they were let go
/// somewhere else, or have none.
pub fn drop_results(files: Vec<PathBuf>, window: &mut Window, cx: &mut App) -> bool {
    let Some(panel) = cx.try_global::<Target>().map(|t| t.0.clone()) else {
        return false;
    };
    let took = panel.update(cx, |this, cx| {
        if this.dragged.take().is_none() || files.is_empty() {
            return false;
        }
        this.add_pictures(files, cx);
        this.focus_box(window, cx);
        true
    });
    took.unwrap_or(false)
}

impl AssistantPanel {
    /// Something moved with the button held: files from outside or from Outputs, or nodes of the canvas.
    pub(super) fn drag_over(&mut self, paths: Option<&[PathBuf]>, cx: &mut Cx) {
        let now = match (paths, &self.dragged) {
            (Some(p), Some(d)) if d.paths == p => return,
            (Some([]), _) | (None, _) => None,
            (Some(p), _) => Some(Dragged::over(p)),
        };
        if now != self.dragged {
            self.dragged = now;
            cx.notify();
        }
    }

    /// The target over the whole panel.
    pub(super) fn target_view(&self) -> Option<AnyElement> {
        let dragged = self.dragged.as_ref()?;
        let (title, more) = match &dragged.no {
            None => ("Drop to attach", "Pictures, text and code".to_owned()),
            Some(why) => ("This cannot be attached", why.clone()),
        };
        let edge = match dragged.no {
            None => tk::ColorRole::Accent,
            Some(_) => tk::ColorRole::Warn,
        };
        let inside = div()
            .size_full()
            .flex()
            .flex_col()
            .items_center()
            .justify_center()
            .gap(theme::px_space(tk::Space::Xs))
            .p(theme::px_space(tk::Space::L))
            .rounded(theme::px_radius(tk::Radius::Large))
            .border_2()
            .border_dashed()
            .border_color(theme::color(edge))
            .bg(theme::hsla(
                tk::color(edge).with_alpha(tk::MARQUEE_FILL_OPACITY),
            ))
            .text_center()
            .child(div().type_role(tk::TypeRole::NodeTitle).child(title))
            .child(div().type_role(tk::TypeRole::Ui).child(more));
        Some(
            div()
                .absolute()
                .inset_0()
                .p(theme::px_space(tk::Space::S))
                .bg(theme::hsla(
                    tk::color(tk::ColorRole::Surface).with_alpha(tk::SCROLLBAR_THUMB_OPACITY),
                ))
                .child(inside)
                .into_any_element(),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use core::prelude::v1::test;

    #[test]
    fn a_long_name_keeps_its_number_and_its_ending() {
        assert_eq!(short_name("cat.png", 16), "cat.png");
        let cut = short_name("portrait_of_a_fox_00012.png", 16);
        assert_eq!(cut.chars().count(), 16);
        assert!(
            cut.starts_with("portrai") && cut.ends_with("…0012.png"),
            "{cut}"
        );
        // No ending, and an ending longer than the name may be.
        assert_eq!(
            short_name("abcdefghijklmnopqrstuvwxyz", 16).chars().count(),
            16
        );
        assert_eq!(
            short_name("a.abcdefghijklmnopqrstuvwxyz", 16)
                .chars()
                .count(),
            16
        );
        assert_eq!(short_name("äöüäöüäöüäöüäöüäöü.png", 16).chars().count(), 16);
    }

    #[test]
    fn each_kind_is_taken_or_refused_in_words() {
        let dir = std::env::temp_dir().join(format!("graft-attach-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let put = |name: &str, bytes: &[u8]| {
            let path = dir.join(name);
            std::fs::write(&path, bytes).unwrap();
            path
        };
        let most = TextFile::MOST;
        let cat = put("cat.PNG", b"x");
        assert_eq!(take(&cat, most), Ok(Taken::Picture(cat.clone())));
        for name in ["a.py", "notes", "graph.json", "logo.svg"] {
            let taken = take(&put(name, b"steps = 20"), most);
            assert!(
                matches!(&taken, Ok(Taken::Text(f)) if f.text == "steps = 20"),
                "{name}: {taken:?}"
            );
        }
        for (name, word) in [
            ("a.mp4", "video"),
            ("a.wav", "listen"),
            ("a.glb", "3D"),
            ("a.pdf", "document"),
            ("a.heic", "PNG or JPEG"),
            ("a.safetensors", "model file"),
        ] {
            let no = take(&put(name, b"steps"), most).unwrap_err();
            assert!(
                no.says.starts_with(name) && no.says.contains(word),
                "{no:?}"
            );
            assert_eq!(no.open, None);
        }
        let flow = put("mine.graft", b"{}");
        let no = take(&flow, most).unwrap_err();
        assert_eq!(no.open, Some(flow), "a workflow can be opened instead");
        assert!(take(&put("a.dat", &[0, 1, 2]), most).is_err());
        assert!(take(&dir, most).unwrap_err().says.contains("folder"));
        assert!(
            take(&dir.join("lost.txt"), most)
                .unwrap_err()
                .says
                .contains("gone")
        );
        let full = take(&put("b.txt", b"more"), 0).unwrap_err();
        assert!(full.says.contains("as much text"), "{full:?}");
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn files_copied_in_a_file_manager_are_files_and_other_text_is_text() {
        #[cfg(not(windows))]
        let (text, path) = (
            "file:///a/my%20cat.png\r\nfile:///a/b.py\r\n",
            "/a/my cat.png",
        );
        #[cfg(windows)]
        let (text, path) = (
            "file:///C:/a/my%20cat.png\r\nfile:///C:/a/b.py\r\n",
            "C:\\a\\my cat.png",
        );
        let files = files_of(text);
        assert_eq!((files.len(), files[0].as_path()), (2, Path::new(path)));
        assert!(files_of(&format!("see {text}")).is_empty());
        assert!(files_of("https://example.org/a.png").is_empty());
        assert!(files_of("").is_empty());
    }

    #[test]
    fn the_target_says_no_only_when_nothing_can_be_taken() {
        let over = |names: &[&str]| {
            let paths: Vec<PathBuf> = names.iter().map(PathBuf::from).collect();
            Dragged::over(&paths).no
        };
        assert_eq!(over(&["a.png", "b.mp4"]), None);
        assert!(over(&["b.mp4"]).is_some_and(|n| n.contains("video")));
    }

    #[test]
    fn the_one_picture_of_a_message_keeps_its_shape() {
        let of = |w, h| {
            let facts = Facts {
                pixels: Some((w, h)),
                ..Facts::default()
            };
            facts.fitted(px(200.0)).unwrap()
        };
        assert_eq!(of(1000, 2000), size(px(100.0), px(200.0)));
        assert_eq!(of(100, 50), size(px(100.0), px(50.0)), "never blown up");
        let gone = Facts {
            gone: true,
            ..Facts::default()
        };
        assert_eq!(gone.fitted(px(200.0)), None);
        assert_eq!(gone.whole(), "File is gone");
    }
}
