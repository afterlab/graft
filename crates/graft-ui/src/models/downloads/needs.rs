//! What the workflow on screen needs: the models it names that are not installed, each with the
//! download sources the workflow recorded (or the origin store knows by hash) and an offer to get it.
//! "Download all" fetches everything a pack declares for it in one go (the engine's `prepare`), and each row has its own
//! Download. A Hugging Face or Civitai source or a link is looked up first (size, source, licence); a hashed model with no source can be looked up on
//! Civitai by its hash (only the hash is sent). Renamed or moved copies are found locally: files of the
//! same size that are not hashed yet are hashed (nothing leaves the machine).
//!
//! The list sits at the top of the Models panel. It is read again when the workflow or the model folders
//! change, so an installed model leaves it.

use gpui_kit::prelude::FluentBuilder as _;
use gpui_kit::*;
use graft_core::sources::origins::{self, Need, NeedState};
use graft_core::sources::{self, NetworkSettings, Resolution, ResolvedModel, SourceInput};
use graft_core::{DocId, EngineApi as _, GraphSource, Preparation, PreparePlan, PrepareRequest};
use graft_graph::{GraphDoc, Origin};
use graft_tokens as tk;
use graft_types::fs_util::size_label;
use std::{cell::RefCell, rc::Rc, sync::Arc};

use super::get;
use crate::models::controls::{self, small};
use crate::models::words;
use crate::theme::{self, StyledExt};
use crate::widgets::{ButtonKind, text_button};

thread_local! {
    static VIEW: RefCell<Option<Entity<Needs>>> = const { RefCell::new(None) };
}

pub(super) fn install(cx: &mut App) {
    let view = cx.new(|_| Needs::default());
    VIEW.with(|v| *v.borrow_mut() = Some(view));
}

pub(in crate::models) fn view() -> Option<Entity<Needs>> {
    VIEW.with(|v| v.borrow().clone())
}

/// The workflow on screen, after every change of it.
pub(super) fn shown(doc: Arc<GraphDoc>, id: Option<DocId>, cx: &mut App) {
    if let Some(view) = view() {
        view.update(cx, |n, cx| {
            let same = n.doc.as_ref().is_some_and(|old| Arc::ptr_eq(old, &doc));
            if !same || n.id != id {
                (n.doc, n.id) = (Some(doc), id);
                n.read(cx);
            }
        });
    }
}

/// The model folders changed.
pub(super) fn refresh(cx: &mut App) {
    if let Some(view) = view() {
        view.update(cx, |n, cx| n.read(cx));
    }
}

/// Whether the list offers downloads: a slot with no file chosen does when a plugin declares a model for it.
pub(super) fn offers(cx: &App) -> bool {
    view().is_some_and(|v| {
        let mut rows = v.read(cx).rows.iter();
        rows.any(|r| r.offers())
    })
}

/// How many models the workflow on screen needs that are not installed.
pub(in crate::models) fn count(cx: &App) -> usize {
    view().map_or(0, |v| v.read(cx).rows.len())
}

enum Lookup {
    Idle,
    Busy,
    /// The repository has several files.
    Choose {
        repo: String,
        choices: Vec<sources::Choice>,
    },
    Found(ResolvedModel),
    Failed(String),
}

enum Local {
    /// Not looked for (no hash or size recorded), or looked for and not found.
    Idle,
    Searching,
}

struct Row {
    need: Need,
    local: Local,
    lookup: Lookup,
}

impl Row {
    /// A file to download or look up, rather than a slot any file of its kind fits.
    fn offers(&self) -> bool {
        !origins::is_open(&self.need.model) || self.need.offer.is_some()
    }
}

#[derive(Default)]
pub(in crate::models) struct Needs {
    doc: Option<Arc<GraphDoc>>,
    /// The document it is in the engine: Download all fills its inputs in.
    id: Option<DocId>,
    rows: Vec<Row>,
    /// What Download all would fetch.
    plan: Option<PreparePlan>,
    /// Bumped by every read; an older one that ends later is dropped.
    generation: u64,
}

/// The model folder a reference's kind installs into (the source's guess otherwise).
fn folder_of(kind: &str) -> Option<&'static str> {
    Some(match kind {
        "checkpoint" => "checkpoints",
        "diffusion_model" => "diffusion_models",
        "vae" => "vae",
        "lora" => "loras",
        "text_encoder" => "text_encoders",
        "upscale" => "upscale_models",
        "controlnet" => "controlnet",
        "embedding" => "embeddings",
        _ => return None,
    })
}

impl Needs {
    /// Reads what the workflow needs, off the UI thread. A row that stays keeps its lookup.
    fn read(&mut self, cx: &mut Context<Self>) {
        let (Some(engine), Some(doc)) = (get::engine(cx), self.doc.clone()) else {
            return;
        };
        self.generation += 1;
        let generation = self.generation;
        let models = engine.models();
        cx.spawn(async move |this, cx| {
            let needs = cx
                .background_executor()
                .spawn(async move { origins::needs(&doc, &models) })
                .await;
            this.update(cx, |this, cx| {
                if this.generation == generation {
                    this.set(needs, cx);
                    this.look_ahead(cx);
                }
            })
            .ok();
        })
        .detach();
    }

    /// The workflow as Download all takes it.
    fn request(&self) -> Option<PrepareRequest> {
        let doc = self.id.clone()?;
        Some(PrepareRequest {
            source: GraphSource::Doc { doc },
            origin: Origin::Ui,
            skip: Vec::new(),
            instead: Vec::new(),
            then_run: false,
            turn: None,
            approvals: Vec::new(),
            asked: true,
            card: None,
        })
    }

    /// What Download all would fetch, and how much that is.
    fn look_ahead(&mut self, cx: &mut Context<Self>) {
        let (Some(engine), Some(req)) = (get::engine(cx), self.request()) else {
            self.plan = None;
            return;
        };
        if self.rows.is_empty() {
            self.plan = None;
            return;
        }
        let generation = self.generation;
        crate::rt::call(
            cx,
            async move { engine.prepare_plan(req).await },
            move |this, plan, cx| {
                if this.generation == generation {
                    this.plan = plan.ok();
                    cx.notify();
                }
            },
        );
    }

    /// Download all, which takes the place of its button while it goes on.
    fn render_all(&self, cx: &App) -> Option<Div> {
        let graph = self.doc.as_ref()?.id.as_str();
        let bridge = get::bridge()?;
        let own = |p: &&Preparation| {
            p.graph == graph && (!p.state.is_over() || p.state == graft_core::PrepareState::Failed)
        };
        if let Some(p) = bridge.read(cx).downloads().iter().rev().find(own) {
            return Some(div().w_full().child(controls::download_row(p, None)));
        }
        let plan = self.plan.as_ref().filter(|p| p.has_work())?;
        let (req, title) = (self.request()?, format!("the files of “{}”", plan.title));
        let chosen = plan.downloads.iter().filter(|d| d.chosen).count();
        let label = match chosen + usize::from(plan.python.is_some()) {
            1 => format!("Download ({})", size_label(plan.download_bytes)),
            _ => format!("Download all ({})", size_label(plan.download_bytes)),
        };
        let python = plan.python.as_ref().map(|p| {
            let bytes = size_label(p.bytes);
            small(
                format!("With Graft's Python parts, {bytes}"),
                tk::ColorRole::Muted,
            )
        });
        let button = crate::widgets::button("needs-all", label, ButtonKind::Primary, true)
            .w_full()
            .on_click(move |_, window, cx| {
                super::ask::prepare(req.clone(), title.clone(), window, cx)
            });
        Some(
            div()
                .w_full()
                .flex()
                .flex_col()
                .gap(theme::px_space(tk::Space::Xs))
                .child(button)
                .children(python),
        )
    }

    fn set(&mut self, needs: Vec<Need>, cx: &mut Context<Self>) {
        if needs.is_empty() && self.rows.is_empty() {
            return;
        }
        let mut old = std::mem::take(&mut self.rows);
        let mut wanted = Vec::new();
        for need in needs {
            if let Some(at) = old.iter().position(|r| r.need.model == need.model) {
                self.rows.push(Row {
                    need,
                    ..old.swap_remove(at)
                });
                continue;
            }
            // A renamed or moved copy: the same-size files not hashed yet are hashed (local only).
            let search = need.model.sha256.is_some() && need.model.size.is_some();
            if search {
                wanted.push(need.model.clone());
            }
            self.rows.push(Row {
                local: if search {
                    Local::Searching
                } else {
                    Local::Idle
                },
                need,
                lookup: Lookup::Idle,
            });
        }
        cx.notify();
        if !wanted.is_empty() {
            self.find_renamed(wanted, cx);
        }
    }

    fn find_renamed(&mut self, wanted: Vec<graft_types::ModelRef>, cx: &mut Context<Self>) {
        let Some(engine) = get::engine(cx) else {
            return;
        };
        crate::rt::call(
            cx,
            async move {
                let models = engine.models();
                let found = tokio::task::spawn_blocking(move || {
                    let find = |want: graft_types::ModelRef| {
                        let name = origins::find_renamed(&models, &want).map(|e| e.name);
                        (want, name)
                    };
                    wanted.into_iter().map(find).collect::<Vec<_>>()
                })
                .await
                .unwrap_or_default();
                if found.iter().any(|(_, f)| f.is_some())
                    && let Err(e) = engine.scan_models().await
                {
                    tracing::warn!("model scan after the renamed-file search: {e}");
                }
                found
            },
            |this, found, cx| {
                for (want, name) in found {
                    let Some(row) = this.rows.iter_mut().find(|r| r.need.model == want) else {
                        continue;
                    };
                    row.local = Local::Idle;
                    if let Some(name) = name {
                        tracing::info!("found {} as {name} by its hash", want.name);
                    }
                }
                // A copy that was found is installed: its row goes.
                this.read(cx);
                cx.notify();
            },
        );
    }

    fn lookup(&mut self, ix: usize, input: SourceInput, cx: &mut Context<Self>) {
        let Some(engine) = get::engine(cx) else {
            if let Some(r) = self.rows.get_mut(ix) {
                r.lookup = Lookup::Failed(get::NO_ENGINE.into());
            }
            cx.notify();
            return;
        };
        let Some(row) = self.rows.get_mut(ix) else {
            return;
        };
        row.lookup = Lookup::Busy;
        cx.notify();
        let name = row.need.model.name.clone();
        crate::rt::call(cx, get::resolve(engine, input), move |this, answer, cx| {
            if let Some(row) = this.rows.iter_mut().find(|r| r.need.model.name == name) {
                row.lookup = match answer {
                    Ok(Resolution::Choose { repo, choices }) => Lookup::Choose { repo, choices },
                    Ok(Resolution::Ready { mut model }) => {
                        if let Some(folder) = folder_of(row.need.model.kind.as_str()) {
                            for f in &mut model.files {
                                f.folder = folder.to_owned();
                            }
                        }
                        Lookup::Found(model)
                    }
                    Err(e) => Lookup::Failed(e),
                };
            }
            cx.notify();
        });
    }

    fn render_row(&self, ix: usize, row: &Row, offline: bool, cx: &mut Context<Self>) -> Div {
        let m = &row.need.model;
        if !row.offers() {
            // A template's slot: any file of the kind will do.
            let kind = crate::display::words(m.kind.as_str());
            let what = match &m.arch {
                Some(a) => format!("{} {kind}", crate::models::arch_label(a.as_str())),
                None => kind,
            };
            return div().truncate().child(what);
        }
        // A template's slot a declared model fits reads as that model.
        let offer = row.need.offer.as_ref();
        let name = match offer {
            Some(d) => d.model.title.clone(),
            None => m.name.rsplit('/').next().unwrap_or(&m.name).to_owned(),
        };
        let bytes = offer.map(|d| d.model.total_bytes()).or(m.size);
        let size = bytes.map(size_label).unwrap_or_default();
        let state = match (&row.local, row.need.state) {
            (Local::Searching, _) => "Looking for a renamed copy…",
            (_, NeedState::Different) => "A different file has this name",
            _ => "Not installed",
        };
        let plugin = match offer {
            Some(d) => Some((d.plugin.to_string(), d.model.id.clone())),
            None => get::engine(cx).and_then(|e| row.need.plugin(&e.models())),
        };
        let lookup = row.need.lookup();
        let sources = if let Some(d) = offer {
            let licence = d
                .model
                .license
                .as_ref()
                .map(|l| words::licence_short(l).to_owned());
            std::iter::once(d.model.source_label())
                .chain(licence)
                .collect::<Vec<_>>()
                .join(" · ")
        } else if row.need.sources.is_empty() {
            "No download source recorded".to_owned()
        } else {
            row.need
                .sources
                .iter()
                .map(origins::label)
                .collect::<Vec<_>>()
                .join(" · ")
        };
        let mut actions = div()
            .flex()
            .justify_end()
            .gap(theme::px_space(tk::Space::S));
        let mut details = None;
        if row.need.state == NeedState::Different {
            // Downloading would replace the installed file of the same name: never offered.
            details = Some(small(
                "The workflow runs with the installed file (a warning says so); Locate in the node's hover card picks another.",
                tk::ColorRole::Muted,
            ));
        } else {
            if let Some((p, model)) = plugin {
                let live = super::live(&p, &model, cx);
                let label = match bytes {
                    Some(b) => format!("Download ({})", size_label(b)),
                    None => "Download".to_owned(),
                };
                actions = actions.child(controls::download_button(
                    ("need-declared", ix),
                    label,
                    ButtonKind::Secondary,
                    live.as_ref(),
                    move |window, cx| super::declared(&p, &model, window, cx),
                ));
            } else {
                match &row.lookup {
                    Lookup::Idle | Lookup::Failed(_) => {
                        let (label, input) = match (lookup, &m.sha256) {
                            (Some(input), _) => ("Look up", Some(input)),
                            (None, Some(sha)) => (
                                "Find on Civitai",
                                Some(SourceInput::CivitaiHash {
                                    sha256: sha.as_str().to_owned(),
                                }),
                            ),
                            (None, None) => ("Look up", None),
                        };
                        if let Some(input) = input {
                            actions = actions.child(
                                text_button(("need-lookup", ix), label, true, !offline).on_click(
                                    cx.listener(move |this, _, _, cx| {
                                        this.lookup(ix, input.clone(), cx)
                                    }),
                                ),
                            );
                        }
                        if let Lookup::Failed(e) = &row.lookup {
                            details = Some(small(e.clone(), tk::ColorRole::Error));
                        }
                    }
                    Lookup::Busy => details = Some(small("Looking it up…", tk::ColorRole::Muted)),
                    Lookup::Choose { repo, choices } => {
                        let me = cx.entity();
                        let choose = move |input, cx: &mut App| {
                            me.update(cx, |this, cx| this.lookup(ix, input, cx))
                        };
                        details = Some(get::choices("need-choose", repo, choices, Rc::new(choose)));
                    }
                    Lookup::Found(found) => {
                        let differs = matches!(
                            (&m.sha256, found.files.first().and_then(|f| f.sha256.as_ref())),
                            (Some(want), Some(got)) if want.as_str() != got
                        );
                        let page = found.license.as_ref().and_then(|l| l.url.clone());
                        let page = page.or_else(|| found.page.clone());
                        details = Some(
                            get::about(found)
                                .when(differs, |d| {
                                    d.child(small(
                                        "The source now has a different file than the one the workflow was saved with.",
                                        tk::ColorRole::Warn,
                                    ))
                                })
                                .children(page.map(|url| {
                                    div().flex().child(controls::link(
                                        ("need-terms", ix),
                                        "Read the licence",
                                        move |_, cx| cx.open_url(&url),
                                    ))
                                })),
                        );
                        actions =
                            actions.child(get::download_link(("need-download", ix), found, cx));
                    }
                }
            }
        }
        div()
            .flex()
            .flex_col()
            .gap(theme::px_space(tk::Space::Xxs))
            .child(
                div()
                    .flex()
                    .items_center()
                    .gap(theme::px_space(tk::Space::S))
                    .child(
                        div()
                            .flex_1()
                            .min_w_0()
                            .overflow_hidden()
                            .text_ellipsis()
                            .whitespace_nowrap()
                            .type_role(tk::TypeRole::Ui)
                            .child(name),
                    )
                    .child(
                        div()
                            .flex_none()
                            .type_role(tk::TypeRole::Value)
                            .text_color(theme::color(tk::ColorRole::Muted))
                            .child(size),
                    ),
            )
            .child(small(
                format!("{} · {state}", crate::display::words(m.kind.as_str())),
                tk::ColorRole::Muted,
            ))
            .child(small(sources, tk::ColorRole::Muted))
            .children(details)
            .child(actions)
    }
}

impl Render for Needs {
    fn render(&mut self, _window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let offline = NetworkSettings::load().offline;
        let offers = self.rows.iter().any(Row::offers);
        let open = self.rows.iter().any(|r| !r.offers());
        let rows: Vec<Div> = (0..self.rows.len())
            .map(|ix| self.render_row(ix, &self.rows[ix], offline, cx))
            .collect();
        div()
            .flex()
            .flex_col()
            .gap(theme::px_space(tk::Space::M))
            .px(crate::rows::inset())
            .pb(theme::px_space(tk::Space::M))
            .when(offline, |d| {
                d.child(
                    div()
                        .type_role(tk::TypeRole::UiSmall)
                        .text_color(theme::color(tk::ColorRole::Warn))
                        .child("Graft is set to work offline (Preferences > Network): lookups are off."),
                )
            })
            .children(self.render_all(cx))
            .children(offers.then(|| get::target(cx)).flatten())
            .children((offers && crate::panels::PanelKind::Assistant.enabled()).then(|| {
                // Everything this workflow needs, in one question: the words go into the Assistant's box.
                div().flex().child(
                    text_button("needs-ask", "Install what this needs with the Assistant", false, true).on_click(
                        |_, window, cx| crate::assistant::ask(crate::assistant::Ask::install(), window, cx),
                    ),
                )
            }))
            .children(rows)
            .when(open, |d| {
                d.child(
                    div()
                        .type_role(tk::TypeRole::UiSmall)
                        .text_color(theme::color(tk::ColorRole::Muted))
                        .child("Any file of these kinds will do: download one below, or choose yours on the node."),
                )
            })
    }
}

/// The workflow on screen needs checkpoints of these names, for the tests.
#[cfg(test)]
pub(crate) fn preset(names: &[&str], cx: &mut App) {
    let needs = names.iter().map(|name| Need {
        model: serde_json::from_value(serde_json::json!({"name": name, "kind": "checkpoint"}))
            .expect("a model reference"),
        state: NeedState::Missing,
        sources: Vec::new(),
        offer: None,
    });
    let needs = needs.collect();
    if let Some(view) = view() {
        view.update(cx, |n, cx| n.set(needs, cx));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use core::prelude::v1::test;

    #[gpui_kit::test]
    fn an_open_slot_offers_the_declared_model_that_fits_it(cx: &mut TestAppContext) {
        let declared: graft_types::DeclaredModel = serde_json::from_value(serde_json::json!({
            "id": "encoder", "title": "An encoder", "kind": "text_encoder", "arch": "qwen3vl_8b",
            "source": {"type": "hugging_face", "repo": "o/n", "revision": "c0"},
            "files": [{"path": "te/encoder.safetensors", "size": 3, "sha256": "a".repeat(64)}]
        }))
        .expect("a declaration");
        let offer =
            graft_registry::DeclaredEntry::new(graft_types::PluginName::new("test.pack"), declared);
        cx.update(|cx| {
            install(cx);
            let view = view().expect("installed");
            for (offer, offered) in [(None, false), (Some(offer), true)] {
                let model =
                    serde_json::json!({"name": "*", "kind": "text_encoder", "arch": "qwen3vl_8b"});
                let need = Need {
                    model: serde_json::from_value(model).expect("a model reference"),
                    state: NeedState::Missing,
                    sources: Vec::new(),
                    offer,
                };
                view.update(cx, |n, cx| n.set(vec![need], cx));
                assert_eq!(offers(cx), offered);
            }
        });
    }

    #[gpui_kit::test]
    fn a_model_that_is_still_missing_keeps_its_lookup(cx: &mut TestAppContext) {
        cx.update(|cx| {
            install(cx);
            preset(&["a", "b"], cx);
            let view = view().expect("installed");
            view.update(cx, |n, _| {
                n.rows[1].lookup = Lookup::Failed("no such file".into())
            });
            preset(&["b", "c"], cx);
            let rows = &view.read(cx).rows;
            let names: Vec<&str> = rows.iter().map(|r| r.need.model.name.as_str()).collect();
            assert_eq!(names, ["b", "c"]);
            assert!(matches!(rows[0].lookup, Lookup::Failed(_)));
            assert!(matches!(rows[1].lookup, Lookup::Idle));
        });
    }
}
