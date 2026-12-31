//! What the workflow on screen needs: the models it names that are not installed, each with the
//! download sources the workflow recorded (or the origin store knows by hash) and an offer to get it.
//! "Download all" fetches everything a pack declares for it in one go (the engine's `prepare`). A file no pack has is looked
//! up first (size, source, licence); a hashed model with no source can be looked up on
//! Civitai by its hash (only the hash is sent). Renamed or moved copies are found locally: files of the
//! same size that are not hashed yet are hashed (nothing leaves the machine).
//!
//! The card is at the top of the Models panel. It is read again when the workflow or the model folders change, so an
//! installed model leaves it.

use gpui_kit::prelude::FluentBuilder as _;
use gpui_kit::*;
use graft_core::sources::origins::{self, Need, NeedState};
use graft_core::sources::{self, NetworkSettings, Resolution, ResolvedModel, SourceInput};
use graft_core::{
    DocId, EngineApi as _, GraphSource, Preparation, PreparePlan, PrepareRequest, PrepareState,
};
use graft_graph::{GraphDoc, Origin};
use graft_tokens as tk;
use graft_types::fs_util::size_label;
use std::{cell::RefCell, rc::Rc, sync::Arc};

use super::get;
use crate::bridge::EngineBridge;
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

/// How many models the workflow on screen needs that are not installed.
pub(in crate::models) fn count(cx: &App) -> usize {
    view().map_or(0, |v| v.read(cx).rows.len())
}

/// The download that brings the models the workflow on screen misses, while it goes on.
pub(in crate::models) fn coming(bridge: &EngineBridge, cx: &App) -> Option<Preparation> {
    let view = view()?;
    view.read(cx).coming(bridge).cloned()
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
    /// The files it runs with that are here.
    present: Vec<String>,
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
            let (needs, present) = cx
                .background_executor()
                .spawn(async move {
                    (
                        origins::needs(&doc, &models),
                        origins::present(&doc, &models),
                    )
                })
                .await;
            this.update(cx, |this, cx| {
                if this.generation == generation {
                    this.present = present;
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

    /// The download that brings what is missing: the workflow's own, or one begun elsewhere (Start, the library, another
    /// workflow) that has all of it.
    fn getting<'a>(&self, all: &'a [Preparation]) -> Option<&'a Preparation> {
        let graph = self.doc.as_ref()?.id.as_str();
        let open = |p: &&Preparation| !p.state.is_over() || p.state == PrepareState::Failed;
        let brings = |p: &Preparation, plugin: &str, model: &str| {
            (p.files.iter()).any(|f| f.plugin == plugin && f.model == model)
        };
        let has_all = |p: &Preparation| {
            let wanted = self.plan.iter().flat_map(|plan| &plan.downloads);
            let mut wanted = wanted.filter(|d| d.chosen).peekable();
            wanted.peek().is_some() && wanted.all(|d| brings(p, &d.plugin, &d.model))
        };
        (all.iter().rev().filter(open)).find(|p| p.graph == graph || has_all(p))
    }

    /// The same while it goes on: not paused, not stopped.
    fn coming<'a>(&self, bridge: &'a EngineBridge) -> Option<&'a Preparation> {
        use PrepareState::{Downloading, Finishing};
        let p = self
            .getting(bridge.downloads())
            .filter(|_| !self.rows.is_empty())?;
        matches!(p.state, Downloading | Finishing).then_some(p)
    }

    /// Download all, which takes the place of its button while it goes on.
    fn render_all(&self, cx: &App) -> Option<Div> {
        let bridge = get::bridge()?;
        // How far it is stands under Downloads, right below.
        if let Some(p) = self.getting(bridge.read(cx).downloads()) {
            let now = words::standing(p);
            return Some(small(now.line, now.ink));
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
            .on_click(move |_, window, cx| super::prepare(req.clone(), title.clone(), window, cx));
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

    /// The name of a missing model and its size.
    fn name(row: &Row) -> (String, Option<u64>) {
        let m = &row.need.model;
        // A template's slot: any file of the kind will do.
        if !row.offers() {
            let kind = crate::display::sentence(m.kind.as_str());
            let what = match &m.arch {
                Some(a) => format!("{} {kind}", crate::models::arch_label(a.as_str())),
                None => kind,
            };
            return (format!("Any {what}"), None);
        }
        match &row.need.offer {
            // A slot a declared model fits reads as that model.
            Some(d) => (d.model.title.clone(), Some(d.model.total_bytes())),
            None => {
                let leaf = m.name.rsplit('/').next().unwrap_or(&m.name);
                (leaf.to_owned(), m.size)
            }
        }
    }

    /// Whether Download all brings it.
    fn is_planned(&self, row: &Row, cx: &App) -> bool {
        let Some(plan) = self.plan.as_ref().filter(|p| p.has_work()) else {
            return false;
        };
        let declared = match &row.need.offer {
            Some(d) => Some((d.plugin.to_string(), d.model.id.clone())),
            None => get::engine(cx).and_then(|e| row.need.plugin(&e.models())),
        };
        declared.is_some_and(|(plugin, model)| {
            let mut all = plan.downloads.iter();
            all.any(|d| d.chosen && d.plugin == plugin && d.model == model)
        })
    }

    fn render_row(&self, ix: usize, offline: bool, cx: &mut Context<Self>) -> Div {
        let row = &self.rows[ix];
        let (name, bytes) = Self::name(row);
        let (mut details, mut act) = (None, None);
        if matches!(row.local, Local::Searching) {
            let said = "Looking for a renamed copy…";
            details = Some(small(said, tk::ColorRole::Muted));
        } else if row.need.state == NeedState::Different {
            // Downloading would replace the installed file of the same name: never offered.
            details = Some(small(
                "A different file has this name. The workflow runs with it; choose another on the node.",
                tk::ColorRole::Muted,
            ));
        } else if !row.offers() {
            details = Some(small("Choose one on the node.", tk::ColorRole::Muted));
        } else if !self.is_planned(row, cx) {
            (details, act) = self.render_lookup(ix, offline, cx);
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
                    .child(div().flex_1().min_w_0().truncate().child(name))
                    .children(bytes.map(|b| small(size_label(b), tk::ColorRole::Muted).flex_none()))
                    .children(act),
            )
            .children(details)
    }

    /// For a file no pack has: where it may come from, asked first.
    fn render_lookup(
        &self,
        ix: usize,
        offline: bool,
        cx: &mut Context<Self>,
    ) -> (Option<Div>, Option<AnyElement>) {
        let row = &self.rows[ix];
        let m = &row.need.model;
        match &row.lookup {
            Lookup::Idle | Lookup::Failed(_) => {
                let known = row.need.lookup().map(|input| ("Look up", input));
                let hashed = m.sha256.as_ref().map(|sha| {
                    let sha256 = sha.as_str().to_owned();
                    ("Find on Civitai", SourceInput::CivitaiHash { sha256 })
                });
                let act = known.or(hashed);
                let said = match (&row.lookup, &act) {
                    (Lookup::Failed(e), _) => Some(small(e.clone(), tk::ColorRole::Error)),
                    (_, None) => Some(small(
                        "The workflow does not say where it is from.",
                        tk::ColorRole::Muted,
                    )),
                    _ => None,
                };
                let act = act.map(|(label, input)| {
                    text_button(("need-lookup", ix), label, true, !offline)
                        .on_click(
                            cx.listener(move |this, _, _, cx| this.lookup(ix, input.clone(), cx)),
                        )
                        .into_any_element()
                });
                (said, act)
            }
            Lookup::Busy => (Some(small("Looking it up…", tk::ColorRole::Muted)), None),
            Lookup::Choose { repo, choices } => {
                let me = cx.entity();
                let choose =
                    move |input, cx: &mut App| me.update(cx, |this, cx| this.lookup(ix, input, cx));
                let list = get::choices("need-choose", repo, choices, Rc::new(choose));
                (Some(list), None)
            }
            Lookup::Found(found) => {
                let differs = matches!(
                    (&m.sha256, found.files.first().and_then(|f| f.sha256.as_ref())),
                    (Some(want), Some(got)) if want.as_str() != got
                );
                let page = found.license.as_ref().and_then(|l| l.url.clone());
                let page = page.or_else(|| found.page.clone());
                let about = get::about(found)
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
                    }))
                    .child(get::download_link(("need-download", ix), found, cx));
                (Some(about), None)
            }
        }
    }
}

impl Render for Needs {
    fn render(&mut self, _window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let offline = NetworkSettings::load().offline;
        let planned: Vec<bool> = self.rows.iter().map(|r| self.is_planned(r, cx)).collect();
        // Something only a person or the Assistant can find.
        let open = (planned.iter().zip(&self.rows)).any(|(p, r)| !p && r.offers());
        let rows: Vec<Div> = (0..self.rows.len())
            .map(|ix| self.render_row(ix, offline && !planned[ix], cx))
            .collect();
        let here = self.present.iter().map(|name| {
            let leaf = name.rsplit('/').next().unwrap_or(name).to_owned();
            div()
                .flex()
                .items_center()
                .gap(theme::px_space(tk::Space::S))
                .child(div().flex_1().min_w_0().truncate().child(leaf))
                .child(small("Installed", tk::ColorRole::Ok).flex_none())
        });
        let title = self.doc.as_ref().map(|d| d.meta.title.clone());
        let title = title.filter(|t| !t.is_empty());
        let title = title.unwrap_or_else(|| "This workflow".to_owned());
        let (missing, all) = (self.rows.len(), self.rows.len() + self.present.len());
        let coming = get::bridge().is_some_and(|b| self.coming(b.read(cx)).is_some());
        let said = match (missing, all) {
            _ if coming => "What is missing is on its way".to_owned(),
            (1, 1) => "Its model file is missing".to_owned(),
            (1, all) => format!("1 of {all} files is missing"),
            (n, all) if n == all => format!("{n} files are missing"),
            (n, all) => format!("{n} of {all} files are missing"),
        };
        let ask = (open && crate::panels::PanelKind::Assistant.enabled()).then(|| {
            // Everything this workflow needs, in one question: the words go into the Assistant's box.
            controls::link(
                "needs-ask",
                "Ask the Assistant to find the rest",
                |window, cx| crate::assistant::ask(crate::assistant::Ask::install(), window, cx),
            )
        });
        let head = "This workflow needs";
        div()
            .flex()
            .flex_col()
            .gap(theme::px_space(tk::Space::Xs))
            .child(
                div()
                    .id("needs-heading")
                    .role(Role::Heading)
                    .aria_level(2)
                    .aria_label(head)
                    .type_role(tk::TypeRole::Ui)
                    .child(head),
            )
            .child(
                controls::card()
                    .debug_selector(|| "needs-card".to_owned())
                    .p(theme::px_space(tk::Space::M))
                    .gap(theme::px_space(tk::Space::S))
                    .child(
                        div()
                            .child(div().line_clamp(2).child(title))
                            .child(small(said, match coming {
                                true => tk::ColorRole::Muted,
                                false => tk::ColorRole::Warn,
                            })),
                    )
                    .children(rows)
                    .children(here)
                    .when(offline, |d| {
                        d.child(small(
                            "Graft works offline (Preferences > Network), so nothing can be downloaded.",
                            tk::ColorRole::Warn,
                        ))
                    })
                    .children(self.render_all(cx))
                    .children(ask.map(|a| div().flex().child(a))),
            )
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
                assert_eq!(view.read(cx).rows[0].offers(), offered);
            }
        });
    }

    /// Start and the library download for a template before it is opened: the workflow opened then must not ask for the same
    /// files again.
    #[gpui_kit::test]
    fn a_download_begun_elsewhere_counts_for_the_workflow(cx: &mut TestAppContext) {
        use graft_assistant::fake::prepare;
        let mut plan = prepare::plan();
        // The progress has the first four.
        plan.downloads.truncate(4);
        let mut p = prepare::progress()[1].clone();
        cx.update(|cx| {
            install(cx);
            preset(&["a"], cx);
            let view = view().expect("installed");
            view.update(cx, |n, _| {
                (n.doc, n.plan) = (Some(Arc::new(GraphDoc::new("Mine"))), Some(plan));
                assert_ne!(p.graph, n.doc.as_ref().expect("set").id.as_str());
                assert!(n.getting(std::slice::from_ref(&p)).is_some());
                let state = std::mem::replace(&mut p.state, PrepareState::Cancelled);
                assert!(n.getting(std::slice::from_ref(&p)).is_none(), "over");
                p.state = state;
                p.files.pop();
                assert!(
                    n.getting(std::slice::from_ref(&p)).is_none(),
                    "one is not in it"
                );
            });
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
