//! Model downloads in the app. There is one list, the engine's ([`EngineBridge::downloads`]: a workflow's files, a single
//! model, a link, the Assistant's models, an agent's), and one way onto it ([`ask`]). Its rows in the Models panel are
//! the shared controls of the library ([`super::controls`]).
//!
//! Two more parts of that panel are here: Install by link ([`get`]), by Hugging Face repo, Civitai version or link; and
//! the models the workflow on screen needs that are not installed ([`needs`]), with the sources the workflow recorded.
//! Before a save, [`stamp_models`] records each model's hash, size and download sources in the workflow
//! (`graft_core::sources::origins`).

mod ask;
mod get;
mod needs;
#[cfg(test)]
mod tests;

use gpui_kit::prelude::FluentBuilder as _;
use gpui_kit::*;
use graft_core::{Preparation, PrepareFileState, PrepareState};
use graft_tokens as tk;

use super::controls::{self, Live};
use crate::bridge::EngineBridge;
use crate::theme;

pub(crate) use ask::say;
#[cfg(any(test, feature = "dev"))]
pub(crate) use ask::show_question;
pub(crate) use ask::{clear, control_all, declared, download, prepare, press, token_stored};
pub(crate) use get::{GetModels, Said, engine, view as get_view};
#[cfg(test)]
pub(crate) use needs::preset as need;
pub(in crate::models) use needs::{count as needed, view as needs_view};

/// What the Models button of the status bar says.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct Status {
    /// Models the workflow on screen needs that are not installed.
    pub missing: usize,
    /// How far the running downloads are, in percent.
    pub percent: Option<u64>,
}

pub(crate) fn status(bridge: &EngineBridge, cx: &App) -> Status {
    let running = bridge.downloads().iter();
    let running = running.filter(|p| p.state == PrepareState::Downloading);
    let all = running.fold(None, |all: Option<(u64, u64)>, p| {
        let (done, total) = all.unwrap_or_default();
        Some((done + p.done_bytes, total + p.total_bytes))
    });
    Status {
        missing: needs::count(cx),
        percent: all.map(|(done, total)| (done * 100 / total.max(1)).min(100)),
    }
}

/// The download that is about this model now: on its way, paused, or stopped with a reason.
pub(crate) fn live(plugin: &str, model: &str, cx: &App) -> Option<Live> {
    let bridge = get::bridge()?;
    let all = bridge.read(cx).downloads();
    let now =
        |p: &&Preparation| !p.state.is_over() || p.state == PrepareState::Failed || p.stopping;
    all.iter().rev().filter(now).find_map(|p| {
        let mut files = p.files.iter();
        let at = files.position(|f| {
            f.plugin == plugin && f.model == model && f.state != PrepareFileState::Done
        })?;
        Some(Live {
            download: p.clone(),
            at,
        })
    })
}

/// Those that go on or ask for something, and those that are over.
pub(crate) fn sorted(all: &[Preparation]) -> (Vec<&Preparation>, Vec<&Preparation>) {
    let listed = all.iter().filter(|p| p.had_work());
    let (over, mut open): (Vec<_>, Vec<_>) = listed.partition(|p| {
        matches!(p.state, PrepareState::Done | PrepareState::Cancelled) && !p.stopping
    });
    // What runs is on top; the last one that ended too.
    open.sort_by_key(|p| p.state != PrepareState::Downloading);
    (open, over.into_iter().rev().collect())
}

/// The downloads in the panel: the open ones as cards, the finished ones under them with Clear list.
pub(super) fn rows(bridge: &Entity<EngineBridge>, cx: &App) -> Div {
    let (open, over) = sorted(bridge.read(cx).downloads());
    div()
        .w_full()
        .flex()
        .flex_col()
        .gap(theme::px_space(tk::Space::S))
        .children(open.into_iter().map(|p| controls::download_row(p, None)))
        .when(!over.is_empty(), |d| {
            d.child(controls::finished_heading()).child(controls::table(
                over.into_iter()
                    .map(|p| controls::finished_row(p, None, None)),
            ))
        })
}

pub(super) fn count(bridge: &Entity<EngineBridge>, cx: &App) -> usize {
    let all = bridge.read(cx).downloads().iter();
    all.filter(|p| p.had_work()).count()
}

pub(crate) fn attach(bridge: &Entity<EngineBridge>, cx: &mut App) {
    get::attach(bridge, cx);
}

// Mount points from C0-ui (SM21).
pub(crate) fn install(cx: &mut App) {
    get::install(cx);
    needs::install(cx);
}

/// The workflow on screen, after every change of it: the panel lists the models it names that are not
/// installed, with download offers. `id`: the document it is in the engine.
pub(crate) fn workflow_shown(
    doc: std::sync::Arc<graft_graph::GraphDoc>,
    id: Option<graft_core::DocId>,
    cx: &mut App,
) {
    needs::shown(doc, id, cx);
}

/// Before a save or an export: every model reference records the hash, size and download sources of
/// the file it resolves to.
pub(crate) fn stamp_models(engine: &graft_core::LocalEngine, doc: &mut graft_graph::GraphDoc) {
    let n = graft_core::sources::origins::stamp(doc, &engine.models());
    if n > 0 {
        tracing::debug!("recorded hashes and sources of {n} model reference(s)");
    }
}

pub(crate) fn menu_items(_section: crate::mounts::Section) -> Vec<gpui_kit::MenuItem> {
    Vec::new()
}
