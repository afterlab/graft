//! Preferences > Storage: what Graft keeps on the disk besides your results, how much of it may stay, Clear, and the free
//! space the queue leaves (`[storage]` and `[cache] disk_gb` of the config file; the engine takes a change at once).

use gpui_kit::*;
use graft_core::{StorageLimits, StoragePart, StorageState, StorageUse};
use graft_tokens as tk;
use graft_types::fs_util::size_label;

use super::rows::{Row, Section, choice, section};
use super::{PrefsWindow, store};
use crate::dialog::{self, Ask};

const GB: u64 = 1_000_000_000;

/// One of the three limits.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Limit {
    Temp,
    Cache,
    KeepFree,
}

impl Limit {
    pub fn row(self) -> &'static str {
        match self {
            Limit::Temp => "storage-temp",
            Limit::Cache => "storage-cache",
            Limit::KeepFree => "storage-free",
        }
    }

    /// The choices in GB.
    fn offered(self) -> &'static [u64] {
        match self {
            Limit::Temp => &[0, 1, 2, 5, 10, 20, 50],
            Limit::Cache => &[0, 5, 10, 20, 50, 100, 200],
            Limit::KeepFree => &[0, 5, 10, 20, 50, 100],
        }
    }

    fn label(self, bytes: u64) -> String {
        match (self, bytes) {
            (Limit::Temp, 0) => "Only what is in use".into(),
            (Limit::Cache, 0) => "Nothing".into(),
            (Limit::KeepFree, 0) => "Do not check".into(),
            (Limit::KeepFree, _) => limit_label(bytes),
            _ => format!("At most {}", limit_label(bytes)),
        }
    }

    fn of(self, limits: &mut StorageLimits) -> &mut u64 {
        match self {
            Limit::Temp => &mut limits.temp,
            Limit::Cache => &mut limits.cache,
            Limit::KeepFree => &mut limits.keep_free,
        }
    }

    /// Its table and key in the config file.
    fn key(self) -> (&'static str, &'static str) {
        match self {
            Limit::Temp => ("storage", "temp_gb"),
            Limit::Cache => ("cache", "disk_gb"),
            Limit::KeepFree => ("storage", "keep_free_gb"),
        }
    }
}

/// "5 GB", without the decimals a measured size has.
fn limit_label(bytes: u64) -> String {
    if bytes.is_multiple_of(GB) { format!("{} GB", bytes / GB) } else { size_label(bytes) }
}

impl PrefsWindow {
    pub(super) fn storage_page(&self, cx: &Context<Self>) -> Vec<Section> {
        let state = self.storage.as_ref();
        let used = [
            self.used_row(Limit::Temp, "Previews and unfinished files", "Above the limit the oldest go first. A result you saved is never among them.", state.map(|s| s.temp), cx)
                .words("temporary temp files disk space session"),
            self.used_row(Limit::Cache, "Kept results", "Steps Graft need not run again. Without them a run only takes longer.", state.map(|s| s.cache), cx).words("cache disk space results reuse"),
        ];
        let mut free = self.limit_row(Limit::KeepFree, "Always keep free", "With less free space than this the queue pauses and goes on by itself when there is room.", cx).words("disk space reserve full pause queue");
        free = match state.and_then(|s| s.free) {
            Some(bytes) => free.value(format!("{} free now", size_label(bytes))),
            None => free,
        };
        if state.is_some_and(|s| s.paused.is_some()) {
            free = free.note("The queue is paused: there is less free space than this.", tk::ColorRole::Warn);
        }
        vec![section("Used by Graft", used), section("Free space", [free])]
    }

    fn limit_row(&self, limit: Limit, title: &'static str, about: &'static str, cx: &Context<Self>) -> Row {
        let mut limits = self.limits;
        let now = *limit.of(&mut limits);
        let default = *limit.of(&mut StorageLimits::default());
        let mut sizes: Vec<u64> = limit.offered().iter().map(|gb| gb * GB).collect();
        // A size typed into the settings file stays a choice.
        if !sizes.contains(&now) {
            sizes.push(now);
            sizes.sort_unstable();
        }
        let choices = sizes.iter().map(|b| choice(limit.label(*b), *b == now)).collect();
        self.row(limit.row(), title, about, cx).dropdown(choices, move |this, i, cx| this.set_limit(limit, sizes[i], cx)).reset(now != default, move |this, _, cx| this.set_limit(limit, default, cx))
    }

    fn used_row(&self, limit: Limit, title: &'static str, about: &'static str, used: Option<StorageUse>, cx: &Context<Self>) -> Row {
        let row = self.limit_row(limit, title, about, cx);
        let row = match used {
            Some(used) if used.limit > 0 => row.value(size_label(used.bytes)).full(used.bytes as f32 / used.limit as f32),
            Some(used) => row.value(size_label(used.bytes)),
            None => row.value("Measuring…"),
        };
        let some = used.is_some_and(|u| u.bytes > 0) && !self.busy;
        row.button("Clear…", some, move |this, window, cx| this.ask_clear(limit, window, cx))
    }

    pub(super) fn load_storage(&mut self, cx: &mut Context<Self>) {
        let Some(engine) = self.engine(cx) else { return };
        self.ask_storage(async move { engine.storage_state().await }, |_, state, _| state, cx);
    }

    /// Asks the engine something that answers with the storage as it is then. Answers come in any order: an older one
    /// does not replace what a newer question brought.
    pub(super) fn ask_storage<T: Send + 'static>(
        &mut self,
        answer: impl Future<Output = T> + Send + 'static,
        state: impl FnOnce(&mut Self, T, &mut Context<Self>) -> StorageState + 'static,
        cx: &mut Context<Self>,
    ) {
        self.storage_asked += 1;
        let asked = self.storage_asked;
        crate::rt::call(cx, answer, move |this, got, cx| {
            let state = state(this, got, cx);
            if asked > this.storage_heard {
                (this.storage_heard, this.storage) = (asked, Some(state));
            }
            cx.notify();
        });
    }

    pub(super) fn set_limit(&mut self, limit: Limit, bytes: u64, cx: &mut Context<Self>) {
        *limit.of(&mut self.limits) = bytes;
        let (table, key) = limit.key();
        // Whole numbers as such: that is how the file is written by hand.
        let gb: toml_edit::Value = if bytes.is_multiple_of(GB) { ((bytes / GB) as i64).into() } else { (bytes as f64 / GB as f64).into() };
        self.save_config(limit.row(), cx, |doc| store::set(doc, table, key, toml_edit::value(gb)));
        let Some(engine) = self.engine(cx) else { return };
        // The limits hold from this call on, so the last one chosen is the last one set.
        let set = engine.set_storage_limits(self.limits);
        self.ask_storage(set, |_, state, _| state, cx);
    }

    fn ask_clear(&mut self, limit: Limit, window: &mut Window, cx: &mut Context<Self>) {
        let (part, title, goes) = match limit {
            Limit::Cache => (StoragePart::Cache, "Clear the kept results?", "The next runs do every step again. Results you saved stay."),
            _ => (StoragePart::Temp, "Clear previews and unfinished files?", "Previews of runs that are done go, also from the Queue. Results you saved stay, and so does what a run uses now."),
        };
        let view = cx.entity();
        dialog::confirm(Ask::danger(title, "Clear").text(goes), window, cx, move |_, cx| view.update(cx, |this, cx| this.clear_part(limit.row(), part, cx)));
    }

    pub(super) fn clear_part(&mut self, row: &'static str, part: StoragePart, cx: &mut Context<Self>) {
        let Some(engine) = self.engine(cx) else { return };
        self.busy = true;
        self.say(row, "Clearing…", tk::ColorRole::Muted, cx);
        let cleared = async move { engine.clear_storage_part(part).await };
        let said = move |this: &mut Self, cleared: graft_core::StorageCleared, cx: &mut Context<Self>| {
            this.busy = false;
            let said = match cleared.bytes {
                0 => "Nothing could go: it is all in use now.".to_owned(),
                bytes => format!("Freed {}.", size_label(bytes)),
            };
            this.say(row, said, tk::ColorRole::Muted, cx);
            cleared.after
        };
        self.ask_storage(cleared, said, cx);
    }
}
