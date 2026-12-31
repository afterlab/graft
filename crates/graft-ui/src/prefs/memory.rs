//! Preferences > Performance > Memory: how models use the graphics card, and what models and results may take of the memory
//! (`[workers]` and `[cache]` of the config file). The limits of the results hold at once; Python reads the rest when it
//! starts, and the bar of the window offers that.

use gpui_kit::*;
use graft_core::config::{CacheSection, WorkersSection};

use super::performance::pick;
use super::rows::{Row, Section, choice, section};
use super::{PrefsWindow, store};
use crate::memory::gib;

/// The config's names of the ways to use the card, with the choice shown for each.
const MODES: [(&str, &str); 4] = [("auto", "Automatic"), ("gpu", "Whole model on the card"), ("model_offload", "Whole model, only while it works"), ("sequential_offload", "In parts, uses the least")];

/// A limit in the config: MB, 0 for the choice beside the sizes, not set for Automatic.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Memory {
    Models,
    KeepFree,
    Results,
    ResultsOnCard,
}

/// GB (10^9 bytes, as every size on screen) as the MB (2^20 bytes) of the config.
fn mb(gb: u64) -> u64 {
    (gb * 1_000_000_000) >> 20
}

impl Memory {
    pub fn row(self) -> &'static str {
        match self {
            Memory::Models => "memory-models",
            Memory::KeepFree => "memory-free",
            Memory::Results => "memory-results",
            Memory::ResultsOnCard => "memory-card",
        }
    }

    fn offered(self) -> &'static [u64] {
        match self {
            Memory::Models => &[4, 8, 12, 16, 24, 32, 48, 64, 96, 128],
            Memory::KeepFree => &[1, 2, 4, 8, 16, 32],
            Memory::Results => &[1, 2, 4, 8, 16, 32],
            Memory::ResultsOnCard => &[1, 2, 4, 8],
        }
    }

    fn zero(self) -> &'static str {
        match self {
            Memory::Models => "No limit",
            Memory::KeepFree => "Do not check",
            Memory::Results | Memory::ResultsOnCard => "Nothing",
        }
    }

    fn key(self) -> (&'static str, &'static str) {
        match self {
            Memory::Models => ("workers", "ram_budget_mb"),
            Memory::KeepFree => ("cache", "memory_keep_free_mb"),
            Memory::Results => ("cache", "memory_mb"),
            Memory::ResultsOnCard => ("cache", "memory_vram_mb"),
        }
    }

    fn of<'a>(self, workers: &'a mut WorkersSection, cache: &'a mut CacheSection) -> &'a mut Option<u64> {
        match self {
            Memory::Models => &mut workers.ram_budget_mb,
            Memory::KeepFree => &mut cache.memory_keep_free_mb,
            Memory::Results => &mut cache.memory_mb,
            Memory::ResultsOnCard => &mut cache.memory_vram_mb,
        }
    }

    /// What Automatic comes to on a machine with `ram` bytes.
    fn automatic(self, ram: Option<u64>) -> String {
        let results = CacheSection::default().result_limits(ram);
        let size = match self {
            Memory::Models => WorkersSection::default().models_ram(ram),
            Memory::KeepFree => Some(results.keep_free),
            Memory::Results => Some(results.ram),
            Memory::ResultsOnCard => None,
        };
        size.map_or_else(|| "Automatic".into(), |b| format!("Automatic ({})", gib(b)))
    }

    /// The choices in their order: Automatic, the sizes this machine has room for with the one of the file among them,
    /// and what 0 stands for.
    fn choices(self, now: Option<u64>, ram: Option<u64>) -> Vec<(Option<u64>, String)> {
        let sizes = self.offered().iter().filter(|gb| self == Memory::ResultsOnCard || ram.is_none_or(|r| **gb * 1_000_000_000 < r));
        let mut sizes: Vec<(u64, String)> = sizes.map(|gb| (mb(*gb), format!("{gb} GB"))).collect();
        if let Some(now) = now.filter(|n| *n > 0 && !sizes.iter().any(|(s, _)| s == n)) {
            sizes.push((now, crate::memory::size_text(now << 20)));
            sizes.sort_unstable();
        }
        let sizes = sizes.into_iter().map(|(mb, label)| (Some(mb), label));
        [(None, self.automatic(ram))].into_iter().chain(sizes).chain([(Some(0), self.zero().to_owned())]).collect()
    }
}

impl PrefsWindow {
    pub(super) fn memory_section(&self, cx: &Context<Self>) -> Section {
        let now = &self.perf.workers.memory_mode;
        let mode = MODES.iter().map(|(v, _)| *v).find(|v| v == now).unwrap_or("custom");
        let rows = [
            pick(
                self.worker_row("memory_mode", "Models on the graphics card", "Automatic keeps a model whole when it fits, else in parts. A run that still runs out of memory is tried again with less.", cx)
                    .words("vram gpu offload lowvram highvram out of memory"),
                &MODES,
                mode,
                |this, name, cx| this.set_worker("memory_mode", name, cx),
            )
            .reset(mode != "auto", |this, _, cx| this.set_worker("memory_mode", "auto", cx)),
            self.memory_row(Memory::Models, "Models kept in RAM", "They start faster the next time. Above the limit they are read from the disk again.", cx).words("ram memory limit budget cache models"),
            self.memory_row(Memory::KeepFree, "RAM for other programs", "With less than this left, Graft lets go of old results, then of models that wait.", cx).words("ram memory reserve free limit"),
            self.memory_row(Memory::Results, "Results kept in RAM", "Steps that did not change are not run again.", cx).words("ram memory cache reuse limit"),
            self.memory_row(Memory::ResultsOnCard, "Results kept on the graphics card", "Automatic takes a tenth of the card, at most 2 GB.", cx).words("vram gpu memory cache reuse limit"),
        ];
        section("Memory", rows)
    }

    fn memory_row(&self, limit: Memory, title: &'static str, about: &'static str, cx: &Context<Self>) -> Row {
        let now = *limit.of(&mut self.perf.workers.clone(), &mut self.perf.cache.clone());
        let ram = graft_core::host::ram().map(|(_, total)| total);
        let all = limit.choices(now, ram);
        let shown = all.iter().map(|(v, label)| choice(label.clone(), *v == now)).collect();
        self.worker_row(limit.row(), title, about, cx)
            .dropdown(shown, move |this, i, cx| this.set_memory(limit, all[i].0, cx))
            .reset(now.is_some(), move |this, _, cx| this.set_memory(limit, None, cx))
    }

    pub(super) fn set_memory(&mut self, limit: Memory, mb: Option<u64>, cx: &mut Context<Self>) {
        *limit.of(&mut self.perf.workers, &mut self.perf.cache) = mb;
        if matches!(limit, Memory::Models | Memory::KeepFree) {
            self.perf.changed.insert(limit.row());
        }
        let (table, key) = limit.key();
        self.save_config(limit.row(), cx, |doc| match mb {
            Some(mb) => store::set(doc, table, key, toml_edit::value(mb as i64)),
            None => store::unset(doc, table, key),
        });
        if let Some(engine) = self.engine(cx) {
            engine.set_memory(&self.perf.workers, &self.perf.cache);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{Memory, gib, mb};

    #[test]
    fn the_sizes_fit_the_machine_and_the_one_of_the_file_is_kept() {
        let labels = |limit: Memory, now, ram| limit.choices(now, ram).into_iter().map(|(_, l)| l).collect::<Vec<_>>();
        let small = Some(16_000_000_000);
        assert_eq!(labels(Memory::Models, None, small), ["Automatic (9.6 GB)", "4 GB", "8 GB", "12 GB", "No limit"]);
        assert_eq!(labels(Memory::Results, Some(3000), small), ["Automatic (2.0 GB)", "1 GB", "2 GB", "3.1 GB", "4 GB", "8 GB", "Nothing"]);
        assert_eq!(labels(Memory::ResultsOnCard, None, small)[0], "Automatic");
    }

    /// The size chosen here is the size the memory card of the status bar shows.
    #[test]
    fn a_size_is_the_same_everywhere() {
        assert_eq!(gib(mb(8) << 20), "8.0 GB");
    }
}
