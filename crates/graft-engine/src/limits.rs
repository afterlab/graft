//! How much memory Graft lets results and models take: shares of the machine's RAM, so that a small machine
//! and a large one both keep room for everything else that runs on them.

use serde::{Deserialize, Serialize};

const GIB: u64 = 1 << 30;
/// Assumed when the system does not say how much RAM it has.
const UNKNOWN_RAM: u64 = 16 * GIB;

/// The bounds of the in-memory result cache. A result a running job still needs is never dropped for them.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ResultLimits {
    /// Cached results (node entries).
    pub entries: usize,
    /// Bytes of results in RAM, the workers' and the engine's own.
    pub ram: u64,
    /// Bytes of results on the accelerator; `None`: a tenth of the card, at most 2 GiB.
    pub vram: Option<u64>,
    /// System memory that stays available: below it the oldest results go, whatever `ram` says.
    pub keep_free: u64,
}

impl ResultLimits {
    /// The defaults on a machine with `total` bytes of RAM: an eighth of it for results (1 to 16 GiB), an
    /// eighth kept free (1 to 8 GiB).
    pub fn for_ram(total: Option<u64>) -> Self {
        let total = total.unwrap_or(UNKNOWN_RAM);
        Self {
            entries: 2048,
            ram: (total / 8).clamp(GIB, 16 * GIB),
            vram: None,
            keep_free: (total / 8).clamp(GIB, 8 * GIB),
        }
    }

    /// The bound on the accelerator, for a card of `total` bytes (`None`: not known yet).
    pub fn vram_limit(&self, total: Option<u64>) -> u64 {
        self.vram
            .unwrap_or_else(|| total.map_or(2 * GIB, |t| (t / 10).min(2 * GIB)))
    }
}

/// The default cap of the models kept in RAM: 60 % of it. With the results' eighth and the eighth kept free
/// that leaves at least a tenth of the machine unclaimed.
pub fn models_ram(total: Option<u64>) -> Option<u64> {
    total.map(|t| t / 10 * 6)
}

/// This machine's RAM in bytes.
pub fn machine_ram() -> Option<u64> {
    graft_workers::host::ram().map(|(_, total)| total)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_defaults_leave_room_on_every_machine() {
        for gib in [16, 24, 32, 48, 64, 96, 128, 256] {
            let total = gib * GIB;
            let l = ResultLimits::for_ram(Some(total));
            let models = models_ram(Some(total)).unwrap();
            assert!(l.ram >= GIB && l.ram <= 16 * GIB, "{gib} GiB: {l:?}");
            assert!(l.keep_free >= 2 * GIB, "{gib} GiB: {l:?}");
            assert!(
                l.ram + models + l.keep_free <= total / 100 * 90,
                "{gib} GiB: {l:?}, models {models}"
            );
        }
        // Even 4 GiB machines keep a few results, and an unknown size is taken as a small machine.
        assert_eq!(ResultLimits::for_ram(Some(4 * GIB)).ram, GIB);
        assert_eq!(
            ResultLimits::for_ram(None),
            ResultLimits::for_ram(Some(16 * GIB))
        );
        assert_eq!(models_ram(None), None);
    }

    #[test]
    fn the_card_keeps_at_most_a_tenth() {
        let l = ResultLimits::for_ram(Some(32 * GIB));
        assert_eq!(l.vram_limit(Some(8 * GIB)), 8 * GIB / 10);
        assert_eq!(l.vram_limit(Some(48 * GIB)), 2 * GIB);
        assert_eq!(l.vram_limit(None), 2 * GIB);
        let set = ResultLimits {
            vram: Some(GIB),
            ..l
        };
        assert_eq!(set.vram_limit(Some(48 * GIB)), GIB);
    }
}
