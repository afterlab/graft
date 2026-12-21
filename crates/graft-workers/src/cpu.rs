//! What the processor says about itself, where a library in the worker would believe it and die.

/// oneDNN (PyTorch's CPU kernels) without AMX, everything below it kept.
const WITHOUT_AMX: (&str, &str) = ("ONEDNN_MAX_CPU_ISA", "AVX512_CORE_FP16");

/// The variable a worker needs on this machine, or `None`. Some virtual machines (Windows on Azure, Xeon Platinum 8573C) promise
/// AMX but have no tile palette for it; oneDNN believes the promise, and the first bf16 product on the CPU ends the process with an
/// illegal instruction (0xc000001d). See uxlfoundation/oneDNN#5689 and actions/runner-images#14483.
pub(crate) fn worker_env() -> Option<(&'static str, &'static str)> {
    #[cfg(target_arch = "x86_64")]
    if amx_without_tiles(|leaf| std::arch::x86_64::__cpuid_count(leaf, 0)) {
        return Some(WITHOUT_AMX);
    }
    None
}

#[cfg(target_arch = "x86_64")]
fn amx_without_tiles(cpuid: impl Fn(u32) -> std::arch::x86_64::CpuidResult) -> bool {
    const AMX_TILE: u32 = 1 << 24; // leaf 7, EDX
    const TILES: u32 = 0x1D; // EAX: the highest palette
    let top = cpuid(0).eax;
    top >= 7 && cpuid(7).edx & AMX_TILE != 0 && (top < TILES || cpuid(TILES).eax == 0)
}

#[cfg(all(test, target_arch = "x86_64"))]
mod tests {
    use super::*;
    use std::arch::x86_64::CpuidResult;

    /// A processor with these values in leaf 0 (EAX), leaf 7 (EDX) and leaf 0x1D (EAX).
    fn processor(top: u32, features: u32, palettes: u32) -> impl Fn(u32) -> CpuidResult {
        move |leaf| CpuidResult {
            eax: match leaf {
                0 => top,
                0x1D => palettes,
                _ => 0,
            },
            ebx: 0,
            ecx: 0,
            edx: if leaf == 7 { features } else { 0 },
        }
    }

    #[test]
    fn amx_counts_only_with_a_tile_palette() {
        // The Xeon 8573C of actions/runner-images#14483: AMX promised, leaf 0x1D empty.
        assert!(amx_without_tiles(processor(0x20, 0x23D1_4010, 0)));
        assert!(amx_without_tiles(processor(0x1C, 0x23D1_4010, 1)));
        // The same processor as it should be, one that does not promise AMX, and one too old to say.
        assert!(!amx_without_tiles(processor(0x20, 0x23D1_4010, 1)));
        assert!(!amx_without_tiles(processor(0x20, 0x20C1_4010, 0)));
        assert!(!amx_without_tiles(processor(6, 0x23D1_4010, 0)));
    }
}
