//! What only the file name of a Wan model says. The two Wan 2.2 A14B experts have one shape between them, and the
//! text-to-video ones the shape of Wan 2.1 T2V 14B; the header rules (`families/wan/rules.py`) tell the rest apart.

use super::{Detected, ModelEntry, hint::FolderHint};

/// The words of a Wan 2.2 A14B file, as the loader reads them (`families/wan/config.py`).
const A14B_WORDS: &[&str] = &["wan2.2", "wan2_2", "wan22", "wan-2.2", "wan_2.2", "a14b"];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Expert {
    High,
    Low,
}

/// The expert a file name (or a `LoadWanModel` `expert` choice) says: `high_noise`, `HighNoise`, `-low.`.
pub(super) fn expert_of(name: &str) -> Option<Expert> {
    let name = name.to_lowercase();
    let words: Vec<&str> = name
        .split(|c: char| !c.is_ascii_alphanumeric())
        .filter(|w| !w.is_empty())
        .collect();
    let says = |word: &str| {
        words
            .iter()
            .any(|w| *w == word || w.ends_with(&format!("{word}noise")))
    };
    match (says("high"), says("low")) {
        (true, false) => Some(Expert::High),
        (false, true) => Some(Expert::Low),
        _ => None,
    }
}

/// Whether a file name says Wan 2.2 A14B: its words, or an expert's.
pub(super) fn says_a14b(name: &str) -> bool {
    let lower = name.to_lowercase();
    A14B_WORDS.iter().any(|w| lower.contains(w)) || expert_of(&lower).is_some()
}

/// The releases that share a header with another one, told apart by the file name.
pub(super) fn wan_lineage(d: &mut Detected, hint: &FolderHint) {
    if d.kind.as_str() != "diffusion_model" || d.arch.as_ref().is_none_or(|a| a.as_str() != "wan21")
    {
        return;
    }
    let (Some(name), Some(subtype)) = (hint.name.as_deref(), d.subtype.as_deref()) else {
        return;
    };
    let (variant, what) = match subtype {
        "t2v14b" if says_a14b(name) => ("a14b_t2v", "Wan 2.2 A14B"),
        "vace14b" if says_a14b(name) => ("vace_a14b", "Wan 2.2 A14B"),
        "i2v14b" if name.contains("magref") => ("magref14b", "MAGREF"),
        "i2v14b" if name.contains("fun") => ("fun14b", "Fun"),
        _ => return,
    };
    d.subtype = Some(variant.into());
    d.rule = format!("{} (file name says {what})", d.rule);
}

/// The variant of a transformer whose rule names one below its family: `wan21.i2v14b`.
pub(super) fn variant_id(e: &ModelEntry) -> Option<String> {
    let d = &e.detected;
    match (d.kind.as_str(), &d.arch, &d.subtype) {
        ("diffusion_model", Some(arch), Some(sub)) => Some(format!("{arch}.{sub}")),
        _ => None,
    }
}

/// Whether a file is one of the Wan 2.2 A14B experts.
pub(super) fn is_a14b(e: &ModelEntry) -> bool {
    e.detected
        .subtype
        .as_deref()
        .is_some_and(|s| s.contains("a14b"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn expert_names() {
        for name in [
            "wan2.2_t2v_high_noise_14B.safetensors",
            "Wan2.2-T2V-A14B-HighNoise-Q4_K_M.gguf",
            "my-a14b-high.safetensors",
            "wan2.2_high_noise",
        ] {
            assert_eq!(expert_of(name), Some(Expert::High), "{name}");
            assert!(says_a14b(name), "{name}");
        }
        assert_eq!(expert_of("a14b_LOW.safetensors"), Some(Expert::Low));
        for name in ["slow_motion.safetensors", "wan2.1_t2v_14B.safetensors"] {
            assert_eq!(expert_of(name), None, "{name}");
            assert!(!says_a14b(name), "{name}");
        }
    }
}
