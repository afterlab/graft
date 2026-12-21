//! The words of the model picker, the first screen and the failures: pure, so that a test can read them.
//! Simple English, no technical terms (never "tokens", "quantisation" or "GGUF").

use graft_assistant::models::Fit;
use graft_types::fs_util::size_label;

/// `NVIDIA GeForce RTX 4090` as people say it: `RTX 4090`.
pub fn card_name(full: &str) -> String {
    let mut name = full.trim();
    for brand in ["NVIDIA ", "GeForce "] {
        name = name.strip_prefix(brand).unwrap_or(name);
    }
    name.to_owned()
}

/// What the picker says of a model on this PC. `card` is the card's full name, when there is one.
pub fn fit(fit: Fit, card: Option<&str>) -> String {
    match (fit, card) {
        (Fit::Card { .. }, Some(card)) => format!("Fits your {}", card_name(card)),
        (Fit::Card { .. }, None) => "Fits this PC".to_owned(),
        (Fit::Slow, _) => "Slow on this PC".to_owned(),
        (Fit::No, Some(_)) => "Too large for this PC".to_owned(),
        (Fit::No, None) => "Needs an NVIDIA graphics card".to_owned(),
    }
}

/// "2 min left" for the bytes still to come at the speed so far; nothing while the speed is not known.
pub fn time_left(left: u64, per_second: u64) -> Option<String> {
    if per_second == 0 || left == 0 {
        return None;
    }
    let secs = left.div_ceil(per_second);
    Some(match secs {
        0..=59 => format!("{secs} s left"),
        60..=3599 => format!("{} min left", secs.div_ceil(60)),
        _ => format!(
            "{} h {} min left",
            secs / 3600,
            (secs % 3600).div_ceil(60) % 60
        ),
    })
}

/// "3.1 of 6.6 GB, 2 min left": both numbers in the unit of the whole.
pub fn progress(done: u64, total: u64, per_second: u64) -> String {
    let both = |n: u64| size_label(n);
    let (whole, so_far) = (both(total), both(done.min(total)));
    // "3.1 GB of 6.6 GB" reads heavy: drop the first unit when it is the same.
    let so_far = match (so_far.rsplit_once(' '), whole.rsplit_once(' ')) {
        (Some((n, a)), Some((_, b))) if a == b => n.to_owned(),
        _ => so_far,
    };
    match time_left(total.saturating_sub(done), per_second) {
        Some(left) => format!("{so_far} of {whole}, {left}"),
        None => format!("{so_far} of {whole}"),
    }
}

/// What a download that stands still tells.
pub fn paused(kept: u64, total: u64) -> String {
    format!("Paused at {}", progress(kept, total, 0))
}

/// Not enough room for a download: what is needed, what is free.
pub fn no_room(needed: u64, free: u64) -> String {
    format!("{} needed, {} free", size_label(needed), size_label(free))
}

/// A byte count as the picker writes it.
pub fn size(bytes: u64) -> String {
    size_label(bytes)
}

#[cfg(test)]
mod tests {
    use super::*;

    const GB: u64 = 1_000_000_000;

    #[test]
    fn a_card_is_named_as_people_say_it() {
        assert_eq!(card_name("NVIDIA GeForce RTX 4090"), "RTX 4090");
        assert_eq!(card_name("NVIDIA RTX A2000 Laptop"), "RTX A2000 Laptop");
        assert_eq!(card_name("Quadro P620"), "Quadro P620");
    }

    #[test]
    fn each_fit_has_its_words() {
        let card = Some("NVIDIA GeForce RTX 4090");
        assert_eq!(
            fit(Fit::Card { context: 32768 }, card),
            "Fits your RTX 4090"
        );
        assert_eq!(fit(Fit::Card { context: 16384 }, None), "Fits this PC");
        assert_eq!(fit(Fit::Slow, card), "Slow on this PC");
        assert_eq!(fit(Fit::No, card), "Too large for this PC");
        assert_eq!(fit(Fit::No, None), "Needs an NVIDIA graphics card");
    }

    #[test]
    fn time_left_is_in_the_unit_that_reads_best() {
        assert_eq!(time_left(100, 0), None);
        assert_eq!(time_left(0, 10), None);
        assert_eq!(
            time_left(30 * GB / 100, GB / 100).as_deref(),
            Some("30 s left")
        );
        assert_eq!(time_left(100 * GB, GB / 2).as_deref(), Some("4 min left"));
        assert_eq!(time_left(16 * GB, GB / 100).as_deref(), Some("27 min left"));
        assert_eq!(
            time_left(36 * GB, GB / 100).as_deref(),
            Some("1 h 0 min left")
        );
    }

    #[test]
    fn progress_names_the_unit_once() {
        assert_eq!(progress(3_100_000_000, 6_600_000_000, 0), "3.1 of 6.6 GB");
        let with_time = progress(3_100_000_000, 6_600_000_000, 30_000_000);
        assert!(
            with_time.starts_with("3.1 of 6.6 GB, ") && with_time.ends_with(" left"),
            "{with_time}"
        );
        // Different units keep both.
        assert!(
            progress(900_000_000, 1_500_000_000, 0).contains("MB of"),
            "{}",
            progress(900_000_000, 1_500_000_000, 0)
        );
        assert_eq!(paused(GB, 2 * GB), "Paused at 1.0 of 2.0 GB");
    }

    #[test]
    fn no_room_says_both_numbers() {
        assert_eq!(
            no_room(6_600_000_000, 2_100_000_000),
            "6.6 GB needed, 2.1 GB free"
        );
    }
}
