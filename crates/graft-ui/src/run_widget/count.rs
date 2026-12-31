//! How many runs: plus doubles, minus halves, a typed number is taken as it is or refused.

use graft_graph::MAX_RUN_COUNT;

/// What the text of the count field means.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Typed {
    Count(u32),
    /// More than the queue takes: said, never cut down silently.
    TooMany,
    /// Not a whole number.
    Nothing,
}

pub(crate) fn typed(text: &str) -> Typed {
    let digits = text.trim();
    if digits.is_empty() || !digits.bytes().all(|b| b.is_ascii_digit()) {
        return Typed::Nothing;
    }
    match digits.parse::<u32>() {
        Ok(n) if n <= MAX_RUN_COUNT => Typed::Count(n.max(1)),
        _ => Typed::TooMany,
    }
}

/// Plus: twice as many.
pub(crate) fn more(count: u32) -> u32 {
    count.saturating_mul(2).clamp(1, MAX_RUN_COUNT)
}

/// Minus: half as many, rounded down.
pub(crate) fn fewer(count: u32) -> u32 {
    (count / 2).max(1)
}

/// `by` steps up (or down) from `count`, held to 1 and the limit.
pub(crate) fn stepped(count: u32, by: i64) -> u32 {
    (i64::from(count) + by).clamp(1, i64::from(MAX_RUN_COUNT)) as u32
}

/// The counts one click away; the last place is the last other number that was used.
pub(crate) fn places(last: Option<u32>) -> [u32; 6] {
    let mut out = [1, 4, 10, 50, 100, 500];
    if let Some(n) = last.filter(|n| !out[..5].contains(n)) {
        out[5] = n;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use core::prelude::v1::test;

    #[test]
    fn plus_doubles_and_minus_halves() {
        let n = [1, 3, 380, 5000, 9999];
        assert_eq!(n.map(more), [2, 6, 760, 9999, 9999]);
        assert_eq!(n.map(fewer), [1, 1, 190, 2500, 4999]);
    }

    #[test]
    fn a_typed_count_is_taken_as_it_is_or_refused() {
        assert_eq!(typed("380"), Typed::Count(380));
        assert_eq!(typed(" 007 "), Typed::Count(7));
        assert_eq!(typed("0"), Typed::Count(1));
        assert_eq!(typed("9999"), Typed::Count(9999));
        for over in ["10000", "73800", "99999999999999999999999"] {
            assert_eq!(typed(over), Typed::TooMany, "{over}");
        }
        for bad in ["", "  ", "abc", "1.5", "-3", "4x", "٣"] {
            assert_eq!(typed(bad), Typed::Nothing, "{bad:?}");
        }
    }

    #[test]
    fn steps_stay_inside_one_and_the_limit() {
        assert_eq!((stepped(1, -1), stepped(2, 1), stepped(5, -10)), (1, 3, 1));
        assert_eq!((stepped(9999, 1), stepped(380, 10)), (9999, 390));
    }

    #[test]
    fn the_last_place_is_a_number_the_list_does_not_have() {
        assert_eq!(places(Some(380)), [1, 4, 10, 50, 100, 380]);
        assert_eq!(places(Some(50)), places(None));
    }
}
