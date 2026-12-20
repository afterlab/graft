//! The list of earlier chats as the history shows it: the chats of this workflow first, then the others, each part by
//! day. Pure.

use graft_assistant::chats::Head;

/// The days since 1970-01-01 of a date written `YYYY-MM-DD` (the start of an RFC 3339 time).
pub fn day_number(date: &str) -> Option<i64> {
    let mut parts = date.get(..10)?.split('-');
    let (y, m, d): (i64, i64, i64) = (
        parts.next()?.parse().ok()?,
        parts.next()?.parse().ok()?,
        parts.next()?.parse().ok()?,
    );
    if !(1..=12).contains(&m) || !(1..=31).contains(&d) {
        return None;
    }
    // Days from civil, after Howard Hinnant.
    let y = if m <= 2 { y - 1 } else { y };
    let era = y.div_euclid(400);
    let yoe = y - era * 400;
    let doy = (153 * (m + if m > 2 { -3 } else { 9 }) + 2) / 5 + d - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    Some(era * 146_097 + doe - 719_468)
}

const WEEKDAYS: [&str; 7] = [
    "Thursday",
    "Friday",
    "Saturday",
    "Sunday",
    "Monday",
    "Tuesday",
    "Wednesday",
];
const MONTHS: [&str; 12] = [
    "Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec",
];

/// "Today", "Yesterday", the weekday for the rest of the week, else "12 Dec" (with the year when it is not this one).
pub fn day_label(date: &str, today: &str) -> String {
    let (Some(then), Some(now)) = (day_number(date), day_number(today)) else {
        return "Earlier".to_owned();
    };
    match now - then {
        i64::MIN..=0 => "Today".to_owned(),
        1 => "Yesterday".to_owned(),
        2..=6 => WEEKDAYS[then.rem_euclid(7) as usize].to_owned(),
        _ => {
            let month = date[5..7].parse::<usize>().unwrap_or(1).clamp(1, 12);
            let day = date[8..10].trim_start_matches('0');
            match date[..4] == today[..4] {
                true => format!("{day} {}", MONTHS[month - 1]),
                false => format!("{day} {} {}", MONTHS[month - 1], &date[..4]),
            }
        }
    }
}

/// Chats of one day.
#[derive(Debug, PartialEq)]
pub struct Day {
    pub label: String,
    pub chats: Vec<Head>,
}

/// A part of the list: the chats of this workflow, or the others.
#[derive(Debug, PartialEq)]
pub struct Part {
    pub title: &'static str,
    pub days: Vec<Day>,
}

/// `heads` come newest first, those of `graph` before the rest ([`graft_assistant::chats::Chats::list`]). A chat
/// with nothing said in it is not listed.
pub fn parts(heads: Vec<Head>, graph: &str, today: &str) -> Vec<Part> {
    let mut out: Vec<Part> = Vec::new();
    for head in heads.into_iter().filter(|h| !h.title.is_empty()) {
        let title = match head.graph == graph {
            true => "This workflow",
            false => "Other workflows",
        };
        if out.last().is_none_or(|p| p.title != title) {
            out.push(Part {
                title,
                days: Vec::new(),
            });
        }
        let label = day_label(&head.updated, today);
        let part = out.last_mut().expect("just added");
        match part.days.last_mut() {
            Some(day) if day.label == label => day.chats.push(head),
            _ => part.days.push(Day {
                label,
                chats: vec![head],
            }),
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn head(id: &str, graph: &str, title: &str, updated: &str) -> Head {
        Head {
            version: 1,
            id: id.into(),
            graph: graph.into(),
            workflow: "Workflow".into(),
            path: None,
            title: title.into(),
            created: updated.into(),
            updated: updated.into(),
        }
    }

    #[test]
    fn days_are_counted_from_the_calendar() {
        assert_eq!(day_number("1970-01-01"), Some(0));
        assert_eq!(day_number("2000-03-01"), Some(11_017));
        assert_eq!(day_number("2026-12-21T10:00:00Z"), Some(20_808));
        assert_eq!(day_number("not a date"), None);
    }

    #[test]
    fn a_day_is_said_the_way_a_person_would() {
        let today = "2026-12-21T09:00:00Z";
        assert_eq!(day_label("2026-12-21T01:00:00Z", today), "Today");
        assert_eq!(day_label("2026-12-20T23:59:00Z", today), "Yesterday");
        // 2026-12-18 was a Friday.
        assert_eq!(day_label("2026-12-18T12:00:00Z", today), "Friday");
        assert_eq!(day_label("2026-12-02T12:00:00Z", today), "2 Dec");
        assert_eq!(day_label("2025-11-30T12:00:00Z", today), "30 Nov 2025");
        assert_eq!(day_label("", today), "Earlier");
    }

    #[test]
    fn this_workflow_comes_first_and_each_part_goes_by_day() {
        let today = "2026-12-21T09:00:00Z";
        let heads = vec![
            head("a", "g1", "Make it wider", "2026-12-21T08:00:00Z"),
            head("b", "g1", "Fix the error", "2026-12-21T07:00:00Z"),
            head("c", "g1", "Older talk", "2026-12-20T07:00:00Z"),
            head("d", "g2", "Upscale", "2026-12-21T06:00:00Z"),
            head("e", "g2", "", "2026-12-21T05:00:00Z"),
        ];
        let parts = parts(heads, "g1", today);
        let shape: Vec<(&str, Vec<(&str, usize)>)> = parts
            .iter()
            .map(|p| {
                let days = p.days.iter().map(|d| (d.label.as_str(), d.chats.len()));
                (p.title, days.collect())
            })
            .collect();
        assert_eq!(
            shape,
            [
                ("This workflow", vec![("Today", 2), ("Yesterday", 1)]),
                ("Other workflows", vec![("Today", 1)]),
            ],
            "the empty chat is not listed"
        );
    }
}
